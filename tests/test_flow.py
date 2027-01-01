#!/usr/bin/env python3
"""
Checks the market-read rules, the self-check of the last call, the paper trades and the awkward run times.
No network. Run: python tests/test_flow.py
"""
import copy
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flow

DAY = "2026-12-22"                                           # a Tuesday


def at(hm: str, day: str = DAY) -> datetime:
    return datetime.fromisoformat(f"{day}T{hm}").replace(tzinfo=flow.IST)


def snap(hm="10:10", spot=26000.0, fut=None, oi=12_000_000, buy=1_000_000, sell=1_000_000, iv=13.0, ce_bias=1.0, pe_bias=1.0,
         gamma_ce=1.0, gamma_pe=1.0, high=None, low=None, day=DAY, index="NIFTY", lot=65, traded=True):
    """A hand-built market: flat walls of open interest at 25,700 (puts) and 26,300 (calls) that the biases scale."""
    fut = fut if fut is not None else spot
    chain = []
    for k in range(25000, 27001, 50):
        chain.append(dict(strike=float(k), ce_oi=100_000 * ce_bias + (900_000 if k == 26300 else 0), pe_oi=100_000 * pe_bias + (900_000 if k == 25700 else 0),
                          ce_iv=iv, pe_iv=iv, ce_gamma=0.001 * gamma_ce, pe_gamma=0.001 * gamma_pe, ce_ltp=10.0, pe_ltp=10.0))
    return dict(ts=at(hm, day).isoformat(timespec="minutes"), index=index, exchange="NSE", expiry="2026-12-22", lot=lot, spot=spot, traded_today=traded,
                fut=dict(price=fut, oi=oi, prev_oi=12_000_000, buy_qty=buy, sell_qty=sell, volume=1e6, high=high or max(fut, 26000.0), low=low or min(fut, 26000.0), prev_close=26000.0),
                chain=chain)


BASE = snap("10:10")
PREV = flow.compact(BASE)
# everything pointing up: price up with buyers in the book, puts written, futures added, put-side hedging heavier, fear easing
ALL_UP = dict(spot=26040.0, oi=12_060_000, buy=1_400_000, sell=600_000, iv=12.5, pe_bias=1.3, gamma_pe=1.6)


def test_direction_needs_flow_and_three_backers():
    r = flow.read_market(snap("10:40", **ALL_UP), PREV)
    assert r["call"] == "up" and r["backing"] == 4, r["headline"]
    three = dict(ALL_UP, iv=13.0)                              # fear no longer backs it
    assert flow.read_market(snap("10:40", **three), PREV)["call"] == "up"
    two = dict(three, oi=12_000_000)                           # nor do futures
    r = flow.read_market(snap("10:40", **two), PREV)
    assert r["call"] == "range" and r["backing"] == 2 and "only 2" in r["headline"]


def test_no_flow_means_no_call_even_if_the_rest_agree():
    quiet = dict(ALL_UP, spot=26000.0, buy=1_000_000, sell=1_000_000)
    r = flow.read_market(snap("10:40", **quiet), PREV)
    assert r["call"] == "range" and r["angles"][0]["score"] == 0 and "no lean" in r["headline"]


def test_down_is_the_mirror_image():
    down = dict(spot=25960.0, oi=12_060_000, buy=600_000, sell=1_400_000, iv=13.5, ce_bias=1.3, gamma_pe=1.6)
    r = flow.read_market(snap("10:40", **down), PREV)
    assert r["call"] == "down" and r["backing"] == 4, r["headline"]


def test_hedging_that_slows_moves_counts_against_the_call():
    r = flow.read_market(snap("10:40", **dict(ALL_UP, gamma_pe=1.0, gamma_ce=1.6)), PREV)
    hedge = next(a for a in r["angles"] if a["key"] == "hedging")
    assert hedge["stance"] == "against" and r["call"] == "up" and r["backing"] == 3 and r["against"] == 1


def test_positions_being_closed_do_not_back_a_move():
    r = flow.read_market(snap("10:40", **dict(ALL_UP, oi=11_900_000)), PREV)   # price up while positions are cut
    fut = next(a for a in r["angles"] if a["key"] == "futures")
    assert fut["score"] == 0 and "closing out" in fut["say"]


def test_levels_are_the_biggest_put_and_call_strikes():
    r = flow.read_market(BASE, None)
    assert r["support"] == 25700 and r["resistance"] == 26300


def test_first_read_of_the_day_has_nothing_to_compare_and_stays_neutral():
    r = flow.read_market(snap("09:40", spot=26005.0), None)
    assert next(a for a in r["angles"] if a["key"] == "options")["score"] == 0 and r["call"] == "range"


def test_missing_option_figures_do_not_crash_or_vote():
    s = snap("10:40", **ALL_UP)
    for row in s["chain"]:
        row["ce_gamma"] = row["pe_gamma"] = 0.0
        row["ce_iv"] = row["pe_iv"] = 0.0
    r = flow.read_market(s, PREV)
    assert [a["say"] for a in r["angles"] if a["key"] in ("hedging", "fear")] == ["Not available", "Not available"] and r["call"] == "range"


def test_last_call_is_scored_right_wrong_or_flat():
    for move, want in ((0.10, "right"), (-0.10, "wrong"), (0.02, "flat")):
        last = dict(ts=at("10:10").isoformat(timespec="minutes"), index="NIFTY", call="up", spot=26000.0, support=25700.0, resistance=26300.0)
        c = flow.check_last(last, snap("10:40", spot=26000 * (1 + move / 100)), PREV)
        assert c["result"] == want and last["result"] == want, (move, c)
    last = dict(ts=at("10:10").isoformat(timespec="minutes"), index="NIFTY", call="down", spot=26000.0)
    assert flow.check_last(last, snap("10:40", spot=25970.0), PREV)["result"] == "right"


def test_range_call_is_wrong_once_a_level_breaks_even_if_price_comes_back():
    last = dict(ts=at("10:10").isoformat(timespec="minutes"), index="NIFTY", call="range", spot=26000.0, support=25700.0, resistance=26300.0)
    assert flow.check_last(copy.deepcopy(last), snap("10:40", spot=26100.0), PREV)["result"] == "right"
    assert flow.check_last(copy.deepcopy(last), snap("10:40", spot=26320.0, high=26330.0), PREV)["result"] == "wrong"
    assert flow.check_last(copy.deepcopy(last), snap("10:40", spot=26250.0, high=26340.0), PREV)["result"] == "wrong", "a spike through the level still broke the range"


def test_a_call_is_only_checked_once():
    last = dict(ts=at("10:10").isoformat(timespec="minutes"), index="NIFTY", call="up", spot=26000.0)
    assert flow.check_last(last, snap("10:40", spot=26050.0), PREV) and flow.check_last(last, snap("11:10", spot=25900.0), PREV) is None


def test_break_and_fade_events():
    last = dict(ts=at("10:10").isoformat(timespec="minutes"), index="NIFTY", call="up", spot=26000.0, support=25700.0, resistance=26300.0)
    s = snap("10:40", spot=26330.0, high=26350.0, **{k: v for k, v in ALL_UP.items() if k != "spot"})
    ev = flow.events(last, flow.read_market(s, PREV), s, PREV)
    assert [e["kind"] for e in ev] == ["break"] and "26,300" in ev[0]["text"]
    s = snap("10:40", spot=26330.0, high=26000.0)             # index through the level although the future made no new high
    assert [e["kind"] for e in flow.events(dict(last, call="range"), flow.read_market(s, PREV), s, PREV)] == ["break"]
    cut = flow.read_market(snap("10:40", ce_bias=0.7), PREV)   # calls cut, puts unchanged
    assert next(a for a in cut["angles"] if a["key"] == "options")["say"] == "Call writers are backing off"
    s = snap("10:40", spot=25990.0, buy=900_000, sell=1_100_000)
    ev = flow.events(last, flow.read_market(s, PREV), s, PREV)
    assert [e["kind"] for e in ev] == ["fade"]


def day_of(st, steps):
    for hm, kw in steps:
        flow.run(st, snap(hm, **kw), at(hm))


def test_paper_trade_follows_the_call_and_pays_charges():
    st = flow.new_state()
    day_of(st, [("10:10", {}), ("10:40", ALL_UP), ("11:10", dict(spot=26100.0, fut=26100.0))])
    assert len(st["trades"]) == 1 and st["position"] is None
    t = st["trades"][0]
    assert t["side"] == "long" and t["why_out"] == "The read turned to range"
    assert abs(t["gross"] - (t["exit"] - t["entry"]) * 65) <= 1 and 800 < t["charges"] < 1300, t
    assert t["net"] == t["gross"] - t["charges"] and abs(st["cash"] - (flow.CAPITAL + t["net"])) < 2


def test_charges_match_a_worked_example():
    value = 26000 * 65                                         # Rs 16.9 lakh contract
    buy, sell = flow.charges(value, "buy"), flow.charges(value, "sell")
    assert abs(sell - (20 + 845 + 29.237 + 1.69 + 0.18 * (20 + 29.237 + 1.69))) < 0.01
    assert abs(buy - (20 + 29.237 + 1.69 + 33.8 + 0.18 * (20 + 29.237 + 1.69))) < 0.01


def test_holding_through_repeated_calls_is_one_trade():
    st = flow.new_state()
    day_of(st, [("10:10", {}), ("10:40", ALL_UP), ("11:10", dict(ALL_UP, spot=26080.0, oi=12_130_000, iv=12.0, pe_bias=1.7)), ("11:40", dict(spot=26080.0))])
    assert len(st["trades"]) == 1 and st["trades"][0]["opened"][11:16] == "10:40" and st["trades"][0]["closed"][11:16] == "11:40"


def test_position_is_closed_before_the_close_and_none_opened_late():
    st = flow.new_state()
    day_of(st, [("14:10", {}), ("14:40", ALL_UP), ("15:10", dict(ALL_UP, spot=26080.0, oi=12_130_000, iv=12.0, pe_bias=1.7))])
    assert st["position"] is None and st["trades"][-1]["why_out"] == "End of day" and st["reads"][-1]["call"] == "up"


def test_closing_outlook_is_made_once_and_checked_next_morning():
    st = flow.new_state()
    day_of(st, [("10:10", {}), ("15:35", dict(ALL_UP, high=26050.0))])
    assert st["reads"][-1]["kind"] == "outlook" and st["reads"][-1]["headline"].startswith("Outlook for tomorrow morning")
    assert flow.run(st, snap("15:50", **ALL_UP), at("15:50")) == "today's closing read is already done"
    nxt = "2026-12-23"
    flow.run(st, snap("09:40", spot=26090.0, day=nxt), at("09:40", nxt))
    assert st["reads"][-2]["result"] in ("right", "wrong", "flat") and "after the last close" in st["reads"][-1]["check"]["text"]


def test_runs_that_should_not_produce_a_read():
    st = flow.new_state()
    assert "weekend" in flow.run(st, snap("10:10", day="2026-12-26"), at("10:10", "2026-12-26"))
    assert "not traded" in flow.run(st, snap("10:10", traded=False), at("10:10"))
    assert "before the first read" in flow.run(st, snap("09:20"), at("09:20"))
    assert not st["reads"]
    flow.run(st, snap("10:10"), at("10:10"))
    assert "skipped" in flow.run(st, snap("10:18"), at("10:18")) and len(st["reads"]) == 1


def test_a_late_or_missed_run_still_compares_with_the_last_read():
    st = flow.new_state()
    day_of(st, [("10:10", {}), ("12:55", ALL_UP)])              # the scheduler skipped five reads
    assert len(st["reads"]) == 2 and st["reads"][-1]["check"]["result"] in ("right", "wrong")


def test_money_runs_out_safely():
    st = flow.new_state()
    st["cash"] = 100_000.0                                     # less than the margin for one lot
    day_of(st, [("10:10", {}), ("10:40", ALL_UP)])
    assert st["position"] is None and st["halted"] and st["cash"] == 100_000.0


def test_index_choice_and_groww_parsing():
    rows = [dict(exchange="NSE", trading_symbol="NIFTY26DECFUT", instrument_type="FUT", underlying_symbol="NIFTY", expiry_date="2026-12-29", lot_size=65),
            dict(exchange="NSE", trading_symbol="NIFTY27JANFUT", instrument_type="FUT", underlying_symbol="NIFTY", expiry_date="2027-01-26", lot_size=65),
            dict(exchange="NSE", trading_symbol="x", instrument_type="CE", underlying_symbol="NIFTY", expiry_date="2026-12-29", lot_size=65),
            dict(exchange="NSE", trading_symbol="old", instrument_type="CE", underlying_symbol="NIFTY", expiry_date="2026-12-22", lot_size=65),
            dict(exchange="BSE", trading_symbol="SENSEX26DECFUT", instrument_type="FUT", underlying_symbol="SENSEX", expiry_date="2026-12-31", lot_size=20),
            dict(exchange="BSE", trading_symbol="y", instrument_type="PE", underlying_symbol="SENSEX", expiry_date="2026-12-24", lot_size=20),
            dict(exchange="NSE", trading_symbol="z", instrument_type="CE", underlying_symbol="BANKNIFTY", expiry_date="2026-12-23", lot_size=30)]
    assert flow.pick_contracts(rows, "2026-12-22")["index"] == "NIFTY", "on its expiry day NIFTY is the closer one"
    p = flow.pick_contracts(rows, "2026-12-23")
    assert (p["index"], p["expiry"], p["fut_symbol"], p["lot"]) == ("SENSEX", "2026-12-24", "SENSEX26DECFUT", 20)
    quote = dict(last_price=83400.5, open_interest=5e5, previous_open_interest=4.9e5, total_buy_quantity=1200, total_sell_quantity=800, volume=9e4,
                 ohlc=dict(open=83300, high=83500, low=83200, close=83350), last_trade_time=int(at("10:39", "2026-12-23").timestamp() * 1000))
    chain = dict(underlying_ltp=83380.2, strikes={"83400": dict(CE=dict(greeks=dict(delta=0.5, gamma=0.0002, iv=11.2), ltp=210, open_interest=1.2e5, volume=5),
                                                               PE=dict(greeks=dict(gamma=0.0002, iv=11.9), ltp=190, open_interest=1.4e5)),
                                                  "83500": dict(CE=dict(ltp=160, open_interest=None), PE={})})
    s = flow.parse_groww(p, quote, chain, at("10:40", "2026-12-23"))
    assert s["spot"] == 83380.2 and s["traded_today"] and s["fut"]["prev_close"] == 83350 and len(s["chain"]) == 2
    assert s["chain"][0] == dict(strike=83400.0, ce_oi=1.2e5, pe_oi=1.4e5, ce_iv=11.2, pe_iv=11.9, ce_gamma=0.0002, pe_gamma=0.0002, ce_ltp=210.0, pe_ltp=190.0)
    assert s["chain"][1]["ce_oi"] == 0.0 and flow.read_market(s, None)["call"] == "range"


def test_view_adds_up():
    st = flow.new_state()
    day_of(st, [("10:10", {}), ("10:40", ALL_UP), ("11:10", dict(spot=26100.0, fut=26100.0)), ("11:40", dict(spot=26100.0, fut=26100.0))])
    last = snap("11:40", spot=26100.0, fut=26100.0)
    v = flow.view(st, last, at("11:40"), True)
    assert v["paper"]["equity"] == round(st["cash"]) and abs(v["paper"]["pnl"] - sum(t["net"] for t in st["trades"])) < 2 and v["paper"]["count"] == 1
    assert v["record"]["all"]["right"] + v["record"]["all"]["wrong"] + v["record"]["all"]["flat"] == 3 and len(v["today"]) == 4
    assert v["weeks"][0]["trades"] == 1 and v["weeks"][0]["net"] == st["trades"][0]["net"]


def priced(s, decay=1.0):
    """Give the hand-built market option prices: worth more the closer the strike is to the index."""
    import math
    for row in s["chain"]:
        d = abs(row["strike"] - s["spot"])
        tv = 60 * math.exp(-d / 250) * decay
        row["ce_ltp"] = round(max(0.05, max(0.0, s["spot"] - row["strike"]) + tv), 2)
        row["pe_ltp"] = round(max(0.05, max(0.0, row["strike"] - s["spot"]) + tv), 2)
    return s


def range_day(steps, st=None):
    st = st or flow.new_state()
    for hm, kw, decay in steps:
        flow.run(st, priced(snap(hm, **kw), decay), at(hm))
    return st


def test_range_account_sells_outside_both_levels_and_caps_the_loss():
    st = range_day([("10:10", {}, 1.0)])
    p = st["range"]["position"]
    assert (p["sc"], p["lc"], p["sp"], p["lp"], p["width"]) == (26300, 26400, 25700, 25600, 100), p
    assert p["lots"] >= 1 and p["worst"] <= flow.CAPITAL * flow.RISK and abs(p["worst"] - (100 - p["credit"]) * 65 * p["lots"]) <= p["lots"]
    assert abs(st["range"]["cash"] - (flow.CAPITAL + p["credit"] * p["qty"] - p["cost_in"])) < 2
    assert st["reads"][-1]["range_open"] and "sold the 26,300 call and the 25,700 put" in st["reads"][-1]["range_note"]


def test_range_account_takes_profit_when_the_premium_has_mostly_gone():
    st = range_day([("10:10", {}, 1.0), ("10:40", {}, 0.9), ("11:10", {}, 0.3)])
    acct = st["range"]
    assert acct["position"] is None and len(acct["trades"]) == 1 and acct["trades"][0]["closed"][11:16] == "11:10"
    t = acct["trades"][0]
    assert t["why_out"] == "Most of the premium was earned" and t["gross"] > 0 and t["net"] == t["gross"] - t["charges"] and t["net"] > 0
    assert abs(acct["cash"] - (flow.CAPITAL + t["net"])) < 2


def test_range_account_gets_out_when_a_sold_level_breaks_and_loses_no_more_than_planned():
    st = range_day([("10:10", {}, 1.0), ("10:40", dict(spot=26340.0, high=26350.0), 1.0)])
    t = st["range"]["trades"][0]
    assert t["why_out"] == "The index went through a sold level" and t["net"] < 0 and -t["gross"] <= t["worst"] + 2 * 65 * t["lots"]


def test_range_account_closes_on_a_direction_call_and_at_the_end_of_the_day():
    st = range_day([("10:10", {}, 1.0), ("10:40", ALL_UP, 1.0)])
    assert st["range"]["trades"][0]["why_out"] == "The read turned to a direction" and st["range"]["position"] is None
    st = range_day([("14:10", {}, 1.0), ("14:40", {}, 0.95), ("15:10", {}, 0.9)])
    assert [t["why_out"] for t in st["range"]["trades"]] == ["End of day"] and st["range"]["position"] is None


def test_range_account_does_not_open_late_thin_or_on_a_direction():
    assert range_day([("14:40", {}, 1.0)])["range"]["position"] is None, "too late in the day"
    st = range_day([("10:10", {}, 0.12)])
    assert st["range"]["position"] is None and "too thin" in st["reads"][-1]["range_note"]
    st = range_day([("10:10", {}, 1.0), ("10:40", ALL_UP, 1.0), ("11:10", dict(ALL_UP, spot=26080.0, oi=12_130_000, iv=12.0, pe_bias=1.7), 1.0)])
    assert st["reads"][-1]["call"] == "up" and st["range"]["position"] is None and len(st["range"]["trades"]) == 1


def test_option_charges_match_a_worked_example():
    prem = 20.0 * 65                                           # Rs 1,300 of premium
    assert abs(flow.option_charges(prem, "sell") - (20 + 1.95 + 0.4554 + 0.0013 + 0.18 * (20 + 0.4554 + 0.0013))) < 0.01
    assert abs(flow.option_charges(prem, "buy") - (20 + 0.4554 + 0.0013 + 0.039 + 0.18 * (20 + 0.4554 + 0.0013))) < 0.01


def test_a_saved_state_from_before_the_range_account_still_runs():
    st = flow.new_state()
    del st["range"]
    flow.run(st, priced(snap("10:10")), at("10:10"))
    v = flow.view(st, priced(snap("10:10")), at("10:10"), True)
    assert st["range"]["position"] and v["range"]["position"]["sc"] == 26300 and v["range"]["equity"] <= flow.CAPITAL


def test_a_position_is_never_closed_at_another_index_price():
    st = flow.new_state()
    sx = snap("10:10", spot=82000.0, fut=82000.0, index="SENSEX", lot=20)
    flow.open_position(st, "down", sx, "Outlook for the next morning")
    flow.trade(st, "down", snap("10:40", spot=81900.0, fut=81900.0, index="SENSEX", lot=20), "read")   # still open, now marked at 81,900
    assert st["position"] and st["position"]["mark"] == 81900.0
    flow.trade(st, "range", snap("11:10", spot=25300.0, fut=25300.0), "read")                            # the read moves to NIFTY
    t = st["trades"][-1]
    assert st["position"] is None and t["index"] == "SENSEX" and t["why_out"] == "The index being read changed"
    assert abs(t["exit"] - 81900.0) < 10 and 0 < t["points"] < 110 and abs(t["net"]) < 3000, t
    assert abs(st["cash"] - (flow.CAPITAL + t["net"])) < 2
    old = flow.new_state()                                     # a position saved before marks were kept closes at its entry: no gain, only charges
    old["position"] = dict(index="SENSEX", side="short", lot=20, entry=82000.0, opened=sx["ts"], cost_in=50.0, why="Half-hourly read")
    flow.trade(old, "range", snap("11:10", spot=25300.0, fut=25300.0), "read")
    assert abs(old["trades"][-1]["exit"] - 82000.0) < 10 and -1500 < old["trades"][-1]["net"] < 0
    acct = flow.new_account()                                  # range account: strikes that happen to exist in the other index's chain are not used
    acct["position"] = dict(index="SENSEX", opened=sx["ts"], qty=20, lots=1, credit=30.0, cost_in=100.0, worst=1400, sc=26300.0, lc=26400.0, sp=25700.0, lp=25600.0, width=100.0)
    flow.range_close(acct, snap("11:10"), "The index being read changed")
    assert acct["trades"][-1]["debit"] == 100.0


def test_pass_marks():
    st = flow.new_state()
    r = flow.pass_marks(st["trades"], [])
    assert r["met"] == 0 and not r["ready"] and not r["broken"]
    st["trades"] = [dict(net=1500, closed=f"2026-{m:02d}-{d:02d}T10:40") for m in (1, 2, 3) for d in range(1, 29)] + [dict(net=1500, closed="2026-04-01T10:40")] * 20
    weeks = [dict(week=f"w{i}", trades=10, net=5000 if i < 8 else -1000) for i in range(10)]
    r = flow.pass_marks(st["trades"], weeks)
    assert r["ready"] and r["met"] == 5, r
    st["trades"].insert(5, dict(net=-60_000, closed="2026-01-06T10:40"))       # one fall deeper than a tenth of the account
    r = flow.pass_marks(st["trades"], weeks)
    assert not r["ready"] and r["broken"] and not r["marks"][3]["met"]
    weeks = [dict(week=f"w{i}", trades=10, net=5000 if i < 5 else -1000) for i in range(10)]
    assert not flow.pass_marks(st["trades"], weeks)["marks"][4]["met"]


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("ok   ", name)
        except Exception as e:
            failed += 1
            print("FAIL ", name, "->", repr(e)[:300])
    print(f"{len(tests) - failed} of {len(tests)} passed")
    sys.exit(1 if failed else 0)
