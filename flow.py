#!/usr/bin/env python3
"""
Market read: who is moving the index. Places NO orders and gives no buy or sell instructions.

Every half hour in market hours it reads NIFTY or SENSEX, whichever is closer to its weekly expiry, from
five angles, and says in plain words what the positioning shows:

  1. Order flow      price move and order-book pressure in the index future since the last read. This leads.
  2. Options bets    where option writers added positions since the last read, and the two biggest "walls".
  3. Futures         whether futures positions are being added or cut, and on which side.
  4. Hedging         whether option hedging will speed a move up or slow it down.
  5. Fear            whether options are getting more or less expensive.

It calls a direction only when order flow points one way and at least three of the other four back it.
Otherwise it gives the range and the two levels that would break it. Each read first checks the previous
call. After the close it gives an outlook for the next morning and a wrap of the day.

Every call is paper-traded with one lot of the index future on Rs 5,00,000 of pretend money, after all
charges. State and the dashboard view are kept in docs/flow.json.

  python flow.py                     # live data from the Groww API (needs credentials in the environment)
  python flow.py --source demo       # made-up market, to preview the dashboard
  python flow.py --probe             # print the raw shape of what the Groww API returns, then stop

What this is not: 30-minute snapshots cannot see individual trades, so "order flow" here is price movement
plus resting buy and sell orders, not a tick-by-tick record. Who holds which side of an option is not
published, so the hedging read rests on the usual assumption that dealers are long calls and short puts.
"""
from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
FILE = Path(__file__).parent / "docs" / "flow.json"

CAPITAL = 500_000.0
INDICES = {"NIFTY": "NSE", "SENSEX": "BSE"}
OPEN, FIRST_READ, CLOSE, SQUARE_OFF = 9 * 60 + 15, 9 * 60 + 40, 15 * 60 + 30, 15 * 60 + 10
MIN_GAP = 20                                   # minutes: ignore a run that comes sooner than this after the last read
BAND = 0.05                                    # per cent: a call "came true" if the index moved at least this far its way.
                                               # It is roughly what one futures round trip costs, so smaller moves are noise.
NEAR = 3.0                                     # per cent either side of the index: the strikes that count as "near"
MARGIN = 0.15                                  # share of contract value kept aside for one lot

NAMES = dict(flow="Order flow", options="Options bets", futures="Futures positions", hedging="Hedging", fear="Fear")


# ----------------------------------------------------------------------------------------------- charges

def charges(value: float, side: str) -> float:
    """Cost of one futures order of this contract value at a discount broker, rates in force from 1 April 2026."""
    brokerage = 20.0
    stt = value * 0.0005 if side == "sell" else 0.0          # 0.05% on the sell side
    exchange = value * 0.0000173
    sebi = value * 0.000001
    stamp = value * 0.00002 if side == "buy" else 0.0
    gst = 0.18 * (brokerage + exchange + sebi)
    return brokerage + stt + exchange + sebi + stamp + gst


SLIP = 0.00005                                 # 0.005% of price given up on each fill


def option_charges(premium: float, side: str) -> float:
    """Cost of one option order worth this much premium (price x quantity), rates in force from 1 April 2026."""
    brokerage = 20.0
    stt = premium * 0.0015 if side == "sell" else 0.0        # 0.15% of premium on the sell side
    exchange = premium * 0.0003503
    sebi = premium * 0.000001
    stamp = premium * 0.00003 if side == "buy" else 0.0
    gst = 0.18 * (brokerage + exchange + sebi)
    return brokerage + stt + exchange + sebi + stamp + gst


OPT_SLIP = lambda price: max(0.10, price * 0.01)            # given up per unit on each option fill: 1% of its price, at least 10 paise
RISK = 0.04                                    # the range account risks at most this share of itself on one position.
                                               # Brokerage is charged per order, not per lot, so one lot alone loses a third of its premium to charges.
LAST_ENTRY = 14 * 60 + 15                      # no new range position after this time


# ----------------------------------------------------------------------------------------------- data

def demo_snapshot(now: datetime, seed: int = 7) -> dict:
    """A made-up but self-consistent market, the same every time for a given minute, for previews and tests."""
    import random
    day = now.date().toordinal()
    rng = random.Random(day * 31 + seed)
    base = 26000 + rng.uniform(-400, 400)
    drift = rng.uniform(-0.9, 0.9)                           # the day's lean, in per cent
    mins = max(0, min(375, now.hour * 60 + now.minute - OPEN))
    t = mins / 375
    wob = math.sin(t * 9 + rng.uniform(0, 6)) * 0.18 + math.sin(t * 23 + rng.uniform(0, 6)) * 0.07
    chg = drift * t + wob
    spot = base * (1 + chg / 100)
    hi = base * (1 + max(0.0, max(drift * u / 20 + math.sin(u / 20 * 9) * 0.18 for u in range(int(t * 20) + 1))) / 100 + 0.0004)
    lo = base * (1 + min(0.0, min(drift * u / 20 + math.sin(u / 20 * 9) * 0.18 for u in range(int(t * 20) + 1))) / 100 - 0.0004)
    step = 50
    atm = round(spot / step) * step
    lean = 1 if drift > 0 else -1
    chain = []
    for k in range(atm - 20 * step, atm + 21 * step, step):
        d = (k - spot) / spot * 100
        wall = math.exp(-((abs(d) - 1.1) ** 2) / 0.5)
        ce = 400_000 * wall * (1.25 if d > 0 else 0.45) * (1 + t * (0.5 if lean < 0 else 0.15)) + 30_000
        pe = 400_000 * wall * (1.25 if d < 0 else 0.45) * (1 + t * (0.5 if lean > 0 else 0.15)) + 30_000
        iv = 12.5 - lean * t * 0.8 + abs(d) * 0.9 + (0.6 if d < 0 else 0.0) + wob * -1.5
        g = math.exp(-(d ** 2) / 1.2) * 0.0009
        chain.append(dict(strike=float(k), ce_oi=round(ce), pe_oi=round(pe), ce_iv=round(iv, 2), pe_iv=round(iv + 0.5, 2),
                          ce_gamma=g, pe_gamma=g,
                          ce_ltp=round(max(0.05, max(0.0, spot - k) + 80 * math.exp(-abs(d) / 0.7) * (1 - 0.55 * t)), 2),
                          pe_ltp=round(max(0.05, max(0.0, k - spot) + 80 * math.exp(-abs(d) / 0.7) * (1 - 0.55 * t)), 2)))
    prev_oi = 12_000_000
    oi = prev_oi * (1 + t * 0.03 * (1 if abs(drift) > 0.3 else -0.4))
    book = max(-0.6, min(0.6, lean * 0.18 + wob * 1.2))
    return dict(ts=now.isoformat(timespec="minutes"), index="NIFTY", exchange="NSE", expiry=str(now.date() + timedelta(days=(1 - now.weekday()) % 7)),
                lot=65, spot=round(spot, 2), traded_today=True,
                fut=dict(price=round(spot * 1.0006, 2), oi=round(oi), prev_oi=prev_oi, buy_qty=round(1e6 * (1 + book)), sell_qty=round(1e6 * (1 - book)),
                         volume=round(4e6 * t), high=round(hi * 1.0006, 2), low=round(lo * 1.0006, 2), prev_close=round(base * 1.0006, 2)),
                chain=chain)


def groww_client():
    """Sign in with whichever credentials are present. Returns None when none are, so a run without a key is not an error."""
    env = os.environ
    token, totp_token, totp_secret = env.get("GROWW_ACCESS_TOKEN"), env.get("GROWW_TOTP_TOKEN"), env.get("GROWW_TOTP_SECRET")
    key, secret = env.get("GROWW_API_KEY"), env.get("GROWW_API_SECRET")
    if not (token or (totp_token and totp_secret) or (key and secret)):
        return None
    from growwapi import GrowwAPI
    if not token:
        if totp_token and totp_secret:
            import pyotp
            token = GrowwAPI.get_access_token(api_key=totp_token, totp=pyotp.TOTP(totp_secret).now())
        else:
            token = GrowwAPI.get_access_token(api_key=key, secret=secret)
    return GrowwAPI(token)


def pick_contracts(rows: list[dict], today: str) -> dict | None:
    """From the instrument list, choose the index whose weekly options expire soonest, with its front future.
    rows: dicts with exchange, trading_symbol, instrument_type, underlying_symbol, expiry_date, lot_size."""
    best = None
    for index, exchange in INDICES.items():
        mine = [r for r in rows if r.get("underlying_symbol") == index and r.get("exchange") == exchange and str(r.get("expiry_date", "")) >= today]
        opts = sorted({str(r["expiry_date"])[:10] for r in mine if r.get("instrument_type") in ("CE", "PE")})
        futs = sorted((str(r["expiry_date"])[:10], r) for r in mine if r.get("instrument_type") == "FUT")
        if not opts or not futs:
            continue
        cand = dict(index=index, exchange=exchange, expiry=opts[0], fut_symbol=futs[0][1]["trading_symbol"], lot=int(float(futs[0][1]["lot_size"])))
        if best is None or cand["expiry"] < best["expiry"]:
            best = cand
    return best


def num(x, default=0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def parse_groww(pick: dict, quote: dict, chain: dict, now: datetime) -> dict:
    """Turn the Groww API's quote and option-chain replies into the snapshot shape the rest of this file uses."""
    ohlc = quote.get("ohlc") or {}
    strikes = []
    for k, legs in (chain.get("strikes") or {}).items():
        ce, pe = legs.get("CE") or {}, legs.get("PE") or {}
        cg, pg = ce.get("greeks") or ce, pe.get("greeks") or pe
        strikes.append(dict(strike=num(k), ce_oi=num(ce.get("open_interest")), pe_oi=num(pe.get("open_interest")),
                            ce_iv=num(cg.get("iv")), pe_iv=num(pg.get("iv")), ce_gamma=num(cg.get("gamma")), pe_gamma=num(pg.get("gamma")),
                            ce_ltp=num(ce.get("ltp")), pe_ltp=num(pe.get("ltp"))))
    strikes.sort(key=lambda s: s["strike"])
    last = num(quote.get("last_trade_time"))
    if last > 1e11:                                            # milliseconds
        last /= 1000
    # Groww sends seconds. On a holiday it still sends the last session's volume, so the time of the last trade decides.
    traded = datetime.fromtimestamp(last, IST).date() == now.date() if last > 1e9 else num(quote.get("volume")) > 0
    price = num(quote.get("last_price"))
    return dict(ts=now.isoformat(timespec="minutes"), index=pick["index"], exchange=pick["exchange"], expiry=pick["expiry"], lot=pick["lot"],
                fut_symbol=pick.get("fut_symbol"),
                spot=num(chain.get("underlying_ltp")) or price, traded_today=bool(traded),
                fut=dict(price=price, oi=num(quote.get("open_interest")), prev_oi=num(quote.get("previous_open_interest")),
                         buy_qty=num(quote.get("total_buy_quantity")), sell_qty=num(quote.get("total_sell_quantity")), volume=num(quote.get("volume")),
                         high=num(ohlc.get("high")) or price, low=num(ohlc.get("low")) or price,
                         prev_close=num(ohlc.get("close")) or price - num(quote.get("day_change"))),
                chain=strikes)


def groww_snapshot(g, now: datetime, probe: bool = False) -> dict | None:
    import pandas as pd
    df = pd.read_csv(g.INSTRUMENT_CSV_URL, low_memory=False)
    df = df[df["underlying_symbol"].isin(list(INDICES)) & df["instrument_type"].isin(["FUT", "CE", "PE"])]
    pick = pick_contracts(df.to_dict("records"), str(now.date()))
    if probe:
        print("instrument columns:", list(df.columns))
        print("picked:", pick)
    if pick is None:
        return None
    quote = g.get_quote(exchange=pick["exchange"], segment=g.SEGMENT_FNO, trading_symbol=pick["fut_symbol"])
    chain = g.get_option_chain(exchange=pick["exchange"], underlying=pick["index"], expiry_date=pick["expiry"])
    if probe:
        print("quote keys:", sorted(quote))
        print("quote sample:", {k: quote[k] for k in list(quote)[:40] if k != "depth"})
        print("chain keys:", sorted(chain), "strikes:", len(chain.get("strikes") or {}))
        first = next(iter((chain.get("strikes") or {}).items()), None)
        print("one strike:", first)
    return parse_groww(pick, quote, chain, now)


# ----------------------------------------------------------------------------------------------- the five angles

def near(snap: dict) -> list[dict]:
    lo, hi = snap["spot"] * (1 - NEAR / 100), snap["spot"] * (1 + NEAR / 100)
    return [s for s in snap["chain"] if lo <= s["strike"] <= hi]


def compact(snap: dict) -> dict:
    """What is kept from a snapshot so the next read can compare against it."""
    rows = near(snap)
    atm = min(rows, key=lambda s: abs(s["strike"] - snap["spot"])) if rows else None
    return dict(ts=snap["ts"], index=snap["index"], spot=snap["spot"], fut=snap["fut"]["price"], oi=snap["fut"]["oi"], high=snap["fut"]["high"], low=snap["fut"]["low"],
                iv=round((atm["ce_iv"] + atm["pe_iv"]) / 2, 2) if atm else 0.0,
                ce={str(int(s["strike"])): s["ce_oi"] for s in rows}, pe={str(int(s["strike"])): s["pe_oi"] for s in rows})


def walls(snap: dict) -> tuple[float | None, float | None]:
    """Support: the strike below the index holding the most puts. Resistance: the strike above holding the most calls."""
    rows = near(snap)
    below = [s for s in rows if s["strike"] < snap["spot"]]
    above = [s for s in rows if s["strike"] > snap["spot"]]
    sup = max(below, key=lambda s: s["pe_oi"])["strike"] if below else None
    res = max(above, key=lambda s: s["ce_oi"])["strike"] if above else None
    return sup, res


def lakh(n: float) -> str:
    n = abs(n)
    return f"{n / 1e7:.2f} crore" if n >= 1e7 else f"{n / 1e5:.1f} lakh" if n >= 1e5 else f"{n:,.0f}"


def angle_flow(snap: dict, prev: dict | None) -> dict:
    f = snap["fut"]
    ref = prev["fut"] if prev else f["prev_close"]
    move = (f["price"] / ref - 1) * 100 if ref else 0.0
    tot = f["buy_qty"] + f["sell_qty"]
    book = (f["buy_qty"] - f["sell_qty"]) / tot if tot else 0.0
    s = max(-1.5, min(1.5, move / 0.10)) + max(-1.5, min(1.5, book / 0.25))
    score = 1 if s >= 1 else -1 if s <= -1 else 0
    since = "since the last read" if prev else "since yesterday's close"
    buy_share = round((f["buy_qty"] / tot) * 100) if tot else 50
    ev = f"The future is {'up' if move >= 0 else 'down'} {abs(move):.2f}% {since}. Waiting buy orders are {buy_share}% of the book, sell orders {100 - buy_share}%."
    say = {1: "Buyers are in control", -1: "Sellers are in control", 0: "Neither side is in control"}[score]
    return dict(key="flow", score=score, say=say, evidence=ev, move=round(move, 3), book=round(book, 3))


def angle_options(snap: dict, prev: dict | None) -> dict:
    sup, res = walls(snap)
    levels = f"Most puts sit at {sup:,.0f} and most calls at {res:,.0f}." if sup and res else "Not enough strikes to find the walls."
    if not prev or prev.get("index") != snap["index"]:
        return dict(key="options", score=0, say="No change to compare yet", evidence="First read of the session. " + levels)
    rows = near(snap)
    d_pe = sum(s["pe_oi"] - prev["pe"].get(str(int(s["strike"])), s["pe_oi"]) for s in rows)
    d_ce = sum(s["ce_oi"] - prev["ce"].get(str(int(s["strike"])), s["ce_oi"]) for s in rows)
    total = sum(s["pe_oi"] + s["ce_oi"] for s in rows) or 1
    active = (abs(d_pe) + abs(d_ce)) / total
    x = (d_pe - d_ce) / (abs(d_pe) + abs(d_ce)) if (abs(d_pe) + abs(d_ce)) else 0.0
    score = 0 if active < 0.005 else 1 if x >= 0.25 else -1 if x <= -0.25 else 0
    word = lambda d: ("added " if d >= 0 else "cut ") + lakh(d)
    ev = f"Since the last read, put positions {word(d_pe)} and call positions {word(d_ce)} near the index. " + levels
    say = {1: "Writers are building a floor with puts" if d_pe > 0 else "Call writers are backing off",
           -1: "Writers are building a ceiling with calls" if d_ce > 0 else "Put writers are backing off", 0: "Bets are balanced"}[score]
    return dict(key="options", score=score, say=say, evidence=ev)


def angle_futures(snap: dict, prev: dict | None) -> dict:
    f = snap["fut"]
    p0, o0 = (prev["fut"], prev["oi"]) if prev else (f["prev_close"], f["prev_oi"])
    dp = (f["price"] / p0 - 1) * 100 if p0 else 0.0
    do = (f["oi"] / o0 - 1) * 100 if o0 else 0.0
    since = "since the last read" if prev else "today"
    if abs(dp) < 0.05 or abs(do) < 0.2:
        score, say = 0, "No clear change in positions"
    elif do > 0:
        score, say = (1, "New buying: positions added as price rose") if dp > 0 else (-1, "New selling: positions added as price fell")
    else:
        score, say = 0, ("Sellers closing out, not new buying" if dp > 0 else "Buyers closing out, not new selling")
    ev = f"Open positions in the future {'rose' if do >= 0 else 'fell'} {abs(do):.2f}% {since} while price {'rose' if dp >= 0 else 'fell'} {abs(dp):.2f}%."
    return dict(key="futures", score=score, say=say, evidence=ev)


def angle_hedging(snap: dict, flow_score: int) -> dict:
    rows = near(snap)
    net = sum(s["ce_gamma"] * s["ce_oi"] - s["pe_gamma"] * s["pe_oi"] for s in rows)
    gross = sum(s["ce_gamma"] * s["ce_oi"] + s["pe_gamma"] * s["pe_oi"] for s in rows)
    if gross <= 0:
        return dict(key="hedging", score=0, say="Not available", evidence="The option data carried no sensitivity figures this time.", regime="unknown")
    tilt = net / gross
    regime = "slow" if tilt > 0.1 else "fast" if tilt < -0.1 else "neutral"
    pin = max(rows, key=lambda s: s["ce_gamma"] * s["ce_oi"] + s["pe_gamma"] * s["pe_oi"])["strike"]
    score = flow_score if regime == "fast" else -flow_score if regime == "slow" else 0
    say = dict(slow="Hedging will slow a move down", fast="Hedging will speed a move up", neutral="Hedging is roughly neutral")[regime]
    ev = (f"Call-side hedging outweighs put-side by {abs(tilt) * 100:.0f}%, which tends to pull price back toward {pin:,.0f}." if regime == "slow" else
          f"Put-side hedging outweighs call-side by {abs(tilt) * 100:.0f}%, which tends to push price further once it moves." if regime == "fast" else
          f"Call-side and put-side hedging are within {abs(tilt) * 100:.0f}% of each other. The heaviest strike is {pin:,.0f}.")
    return dict(key="hedging", score=score, say=say, evidence=ev + " This assumes dealers hold calls and are short puts.", regime=regime)


def angle_fear(snap: dict, prev: dict | None, move: float) -> dict:
    iv = compact(snap)["iv"]
    if not iv:
        return dict(key="fear", score=0, say="Not available", evidence="The option data carried no volatility figures this time.", iv=0.0)
    if not prev or not prev.get("iv"):
        return dict(key="fear", score=0, say="No change to compare yet", evidence=f"Options near the index are priced for {iv:.1f}% yearly swings.", iv=iv)
    d = iv - prev["iv"]
    if d >= 0.3 and move < 0:
        score, say = -1, "Fear is rising as price falls"
    elif d <= -0.3 and move >= 0:
        score, say = 1, "Fear is easing as price holds up"
    else:
        score, say = 0, "No change in fear worth noting"
    ev = f"Options near the index are priced for {iv:.1f}% yearly swings, {'up' if d >= 0 else 'down'} {abs(d):.1f} points since the last comparison."
    return dict(key="fear", score=score, say=say, evidence=ev, iv=iv)


def read_market(snap: dict, prev: dict | None) -> dict:
    """The five angles, the call, and the two levels."""
    flow = angle_flow(snap, prev)
    others = [angle_options(snap, prev), angle_futures(snap, prev), angle_hedging(snap, flow["score"]), angle_fear(snap, prev, flow["move"])]
    lead = flow["score"]
    backing = sum(1 for a in others if lead and a["score"] == lead)
    against = sum(1 for a in others if lead and a["score"] == -lead)
    call = ("up" if lead > 0 else "down") if lead and backing >= 3 else "range"
    for a in others:
        a["stance"] = "backs" if lead and a["score"] == lead else "against" if lead and a["score"] == -lead else "neutral"
    flow["stance"] = "leads"
    sup, res = walls(snap)
    if call == "range":
        why = ("Order flow has no lean, so there is no call." if not lead else
               f"Order flow leans {'up' if lead > 0 else 'down'}, but only {backing} of the other four {'backs' if backing == 1 else 'back'} it" +
               (f" and {against} {'goes' if against == 1 else 'go'} against it." if against else "."))
        head = f"Range. {why}"
    else:
        head = f"Leaning {call}. Order flow leads and {backing} of the other four back it."
    return dict(ts=snap["ts"], index=snap["index"], expiry=snap["expiry"], spot=snap["spot"], fut=snap["fut"]["price"], call=call, headline=head,
                backing=backing, against=against, support=sup, resistance=res,
                angles=[{k: v for k, v in a.items() if k in ("key", "score", "say", "evidence", "stance")} | {"name": NAMES[a["key"]]} for a in [flow] + others])


# ----------------------------------------------------------------------------------------------- checking the last call

def check_last(last: dict | None, snap: dict, prev: dict | None) -> dict | None:
    """Did the previous call come true by now? Recorded on that call and shown at the top of this read."""
    if not last or last.get("result") or last.get("index") != snap["index"]:
        return None
    chg = (snap["spot"] / last["spot"] - 1) * 100
    same_day = last["ts"][:10] == snap["ts"][:10]
    the = f"The {last['ts'][11:16]} read" if same_day else "The outlook made after the last close" if last.get("kind") == "outlook" else "The last read of the previous session"
    if last["call"] == "range":
        sup, res = last.get("support"), last.get("resistance")
        hi = max(snap["spot"], snap["fut"]["high"] if prev and snap["fut"]["high"] > prev.get("high", 0) else snap["spot"])
        lo = min(snap["spot"], snap["fut"]["low"] if prev and snap["fut"]["low"] < prev.get("low", 9e9) else snap["spot"])
        broke = (res and hi > res) or (sup and lo < sup)
        result = "wrong" if broke else "right"
        text = (f"{the} said range between {sup:,.0f} and {res:,.0f}. " if sup and res else f"{the} said range. ") + \
               ("Price broke out of it." if broke else "Price stayed inside it.")
    else:
        way = 1 if last["call"] == "up" else -1
        result = "right" if chg * way >= BAND else "wrong" if chg * way <= -BAND else "flat"
        text = f"{the} leaned {last['call']} at {last['spot']:,.0f}. The index is now {snap['spot']:,.0f}, {'up' if chg >= 0 else 'down'} {abs(chg):.2f}%. " + \
               dict(right="That came true.", wrong="That was wrong.", flat="Too small a move to count either way.")[result]
    last["result"], last["result_text"], last["checked_at"], last["move"] = result, text, snap["ts"], round(chg, 3)
    return dict(result=result, text=text)


def events(last: dict | None, cur: dict, snap: dict, prev: dict | None) -> list[dict]:
    """Things that happened between reads: a level giving way, or a called move running out of steam."""
    out = []
    if not last or not prev or last.get("index") != snap["index"] or last["ts"][:10] != snap["ts"][:10]:
        return out
    sup, res = last.get("support"), last.get("resistance")
    if res and (snap["spot"] > res or (snap["fut"]["high"] > prev.get("high", 0) and snap["fut"]["high"] / 1.0006 > res)):
        out.append(dict(kind="break", text=f"Resistance at {res:,.0f} gave way since the last read. The index is now {snap['spot']:,.0f}."))
    if sup and (snap["spot"] < sup or (snap["fut"]["low"] < prev.get("low", 9e9) and snap["fut"]["low"] / 1.0006 < sup)):
        out.append(dict(kind="break", text=f"Support at {sup:,.0f} gave way since the last read. The index is now {snap['spot']:,.0f}."))
    if last["call"] in ("up", "down"):
        way = 1 if last["call"] == "up" else -1
        flow = cur["angles"][0]
        if flow["score"] != way and (snap["spot"] / last["spot"] - 1) * 100 * way < BAND:
            out.append(dict(kind="fade", text=f"The move {last['call']} called at {last['ts'][11:16]} has run out of steam. {flow['evidence']}"))
    return out


# ----------------------------------------------------------------------------------------------- paper trading

INDEX_CHANGED = "The index being read changed"


def new_state() -> dict:
    return dict(cash=CAPITAL, position=None, trades=[], reads=[], prev=None, day=None, day_first=None, outlook=None, equity_days=[], halted=False,
                range=dict(cash=CAPITAL, position=None, trades=[], equity_days=[], halted=False))


def close_position(st: dict, price: float, ts: str, why: str):
    p = st["position"]
    side = "sell" if p["side"] == "long" else "buy"
    fill = price * (1 - SLIP if side == "sell" else 1 + SLIP)
    cost = charges(fill * p["lot"], side)
    gross = (fill - p["entry"]) * p["lot"] * (1 if p["side"] == "long" else -1)
    st["cash"] += gross - cost
    st["trades"].append(dict(index=p["index"], side=p["side"], lot=p["lot"], opened=p["opened"], closed=ts, entry=round(p["entry"], 2), exit=round(fill, 2),
                             points=round((fill - p["entry"]) * (1 if p["side"] == "long" else -1), 2), gross=round(gross), charges=round(cost + p["cost_in"]),
                             net=round(gross) - round(cost + p["cost_in"]), why_in=p["why"], why_out=why))   # so each row adds up as shown
    st["position"] = None


def open_position(st: dict, call: str, snap: dict, why: str):
    lot, price = snap["lot"], snap["fut"]["price"]
    if st["cash"] < price * lot * MARGIN:
        st["halted"] = True                                   # not enough pretend money left for one lot
        return
    side = "buy" if call == "up" else "sell"
    fill = price * (1 + SLIP if side == "buy" else 1 - SLIP)
    cost = charges(fill * lot, side)
    st["cash"] -= cost
    st["position"] = dict(index=snap["index"], side="long" if call == "up" else "short", lot=lot, entry=fill, opened=snap["ts"], cost_in=cost, why=why,
                          exchange=snap.get("exchange"), fut_symbol=snap.get("fut_symbol"), last=price)


def trade(st: dict, call: str, snap: dict, kind: str):
    """One lot of the future follows every call. kind: 'read' during the day, 'squareoff' near the close, 'outlook' after it."""
    pos = st["position"]
    want = dict(up="long", down="short").get(call)
    if pos and pos["index"] != snap["index"]:
        # The read has moved to the other index, whose price says nothing about this position. Close it at its own
        # future's price if this run fetched one, otherwise at the last price seen for it. Never at snap's price.
        held = snap.get("held") or {}
        fresh = held.get("price") if held.get("index") == pos["index"] else None
        if fresh:
            close_position(st, fresh, snap["ts"], INDEX_CHANGED)
        else:
            close_position(st, pos.get("last") or pos["entry"], snap["ts"], INDEX_CHANGED + " (closed at its last known price)")
        pos = None
    elif pos:
        pos["last"] = snap["fut"]["price"]
    if kind == "squareoff":
        if pos:
            close_position(st, snap["fut"]["price"], snap["ts"], "End of day")
        return
    if pos and pos["side"] != want:
        close_position(st, snap["fut"]["price"], snap["ts"], "The read turned to range" if want is None else "The read flipped")
        pos = None
    if want and not pos:
        open_position(st, call, snap, "Outlook for the next morning" if kind == "outlook" else "Half-hourly read")


def repair(st: dict) -> list[str]:
    """Undo trades that an earlier version closed at the other index's price (a SENSEX position "closed" at a NIFTY
    price, or the reverse). Each is re-closed at the last price read for its own index, and the cash and the daily
    values since are put right. Returns a line for each trade corrected; a state with nothing wrong is left alone."""
    notes = []
    for t in st["trades"]:
        if not t["why_out"].startswith(INDEX_CHANGED) or abs(t["exit"] / t["entry"] - 1) <= 0.2:
            continue                                           # an index cannot move a fifth overnight: its limits stop it
        seen = [r for r in st["reads"] if r["index"] == t["index"] and r["ts"] <= t["closed"]]
        way = 1 if t["side"] == "long" else -1
        side = "sell" if way == 1 else "buy"
        price = seen[-1]["fut"] if seen else t["entry"]
        fill = price * (1 - SLIP if side == "sell" else 1 + SLIP)
        cost_was, cost = charges(t["exit"] * t["lot"], side), charges(fill * t["lot"], side)
        gross = (fill - t["entry"]) * t["lot"] * way
        fix = (gross - cost) - ((t["exit"] - t["entry"]) * t["lot"] * way - cost_was)
        fees = round(t["charges"] - cost_was + cost)
        notes.append(f"corrected a {t['index']} trade that was closed at another index's price: result Rs {t['net']:,.0f} becomes Rs {round(gross) - fees:,.0f}")
        t.update(exit=round(fill, 2), points=round((fill - t["entry"]) * way, 2), gross=round(gross), charges=fees, net=round(gross) - fees,
                 why_out=INDEX_CHANGED + " (closed at its last known price)")
        st["cash"] += fix
        for e in st["equity_days"]:
            if e["d"] >= t["closed"][:10]:
                e["eq"] = round(e["eq"] + fix)
    return notes


# ----------------------------------------------------------------------------------------------- range account
# A second pretend account. When the read says "range" it sells a call just above the upper level and a put just
# below the lower one, and buys the next call and put further out so the loss is capped. It keeps the premium
# if the index stays between the two. Everything is closed the same day.

def new_account() -> dict:
    return dict(cash=CAPITAL, position=None, trades=[], equity_days=[], halted=False)


def legs_for(snap: dict, sup: float, res: float) -> dict | None:
    rows = sorted(snap["chain"], key=lambda s: s["strike"])
    by = {s["strike"]: s for s in rows}
    nearby = [s["strike"] for s in rows if abs(s["strike"] - snap["spot"]) <= snap["spot"] * 0.01]
    gaps = [b - a for a, b in zip(nearby, nearby[1:])]
    if not gaps or sup is None or res is None:
        return None
    width = 2 * min(gaps)
    sc, sp = res, sup                                          # sell at the two walls
    lc, lp = sc + width, sp - width
    if not all(k in by for k in (sc, lc, sp, lp)) or not (sp < snap["spot"] < sc):
        return None
    px = dict(sc=by[sc]["ce_ltp"], lc=by[lc]["ce_ltp"], sp=by[sp]["pe_ltp"], lp=by[lp]["pe_ltp"])
    if min(px.values()) <= 0:
        return None
    return dict(sc=sc, lc=lc, sp=sp, lp=lp, width=width, px=px)


def range_value(pos: dict, snap: dict) -> float | None:
    """What it would cost, per unit, to buy the position back now. None if a price is missing."""
    by = {s["strike"]: s for s in snap["chain"]}
    try:
        c = by[pos["sc"]]["ce_ltp"] - by[pos["lc"]]["ce_ltp"] + by[pos["sp"]]["pe_ltp"] - by[pos["lp"]]["pe_ltp"]
    except KeyError:
        return None
    return max(0.0, c)


def range_open(acct: dict, snap: dict, cur: dict) -> str | None:
    """Open a position if the read is a range and the premium is worth the charges. Returns why not, if not."""
    legs = legs_for(snap, cur.get("support"), cur.get("resistance"))
    if legs is None:
        return "the option prices needed were not available"
    px, lot = legs["px"], snap["lot"]
    credit = (px["sc"] - OPT_SLIP(px["sc"])) - (px["lc"] + OPT_SLIP(px["lc"])) + (px["sp"] - OPT_SLIP(px["sp"])) - (px["lp"] + OPT_SLIP(px["lp"]))
    if credit <= 0:
        return "there was no premium left to collect"
    worst = (legs["width"] - credit) * lot                     # most one lot can lose
    lots = int(acct["cash"] * RISK // worst) if worst > 0 else 0
    if lots < 1:
        acct["halted"] = acct["cash"] * RISK < worst and acct["cash"] < CAPITAL * 0.5
        return f"one lot would risk more than {RISK:.0%} of the account"
    qty = lot * lots
    cost_in = sum(option_charges(px[k] * qty, "sell" if k in ("sc", "sp") else "buy") for k in px)
    if credit * qty < 3 * 2 * cost_in:                         # premium must be at least three times the round-trip charges
        return "the premium was too thin to cover charges"
    acct["cash"] += credit * qty - cost_in
    acct["position"] = dict(index=snap["index"], opened=snap["ts"], qty=qty, lots=lots, credit=round(credit, 2), cost_in=cost_in, worst=round(worst * lots),
                            **{k: legs[k] for k in ("sc", "lc", "sp", "lp", "width")})
    return None


def range_close(acct: dict, snap: dict, why: str):
    p = acct["position"]
    by = {s["strike"]: s for s in snap["chain"]} if p["index"] == snap["index"] else {}   # another index's strikes are not these options
    px = dict(sc=by[p["sc"]]["ce_ltp"], lc=by[p["lc"]]["ce_ltp"], sp=by[p["sp"]]["pe_ltp"], lp=by[p["lp"]]["pe_ltp"]) if all(k in by for k in (p["sc"], p["lc"], p["sp"], p["lp"])) else None
    if px is None:                                             # prices gone: assume the worst side has gone fully against it
        debit, cost_out = float(p["width"]), 4 * 23.6
    else:
        debit = (px["sc"] + OPT_SLIP(px["sc"])) - max(0.0, px["lc"] - OPT_SLIP(px["lc"])) + (px["sp"] + OPT_SLIP(px["sp"])) - max(0.0, px["lp"] - OPT_SLIP(px["lp"]))
        debit = min(max(debit, 0.0), float(p["width"]) + 2.0)
        cost_out = sum(option_charges(px[k] * p["qty"], "buy" if k in ("sc", "sp") else "sell") for k in px)
    acct["cash"] -= debit * p["qty"] + cost_out
    gross = (p["credit"] - debit) * p["qty"]
    acct["trades"].append(dict(index=p["index"], opened=p["opened"], closed=snap["ts"], lots=p["lots"], sell_call=p["sc"], sell_put=p["sp"], width=p["width"],
                               credit=p["credit"], debit=round(debit, 2), gross=round(gross), charges=round(p["cost_in"] + cost_out),
                               net=round(gross) - round(p["cost_in"] + cost_out), worst=p["worst"], why_out=why))
    acct["position"] = None


def range_step(acct: dict, cur: dict, snap: dict, m: int) -> str | None:
    """Manage the range account at one read. Returns a short note for the read, if there is something to say."""
    p = acct["position"]
    if p:
        value = range_value(p, snap) if p["index"] == snap["index"] else None
        why = (INDEX_CHANGED if p["index"] != snap["index"] else
               "End of day" if m >= SQUARE_OFF or cur["kind"] == "outlook" else
               "The index went through a sold level" if not (p["sp"] < snap["spot"] < p["sc"]) else
               "The read turned to a direction" if cur["call"] != "range" else
               "Loss reached twice the premium collected" if value is not None and value >= 3 * p["credit"] else
               "Most of the premium was earned" if value is not None and value <= 0.4 * p["credit"] else None)
        if why:
            range_close(acct, snap, why)
            return f"Range account: position closed. {why}."
        return None
    if cur["kind"] != "read" or cur["call"] != "range" or m > LAST_ENTRY or acct["halted"]:
        return None
    reason = range_open(acct, snap, cur)
    q = acct["position"]
    return (f"Range account: sold the {q['sc']:,.0f} call and the {q['sp']:,.0f} put, {q['lots']} lot{'s' if q['lots'] > 1 else ''}, for {q['credit']:.1f} points of premium." if q
            else f"Range account: no position, because {reason}.")


def range_equity(acct: dict, snap: dict | None) -> float:
    p = acct["position"]
    if not p or not snap or p["index"] != snap["index"]:
        return acct["cash"]
    v = range_value(p, snap)
    return acct["cash"] - (v if v is not None else p["credit"]) * p["qty"]


def equity(st: dict, snap: dict | None = None) -> float:
    p = st["position"]
    if not p or not snap or p["index"] != snap["index"]:
        return st["cash"]
    return st["cash"] + (snap["fut"]["price"] - p["entry"]) * p["lot"] * (1 if p["side"] == "long" else -1)


# ----------------------------------------------------------------------------------------------- one run

def minutes(now: datetime) -> int:
    return now.hour * 60 + now.minute


def run(st: dict, snap: dict, now: datetime) -> str:
    """Advance the state by one read. Returns a one-line note on what was done."""
    today = str(now.date())
    m = minutes(now)
    if now.weekday() >= 5:
        return "weekend: no read"
    if not snap.get("traded_today", True):
        return "the market has not traded today: no read"
    if m < FIRST_READ:
        return "before the first read of the day"
    last = st["reads"][-1] if st["reads"] else None
    if last and last["ts"][:10] == today:
        gap = (now - datetime.fromisoformat(last["ts"])).total_seconds() / 60
        if last["kind"] == "outlook":
            return "today's closing read is already done"
        if gap < MIN_GAP and m < CLOSE:
            return f"last read was {gap:.0f} minutes ago: skipped"
    if st["day"] != today:                                    # first read of a new session
        st["day"], st["day_first"], st["prev"] = today, compact(snap), None
    prev = st["prev"] if st["prev"] and st["prev"].get("index") == snap["index"] else None

    if m >= CLOSE:                                            # after the close: tomorrow's outlook, from the whole day
        cur = read_market(snap, st["day_first"] if st["day_first"] and st["day_first"].get("index") == snap["index"] and st["day_first"]["ts"] != snap["ts"] else None)
        cur["kind"] = "outlook"
        rng = snap["fut"]["high"] - snap["fut"]["low"]
        where = (snap["fut"]["price"] - snap["fut"]["low"]) / rng if rng > 0 else 0.5
        cur["headline"] = ("Outlook for tomorrow morning: " + cur["headline"][0].lower() + cur["headline"][1:] +
                           f" The index closed in the {'top' if where > 0.66 else 'bottom' if where < 0.34 else 'middle'} third of the day's range.")
    else:
        cur = read_market(snap, prev)
        cur["kind"] = "read"
    cur["check"] = check_last(last, snap, prev)
    cur["events"] = events(last, cur, snap, prev)
    if cur["kind"] == "read" and m >= SQUARE_OFF:
        trade(st, "range", snap, "squareoff")
        cur["note"] = "Last read before the close: any paper position is closed and no new one is opened."
    else:
        trade(st, cur["call"], snap, cur["kind"])
    cur["position"] = st["position"]["side"] if st["position"] else None
    acct = st.setdefault("range", new_account())
    cur["range_note"] = range_step(acct, cur, snap, m)
    cur["range_open"] = bool(acct["position"])
    req = round(range_equity(acct, snap))
    if acct["equity_days"] and acct["equity_days"][-1]["d"] == today:
        acct["equity_days"][-1]["eq"] = req
    else:
        acct["equity_days"].append(dict(d=today, eq=req))
    acct["equity_days"] = acct["equity_days"][-260:]
    st["reads"].append(cur)
    st["reads"] = st["reads"][-400:]
    st["prev"] = compact(snap)
    eq = round(equity(st, snap))
    if st["equity_days"] and st["equity_days"][-1]["d"] == today:
        st["equity_days"][-1]["eq"] = eq
    else:
        st["equity_days"].append(dict(d=today, eq=eq))
    st["equity_days"] = st["equity_days"][-260:]
    return f"{cur['kind']} at {snap['ts'][11:16]}: {cur['index']} {cur['call']}"


def tally(reads: list[dict]) -> dict:
    done = [r for r in reads if r.get("result")]
    def count(rs):
        c = dict(right=sum(r["result"] == "right" for r in rs), wrong=sum(r["result"] == "wrong" for r in rs), flat=sum(r["result"] == "flat" for r in rs))
        c["rate"] = round(c["right"] / (c["right"] + c["wrong"]) * 100) if c["right"] + c["wrong"] else None
        return c
    return dict(all=count(done), direction=count([r for r in done if r["call"] != "range"]), range=count([r for r in done if r["call"] == "range"]))


# Pass marks the paper account must reach before real money is worth considering. Set before the results came in.
NEED_TRADES, NEED_WEEKS, MAX_FALL, NEED_GOOD_WEEKS = 100, 8, 0.10, 0.60


def pass_marks(trades: list[dict], weeks: list[dict]) -> dict:
    net = sum(t["net"] for t in trades)
    run = peak = fall = 0.0
    for t in trades:                                           # deepest fall of the running result, trade by trade
        run += t["net"]
        peak = max(peak, run)
        fall = max(fall, peak - run)
    traded = [w for w in weeks if w["trades"]]
    good = sum(w["net"] > 0 for w in traded)
    avg = net / len(trades) if trades else 0.0
    marks = [
        dict(name="Enough trades to judge", target=f"At least {NEED_TRADES} closed trades", now=f"{len(trades)} so far", met=len(trades) >= NEED_TRADES),
        dict(name="Long enough", target=f"At least {NEED_WEEKS} weeks with trades", now=f"{len(traded)} so far", met=len(traded) >= NEED_WEEKS),
        dict(name="Profitable after charges", target="The account is up, and the average trade makes money after charges",
             now=(f"{'Up' if net >= 0 else 'Down'} Rs {abs(net):,.0f}; the average trade {'makes' if avg >= 0 else 'loses'} Rs {abs(avg):,.0f}" if trades else "No trades yet"),
             met=bool(trades) and net > 0 and avg > 0),
        dict(name="Losses stay survivable", target=f"Deepest fall no more than Rs {CAPITAL * MAX_FALL:,.0f} ({MAX_FALL:.0%} of the account)",
             now=f"Deepest fall so far Rs {fall:,.0f}" if trades else "No trades yet", met=bool(trades) and fall <= CAPITAL * MAX_FALL),
        dict(name="Steady, not lucky", target=f"Money made in at least {NEED_GOOD_WEEKS:.0%} of the weeks traded",
             now=f"{good} of {len(traded)} weeks" if traded else "No weeks yet", met=bool(traded) and good / len(traded) >= NEED_GOOD_WEEKS),
    ]
    broken = bool(trades) and fall > CAPITAL * MAX_FALL
    return dict(marks=marks, met=sum(m["met"] for m in marks), of=len(marks), ready=all(m["met"] for m in marks), broken=broken)


def week_of(day: str) -> str:
    d = datetime.fromisoformat(day[:10]).date()
    return str(d - timedelta(days=d.weekday()))


def range_view(acct: dict, snap: dict | None, day: str) -> dict:
    weeks: dict[str, dict] = {}
    for t in acct["trades"]:
        w = weeks.setdefault(week_of(t["closed"]), dict(week=week_of(t["closed"]), trades=0, net=0))
        w["trades"] += 1
        w["net"] += t["net"]
    eq = round(range_equity(acct, snap))
    start_eq = next((e["eq"] for e in reversed(acct["equity_days"]) if e["d"] < day), CAPITAL)
    wins = [t for t in acct["trades"] if t["net"] > 0]
    p = acct["position"]
    return dict(capital=CAPITAL, equity=eq, pnl=round(eq - CAPITAL), pnl_pct=round((eq / CAPITAL - 1) * 100, 2), halted=acct["halted"],
                position=p and {k: p[k] for k in ("index", "opened", "lots", "sc", "lc", "sp", "lp", "credit", "worst", "qty")},
                day_pnl=round(eq - start_eq), day_trades=sum(t["closed"][:10] == day for t in acct["trades"]), trades=acct["trades"][-60:][::-1], count=len(acct["trades"]),
                win_pct=round(len(wins) / len(acct["trades"]) * 100) if acct["trades"] else None, charges=sum(t["charges"] for t in acct["trades"]),
                history=acct["equity_days"], weeks=sorted(weeks.values(), key=lambda w: w["week"], reverse=True)[:26],
                ready=pass_marks(acct["trades"], list(weeks.values())))


def view(st: dict, snap: dict | None, now: datetime, live: bool) -> dict:
    reads, today = st["reads"], str(now.date())
    latest = reads[-1] if reads else None
    day = latest["ts"][:10] if latest else today
    weeks: dict[str, dict] = {}
    for r in reads:
        if r.get("result"):
            w = weeks.setdefault(week_of(r["ts"]), dict(week=week_of(r["ts"]), right=0, wrong=0, flat=0, trades=0, net=0))
            w[r["result"]] += 1
    for t in st["trades"]:
        w = weeks.setdefault(week_of(t["closed"]), dict(week=week_of(t["closed"]), right=0, wrong=0, flat=0, trades=0, net=0))
        w["trades"] += 1
        w["net"] += t["net"]
    eq = round(equity(st, snap))
    day_trades = [t for t in st["trades"] if t["closed"][:10] == day]
    start_eq = next((e["eq"] for e in reversed(st["equity_days"]) if e["d"] < day), CAPITAL)
    todays = [r for r in reads if r["ts"][:10] == day]
    wins = [t for t in st["trades"] if t["net"] > 0]
    return dict(updated=now.isoformat(timespec="minutes"), live=live, latest=latest, day=day, today=todays[::-1],
                record=tally(reads), record_today=tally(todays)["all"],
                outlook=next((r for r in reversed(reads) if r["kind"] == "outlook"), None),
                paper=dict(capital=CAPITAL, equity=eq, pnl=round(eq - CAPITAL), pnl_pct=round((eq / CAPITAL - 1) * 100, 2), position=st["position"], halted=st["halted"],
                           day_pnl=round(eq - start_eq), day_trades=len(day_trades), trades=st["trades"][-60:][::-1], count=len(st["trades"]),
                           win_pct=round(len(wins) / len(st["trades"]) * 100) if st["trades"] else None, charges=sum(t["charges"] for t in st["trades"]),
                           history=st["equity_days"]),
                weeks=sorted(weeks.values(), key=lambda w: w["week"], reverse=True)[:26], band=BAND, ready=pass_marks(st["trades"], list(weeks.values())),
                range=range_view(st.get("range") or new_account(), snap, day))


def main(argv: list[str]) -> int:
    source = argv[argv.index("--source") + 1] if "--source" in argv else "groww"
    now = datetime.now(IST)
    if source == "demo":
        st = new_state()
        d = now.date() - timedelta(days=9)
        while d <= now.date():                               # replay the last several sessions so the page has something to show
            if d.weekday() < 5:
                for mm in list(range(FIRST_READ, CLOSE, 30)) + [CLOSE + 5]:
                    t = datetime(d.year, d.month, d.day, mm // 60, mm % 60, tzinfo=IST)
                    if t <= now:
                        snap = demo_snapshot(t)
                        run(st, snap, t)
            d += timedelta(days=1)
        last_t = datetime.fromisoformat(st["reads"][-1]["ts"]) if st["reads"] else now
        FILE.write_text(json.dumps(dict(view=view(st, demo_snapshot(last_t), last_t, False), state=st), indent=1))
        print(f"demo: {len(st['reads'])} reads, {len(st['trades'])} trades, value Rs {equity(st):,.0f}; range account {len(st['range']['trades'])} trades, value Rs {st['range']['cash']:,.0f}")
        return 0
    g = groww_client()
    if g is None:
        print("No Groww credentials in the environment yet, so there is nothing to read. Add them as repository secrets to switch this on.")
        return 0
    if now.weekday() >= 5 or not (OPEN <= minutes(now) <= CLOSE + 150):
        print("outside market hours: no read")
        return 0
    st = json.loads(FILE.read_text())["state"] if FILE.exists() and json.loads(FILE.read_text()).get("view", {}).get("live") else new_state()
    snap = groww_snapshot(g, now, probe="--probe" in argv)
    if "--probe" in argv:
        print("snapshot:", {k: v for k, v in (snap or {}).items() if k != "chain"}, "strikes:", len((snap or {}).get("chain", [])))
        return 0
    if snap is None or not snap["chain"] or not snap["spot"]:
        print("PROBLEM: the data came back empty, so no read was made.")
        return 2
    for line in repair(st):
        print(line)
    pos = st["position"]
    if pos and pos["index"] != snap["index"] and pos.get("fut_symbol") and snap.get("traded_today", True):
        try:                                                   # the position is in the other index: get that future's own price to close it at
            q = g.get_quote(exchange=pos["exchange"], segment=g.SEGMENT_FNO, trading_symbol=pos["fut_symbol"])
            snap["held"] = dict(index=pos["index"], price=num(q.get("last_price")))
        except Exception as e:
            print(f"could not fetch {pos['fut_symbol']} ({type(e).__name__}): the position will be closed at its last known price")
    note = run(st, snap, now)
    print(note)
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(dict(view=view(st, snap, now, True), state=st), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
