"""Search for better strategy settings, then check them on data the search never saw.

    python -m agent.tune --symbols BTC/USD,ETH/USD --exchange bitstamp
    python -m agent.tune --symbols BTC/USD,ETH/USD --timeframes 1h,4h --days 900

How it avoids fooling you:
  1. The history is split by time: the first 70% is the TRAIN period, the last
     30% is the TEST period.
  2. Every combination of settings is scored on TRAIN only.
  3. The best ones are then run once on TEST. TEST results are what you should
     believe; TRAIN results are always too optimistic.
  4. Settings are judged across all symbols together, so a combination that
     only works on one coin by luck scores worse.

The score is avg trade / std * sqrt(trades): it rewards an edge that is both
positive and consistent, and penalises results built on very few trades.

No Claude calls are made, so this costs nothing to run.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
import math
import time

import numpy as np

from .backtest import fetch_history, prepare, simulate
from .config import Settings
from .strategy import StrategyParams

GRID = {
    "ema": [(8, 21), (12, 26), (20, 50)],
    "ema_trend": [100, 200],
    "rsi_buy_max": [60, 70, 80],
    "rsi_exit": [75, 85, 101],  # 101 = no RSI exit
    "stop_atr": [1.5, 2.0, 3.0],
    "tp_atr": [2.0, 3.0, 4.0, 6.0],
}
TRAIN_FRACTION = 0.7


def score(trades: list[float]) -> float:
    if len(trades) < 2:
        return -math.inf
    sd = float(np.std(trades, ddof=1))
    return float(np.mean(trades)) / sd * math.sqrt(len(trades)) if sd > 0 else -math.inf


def evaluate(s: Settings, prepared: dict, p: StrategyParams, stop: float, tp: float, part: str) -> dict:
    """Run one setting on every symbol for the TRAIN or TEST part and pool the results."""
    ss = dataclasses.replace(s, stop_atr_mult=stop, take_profit_atr_mult=tp)
    trades, rets, dds = [], [], []
    for sym, (x, split) in prepared.items():
        lo, hi = (0, split) if part == "train" else (split, len(x.close))
        r = simulate(ss, x, p, sym, lo, hi)
        trades += r["trade_returns"]
        rets.append(r["total_return"])
        dds.append(r["max_drawdown"])
    wins = sum(t for t in trades if t > 0)
    losses = -sum(t for t in trades if t <= 0)
    return {
        "trades": len(trades),
        "avg": float(np.mean(trades)) if trades else 0.0,
        "win": sum(t > 0 for t in trades) / len(trades) if trades else 0.0,
        "pf": wins / losses if losses > 0 else (math.inf if wins else 0.0),
        "ret": float(np.mean(rets)),
        "dd": float(min(dds)),
        "score": score(trades),
    }


def fmt_pf(v: float) -> str:
    return " inf" if v == math.inf else f"{v:4.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Tune strategy settings with a train/test split (no Claude calls)")
    ap.add_argument("--symbols", default=None, help="comma-separated, default: SYMBOLS from .env")
    ap.add_argument("--timeframes", default="1h,4h")
    ap.add_argument("--days", type=int, default=900, help="days of history to download (default 900)")
    ap.add_argument("--exchange", default=None, help="price source, default: EXCHANGE from .env")
    ap.add_argument("--min-trades", type=int, default=30, help="minimum TRAIN trades (all symbols) to be ranked")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--refresh", action="store_true", help="ignore the download cache")
    a = ap.parse_args()

    s = Settings()
    if a.exchange:
        s.exchange = a.exchange
    s.data_dir.mkdir(parents=True, exist_ok=True)
    symbols = [x.strip() for x in a.symbols.split(",")] if a.symbols else s.symbols
    timeframes = [x.strip() for x in a.timeframes.split(",")]

    # ---- download history once per symbol and timeframe
    import ccxt

    tf_seconds = {tf: ccxt.Exchange.parse_timeframe(tf) for tf in timeframes}
    history = {}
    for tf in timeframes:
        st = dataclasses.replace(s, timeframe=tf)
        bars = int(a.days * 86400 / tf_seconds[tf])
        for sym in symbols:
            print(f"downloading {sym} {tf} from {s.exchange} (~{bars} candles)...", flush=True)
            df = fetch_history(st, sym, bars, a.refresh)
            history[(tf, sym)] = df
            split_at = df.index[int(len(df) * TRAIN_FRACTION)]
            print(f"   {len(df)} candles {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}, "
                  f"TEST starts {split_at:%Y-%m-%d}")
            if len(df) < 1000:
                print("   warning: not much history here; results will be unreliable. "
                      "Kraken only serves ~720 candles: try --exchange bitstamp")

    combos = list(itertools.product(timeframes, GRID["ema"], GRID["ema_trend"], GRID["rsi_buy_max"],
                                    GRID["rsi_exit"], GRID["stop_atr"], GRID["tp_atr"]))
    print(f"\ntesting {len(combos)} combinations on the TRAIN period...", flush=True)

    # indicator arrays depend only on (timeframe, EMA lengths): compute each once
    cache: dict = {}

    def prepared_for(tf, p):
        key = (tf, p.ema_fast, p.ema_slow, p.ema_trend)
        if key not in cache:
            cache[key] = {}
            for sym in symbols:
                df = history[(tf, sym)]
                cache[key][sym] = (prepare(df, p), int(len(df) * TRAIN_FRACTION))
        return cache[key]

    rows = []
    t0 = time.time()
    for n, (tf, (f, sl), tr, rb, rx, stop, tp) in enumerate(combos, 1):
        p = StrategyParams(f, sl, tr, rb, rx)
        res = evaluate(s, prepared_for(tf, p), p, stop, tp, "train")
        rows.append({"timeframe": tf, "params": p, "stop": stop, "tp": tp, "train": res})
        if n % 100 == 0:
            print(f"   {n}/{len(combos)} ({time.time() - t0:.0f}s)", flush=True)

    # ---- baseline: the settings currently in .env
    base_p, base_tf = s.strategy, s.timeframe
    baseline = None
    if base_tf in timeframes:
        pre = prepared_for(base_tf, base_p)
        baseline = {
            "train": evaluate(s, pre, base_p, s.stop_atr_mult, s.take_profit_atr_mult, "train"),
            "test": evaluate(s, pre, base_p, s.stop_atr_mult, s.take_profit_atr_mult, "test"),
        }

    ranked = sorted((r for r in rows if r["train"]["trades"] >= a.min_trades),
                    key=lambda r: r["train"]["score"], reverse=True)
    top = ranked[: a.top]
    for r in top:
        r["test"] = evaluate(s, prepared_for(r["timeframe"], r["params"]), r["params"], r["stop"], r["tp"], "test")

    # ---- save everything
    out = s.data_dir / "tune_results.csv"
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timeframe", "ema_fast", "ema_slow", "ema_trend", "rsi_buy_max", "rsi_exit", "stop_atr", "tp_atr",
                    "train_trades", "train_avg", "train_win", "train_pf", "train_ret", "train_dd", "train_score",
                    "test_trades", "test_avg", "test_pf", "test_ret", "test_dd"])
        for r in sorted(rows, key=lambda r: r["train"]["score"], reverse=True):
            p, tr_, te = r["params"], r["train"], r.get("test", {})
            w.writerow([r["timeframe"], p.ema_fast, p.ema_slow, p.ema_trend, p.rsi_buy_max, p.rsi_exit, r["stop"], r["tp"],
                        tr_["trades"], tr_["avg"], tr_["win"], tr_["pf"], tr_["ret"], tr_["dd"], tr_["score"],
                        te.get("trades", ""), te.get("avg", ""), te.get("pf", ""), te.get("ret", ""), te.get("dd", "")])

    # ---- report
    print(f"\nSymbols: {', '.join(symbols)}   (TRAIN = first {TRAIN_FRACTION:.0%} of history, TEST = the rest)")
    print("avg = average result per trade after fees, PF = profit factor (gains / losses, above 1 is profitable)")
    print("ret = average account return across symbols, dd = worst drawdown\n")
    if baseline:
        b = baseline
        print(f"Current settings ({base_tf}, {base_p.describe()}, stop {s.stop_atr_mult:g}, tp {s.take_profit_atr_mult:g}):")
        print(f"   TRAIN {b['train']['trades']:4d} trades  avg {b['train']['avg']:+.2%}  PF {fmt_pf(b['train']['pf'])}")
        print(f"   TEST  {b['test']['trades']:4d} trades  avg {b['test']['avg']:+.2%}  PF {fmt_pf(b['test']['pf'])}"
              f"  ret {b['test']['ret']:+.2%}  dd {b['test']['dd']:.2%}\n")

    if not top:
        print(f"No combination made at least {a.min_trades} TRAIN trades. Download more history (--days) "
              "or lower --min-trades.")
        return

    print(f"Top {len(top)} by TRAIN score, with their TEST results:")
    print("  #  tf   EMA fast/slow/trend  RSI buy<  exit>  stop  tp  |  TRAIN trades   avg    PF  |  TEST trades   avg    PF     ret     dd")
    for i, r in enumerate(top, 1):
        p, tr_, te = r["params"], r["train"], r["test"]
        exit_txt = "off" if p.rsi_exit > 100 else f"{p.rsi_exit:g}"
        print(f" {i:2d}  {r['timeframe']:3s}  {p.ema_fast:4d}/{p.ema_slow:3d}/{p.ema_trend:3d}        "
              f"{p.rsi_buy_max:5g}  {exit_txt:>5s}  {r['stop']:4g}  {r['tp']:3g} |  {tr_['trades']:6d}  {tr_['avg']:+.2%}  "
              f"{fmt_pf(tr_['pf'])} |  {te['trades']:5d}  {te['avg']:+.2%}  {fmt_pf(te['pf'])}  {te['ret']:+.2%}  {te['dd']:.2%}")

    best = top[0]
    te = best["test"]
    positive_top5 = sum(r["test"]["avg"] > 0 for r in top[:5])
    passed = te["trades"] >= 10 and te["avg"] > 0 and te["pf"] > 1.1
    print("\nVerdict:")
    if passed and positive_top5 >= 3:
        print(f"  PROMISING: the #1 setting stayed profitable on unseen data ({te['trades']} trades, avg {te['avg']:+.2%}),")
        print(f"  and {positive_top5} of the top 5 did too. Paper trade it before risking money.")
    elif passed:
        print(f"  WEAK: #1 was profitable on unseen data, but only {positive_top5} of the top 5 were.")
        print("  That pattern often means luck. Paper trade it and be sceptical.")
    else:
        print("  NOT READY: the best TRAIN setting did not hold up on unseen data.")
        print("  Don't trade this strategy live. Try more history (--days), other coins, or a different strategy.")
        print(f"\nAll {len(rows)} results saved to {out}")
        return

    p = best["params"]
    print("\nTo paper trade the #1 setting, put these lines in .env:")
    print(f"  TIMEFRAME={best['timeframe']}")
    print(f"  EMA_FAST={p.ema_fast}\n  EMA_SLOW={p.ema_slow}\n  EMA_TREND={p.ema_trend}")
    print(f"  RSI_BUY_MAX={p.rsi_buy_max:g}\n  RSI_EXIT={p.rsi_exit:g}")
    print(f"  STOP_ATR_MULT={best['stop']:g}\n  TAKE_PROFIT_ATR_MULT={best['tp']:g}")
    print(f"\nAll {len(rows)} results saved to {out}")


if __name__ == "__main__":
    main()
