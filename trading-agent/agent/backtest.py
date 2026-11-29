"""Backtest the rules strategy plus risk limits on historical candles (no Claude calls).

    python -m agent.backtest --symbol BTC/USD --timeframe 1h --bars 3000
    python -m agent.backtest --symbol BTC/USD --bars 20000 --exchange bitstamp

Claude only filters signals, so if the rules alone lose money here, the agent
will most likely lose money live too. Check this before going live.

The simulation computes indicators once and only steps through bars where
something can happen (a buy signal while flat, or any bar while holding),
which gives exactly the same result as replaying every bar, but much faster.
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .broker import PAPER_SLIPPAGE, make_exchange
from .config import Settings
from .indicators import add_indicators, ohlcv_to_df
from .risk import Position, RiskManager, RiskState
from .strategy import StrategyParams


# ---------------------------------------------------------------- data
def fetch_history(s: Settings, symbol: str, bars: int, refresh: bool = False) -> pd.DataFrame:
    """Download candles (paginated), cached in data/cache for 6 hours."""
    cache_dir = s.data_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{s.exchange}_{symbol.replace('/', '-')}_{s.timeframe}_{bars}.csv"
    if cache.exists() and not refresh and time.time() - cache.stat().st_mtime < 6 * 3600:
        return pd.read_csv(cache, index_col="ts", parse_dates=["ts"])

    ex = make_exchange(s, with_keys=False)
    ms = ex.parse_timeframe(s.timeframe) * 1000
    since = ex.milliseconds() - bars * ms
    rows: list = []
    while len(rows) < bars:
        batch = ex.fetch_ohlcv(symbol, s.timeframe, since=since, limit=1000)
        if not batch:
            break
        rows += batch
        since = batch[-1][0] + ms
        if len(batch) < 2:
            break
    if not rows:
        raise SystemExit(f"{s.exchange} returned no candles for {symbol} {s.timeframe}")
    df = ohlcv_to_df(rows)
    df = df[~df.index.duplicated()].sort_index()
    df.to_csv(cache)
    return df


# ---------------------------------------------------------------- simulation
@dataclasses.dataclass
class Prepared:
    """Indicator arrays for one candle history and one set of EMA lengths."""
    close: np.ndarray
    high: np.ndarray
    low: np.ndarray
    fast: np.ndarray
    slow: np.ndarray
    trend: np.ndarray
    rsi: np.ndarray
    atr: np.ndarray
    times: list[datetime]


def prepare(df: pd.DataFrame, p: StrategyParams) -> Prepared:
    d = add_indicators(df, p)
    return Prepared(
        close=d["close"].to_numpy(float), high=d["high"].to_numpy(float), low=d["low"].to_numpy(float),
        fast=d["ema_fast"].to_numpy(float), slow=d["ema_slow"].to_numpy(float),
        trend=d["ema_trend"].to_numpy(float), rsi=d["rsi"].to_numpy(float), atr=d["atr"].to_numpy(float),
        times=list(d.index.to_pydatetime()),
    )


def signal_arrays(x: Prepared, p: StrategyParams) -> tuple[np.ndarray, np.ndarray]:
    """buy[i] / sell[i]: the rule's decision at bar i, using the closed bars i-1 and i-2
    (same as strategy.decide on live data, where the newest bar is still forming)."""
    n = len(x.close)
    buy = np.zeros(n, bool)
    sell = np.zeros(n, bool)
    if n < 3:
        return buy, sell
    pf, ps, cf, cs = x.fast[:-2], x.slow[:-2], x.fast[1:-1], x.slow[1:-1]
    with np.errstate(invalid="ignore"):
        buy[2:] = (pf <= ps) & (cf > cs) & (x.close[1:-1] > x.trend[1:-1]) & (x.rsi[1:-1] < p.rsi_buy_max)
        sell[2:] = ((pf >= ps) & (cf < cs)) | (x.rsi[1:-1] > p.rsi_exit)
    return buy, sell


def simulate(s: Settings, x: Prepared, p: StrategyParams, symbol: str = "SYM",
             start: int = 0, end: int | None = None) -> dict:
    """Simulate bars [start, end). Uses the stop/take-profit/risk settings in `s`."""
    end = len(x.close) if end is None else end
    first = max(start, p.warmup + 2)
    buy, sell = signal_arrays(x, p)
    buy_idx = np.flatnonzero(buy[first:end]) + first

    rm = RiskManager(s, RiskState(), use_kill_switch=False)
    PAPER_FEE = s.paper_fee_pct
    cash0 = s.paper_starting_cash
    cash, qty, pos = cash0, 0.0, None
    trades: list[float] = []
    peak, max_dd, equity = cash0, 0.0, cash0

    i = first
    while i < end:
        if pos is None:
            k = np.searchsorted(buy_idx, i)
            if k >= len(buy_idx):
                break
            i = int(buy_idx[k])
        price = x.close[i]
        equity = cash + qty * price
        rm.start_of_cycle(equity, now=x.times[i])

        if pos is not None:
            exit_px = None
            if x.low[i] <= pos.stop:
                exit_px = pos.stop
            elif x.high[i] >= pos.take_profit:
                exit_px = pos.take_profit
            elif sell[i]:
                exit_px = price
            if exit_px is not None:
                px = exit_px * (1 - PAPER_SLIPPAGE)
                cash += qty * px * (1 - PAPER_FEE)
                trades.append((px - pos.entry) / pos.entry - 2 * PAPER_FEE)
                qty, pos = 0.0, None
                rm.record_trade()
        elif rm.can_open()[0]:
            q, _ = rm.size_buy(symbol=symbol, price=price, atr=x.atr[i - 1], equity=equity, cash=cash,
                               exposure={symbol: 0.0}, claude_fraction=1.0)
            if q > 0:
                px = price * (1 + PAPER_SLIPPAGE)
                cash -= q * px * (1 + PAPER_FEE)
                qty = q
                stop, tp = rm.stops_for(px, x.atr[i - 1])
                pos = Position(q, px, stop, tp, str(x.times[i]))
                rm.record_trade()

        equity = cash + qty * price
        peak = max(peak, equity)
        max_dd = min(max_dd, equity / peak - 1)
        i += 1

    if pos is not None:  # mark an open position to the last close
        equity = cash + qty * x.close[end - 1]
    else:
        equity = cash
    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]
    tested = first < end
    return {
        "bars": end - start,
        "start": str(x.times[start]) if start < len(x.times) else "",
        "end": str(x.times[end - 1]) if end else "",
        "total_return": equity / cash0 - 1 if tested else 0.0,
        "buy_and_hold": float(x.close[end - 1] / x.close[first] - 1) if tested else 0.0,
        "max_drawdown": float(max_dd),
        "trades": len(trades),
        "win_rate": len(wins) / len(trades) if trades else 0.0,
        "avg_trade": float(np.mean(trades)) if trades else 0.0,
        "profit_factor": (sum(wins) / -sum(losses)) if losses and sum(losses) < 0 else (float("inf") if wins else 0.0),
        "trade_returns": trades,
    }


def run(s: Settings, symbol: str, df: pd.DataFrame, params: StrategyParams | None = None) -> dict:
    p = params or s.strategy
    r = simulate(s, prepare(df, p), p, symbol)
    r.pop("trade_returns")
    return r


# ---------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest the rules + risk limits (no Claude calls)")
    ap.add_argument("--symbol", default="BTC/USDT")
    ap.add_argument("--timeframe", default=None, help="default: TIMEFRAME from .env")
    ap.add_argument("--bars", type=int, default=3000)
    ap.add_argument("--exchange", default=None, help="price source, default: EXCHANGE from .env")
    ap.add_argument("--refresh", action="store_true", help="ignore the download cache")
    a = ap.parse_args()
    s = Settings()
    if a.timeframe:
        s.timeframe = a.timeframe
    if a.exchange:
        s.exchange = a.exchange
    s.data_dir.mkdir(parents=True, exist_ok=True)
    df = fetch_history(s, a.symbol, a.bars, a.refresh)
    r = run(s, a.symbol, df)
    print(f"\nBacktest {a.symbol} {s.timeframe} on {s.exchange}: {r['start']} -> {r['end']} ({r['bars']} bars)")
    print(f"  rules           : {s.strategy.describe()}")
    print(f"  stops           : stop {s.stop_atr_mult:g} x ATR, take-profit {s.take_profit_atr_mult:g} x ATR")
    print(f"  strategy return : {r['total_return']:+.2%}")
    print(f"  buy & hold      : {r['buy_and_hold']:+.2%}")
    print(f"  max drawdown    : {r['max_drawdown']:.2%}")
    print(f"  trades          : {r['trades']}  win rate {r['win_rate']:.0%}  avg {r['avg_trade']:+.2%}"
          f"  profit factor {r['profit_factor']:.2f}")
    print("  (note: the strategy only risks a slice of equity per trade, so compare drawdown, not just return)")


if __name__ == "__main__":
    main()
