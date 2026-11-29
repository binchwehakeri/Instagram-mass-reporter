"""Rules-based signal generator.

Long-only spot strategy:
  BUY  when the fast EMA crosses above the slow EMA, price is above the trend
       EMA (uptrend) and RSI is below RSI_BUY_MAX.
  SELL when the fast EMA crosses below the slow EMA, or RSI rises above RSI_EXIT.

Defaults: EMA 12 / 26 / 200, RSI_BUY_MAX 70, RSI_EXIT 80. All of them can be set
in .env, and `python -m agent.tune` searches for better values.

Signals are only proposals: Claude reviews every BUY/SELL, and the risk
manager has the final say on whether and how much to trade.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .indicators import add_indicators


@dataclass(frozen=True)
class StrategyParams:
    ema_fast: int = 12
    ema_slow: int = 26
    ema_trend: int = 200
    rsi_buy_max: float = 70.0
    rsi_exit: float = 80.0  # 101 or more disables the RSI exit

    @property
    def warmup(self) -> int:
        """Bars of history needed before signals are trusted."""
        return self.ema_trend + 10

    def describe(self) -> str:
        return (f"EMA {self.ema_fast}/{self.ema_slow}/{self.ema_trend}, "
                f"buy if RSI < {self.rsi_buy_max:g}, exit if RSI > {self.rsi_exit:g}")


DEFAULT_PARAMS = StrategyParams()
MIN_BARS = DEFAULT_PARAMS.warmup  # kept for backwards compatibility


@dataclass
class Signal:
    symbol: str
    action: str  # "buy" | "sell" | "hold"
    reason: str
    price: float
    atr: float
    metrics: dict = field(default_factory=dict)


def decide(prev_fast, prev_slow, cur_fast, cur_slow, cur_close, cur_trend, cur_rsi,
           in_position: bool, p: StrategyParams) -> tuple[str, str]:
    """The trading rule itself, shared by live trading, the backtest and the tuner."""
    crossed_up = prev_fast <= prev_slow and cur_fast > cur_slow
    crossed_down = prev_fast >= prev_slow and cur_fast < cur_slow
    if not in_position and crossed_up and cur_close > cur_trend and cur_rsi < p.rsi_buy_max:
        return "buy", (f"EMA{p.ema_fast} crossed above EMA{p.ema_slow} in an uptrend, "
                       f"RSI < {p.rsi_buy_max:g}")
    if in_position and crossed_down:
        return "sell", f"EMA{p.ema_fast} crossed below EMA{p.ema_slow}"
    if in_position and cur_rsi > p.rsi_exit:
        return "sell", f"RSI above {p.rsi_exit:g} (overbought)"
    return "hold", "no setup"


def generate_signal(symbol: str, df: pd.DataFrame, in_position: bool,
                    params: StrategyParams = DEFAULT_PARAMS) -> Signal:
    if len(df) < params.warmup:
        last = float(df["close"].iloc[-1]) if len(df) else 0.0
        return Signal(symbol, "hold", f"only {len(df)} bars, need {params.warmup}", last, 0.0)

    d = add_indicators(df, params)
    # use the last *closed* candle; the final row is still forming
    cur, prev = d.iloc[-2], d.iloc[-3]
    price = float(d["close"].iloc[-1])

    metrics = {
        "close": round(price, 6),
        "ema_fast": round(float(cur.ema_fast), 6),
        "ema_slow": round(float(cur.ema_slow), 6),
        "ema_trend": round(float(cur.ema_trend), 6),
        "rsi": round(float(cur.rsi), 2),
        "atr": round(float(cur.atr), 6),
        "atr_pct": round(float(cur.atr) / price * 100, 3),
        "volume_vs_avg": round(float(cur.volume / cur.vol_avg), 2) if cur.vol_avg else None,
        "change_24_bars_pct": round((price / float(d["close"].iloc[-25]) - 1) * 100, 2),
    }

    action, reason = decide(prev.ema_fast, prev.ema_slow, cur.ema_fast, cur.ema_slow,
                            cur.close, cur.ema_trend, cur.rsi, in_position, params)
    return Signal(symbol, action, reason, price, float(cur.atr), metrics)


def recent_candles_table(df: pd.DataFrame, n: int = 30) -> str:
    """Compact CSV of recent candles for Claude to read."""
    tail = df.tail(n)
    lines = ["time,open,high,low,close,volume"]
    for ts, r in tail.iterrows():
        lines.append(f"{ts:%Y-%m-%d %H:%M},{r.open:.6g},{r.high:.6g},{r.low:.6g},{r.close:.6g},{r.volume:.4g}")
    return "\n".join(lines)
