"""The tools Claude can call in worker mode.

Every tool that moves money checks the hard limits here, in code. Claude
proposes; these functions decide whether it is allowed.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Callable

from .broker import Broker
from .config import Settings
from .indicators import add_indicators, ohlcv_to_df
from .journal import Journal
from .risk import Position, RiskManager
from .strategy import recent_candles_table

log = logging.getLogger(__name__)

TIMEFRAMES = ["15m", "1h", "4h", "1d"]
MIN_STOP_PCT = 0.005   # a stop closer than 0.5% is just noise
MAX_STOP_PCT = 0.15    # a stop further than 15% is not a stop
MIN_REWARD_RISK = 1.5  # take-profit must be at least 1.5x as far as the stop
MAX_NOTES = 30
NOTE_CHARS = 500


def tool_definitions(s: Settings) -> list[dict]:
    sym = {"type": "string", "enum": s.symbols, "description": "Trading pair"}
    tools: list[dict] = [
        {
            "name": "get_market",
            "description": "Indicators and recent candles for one symbol on one timeframe. "
                           "Use several timeframes to see both the big trend and the recent move.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "symbol": sym,
                    "timeframe": {"type": "string", "enum": TIMEFRAMES},
                    "candles": {"type": "integer", "description": "How many recent candles to list (5-60, default 30)"},
                },
                "required": ["symbol", "timeframe"],
            },
        },
        {
            "name": "get_portfolio",
            "description": "Current equity, cash, open positions with entry/stop/target and unrealised P&L, "
                           "today's P&L, trades used today, and the hard limits.",
            "input_schema": {"type": "object", "properties": {}},
        },
        {
            "name": "get_trade_history",
            "description": "Your recent closed trades with realised P&L and the reasons you gave, newest first.",
            "input_schema": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "description": "1-50, default 15"}},
            },
        },
        {
            "name": "buy",
            "description": "Open a long spot position at market. The code sizes it from your stop distance "
                           f"(risking about {s.risk_per_trade_pct:.1%} of equity) and caps it by the position limits; "
                           "size_fraction can only shrink it. Refused if a limit is hit, if the stop is not "
                           f"{MIN_STOP_PCT:.1%}-{MAX_STOP_PCT:.0%} below the price, or if the take-profit is less than "
                           f"{MIN_REWARD_RISK}x the stop distance above it. One position per symbol.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "symbol": sym,
                    "stop_price": {"type": "number", "description": "Stop-loss price, below the current price"},
                    "take_profit_price": {"type": "number", "description": "Take-profit price, above the current price"},
                    "size_fraction": {"type": "number", "description": "0.1-1.0 of the maximum allowed size"},
                    "reason": {"type": "string", "description": "Why this trade, in 1-3 sentences. Shown to the owner."},
                },
                "required": ["symbol", "stop_price", "take_profit_price", "size_fraction", "reason"],
            },
        },
        {
            "name": "sell",
            "description": "Sell an open position at market, fully (fraction 1.0) or partly. Never blocked by limits.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "symbol": sym,
                    "fraction": {"type": "number", "description": "0.1-1.0 of the position, default 1.0"},
                    "reason": {"type": "string", "description": "Why, in 1-3 sentences. Shown to the owner."},
                },
                "required": ["symbol", "reason"],
            },
        },
        {
            "name": "set_stop",
            "description": "Move the stop-loss and/or take-profit of an open position. The stop can only be "
                           "raised (to lock in profit), never lowered.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "symbol": sym,
                    "stop_price": {"type": "number"},
                    "take_profit_price": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["symbol", "reason"],
            },
        },
        {
            "name": "save_note",
            "description": "Save a short lesson or observation for your future sessions (you have no other memory). "
                           "Use it for things you learned from results, not for routine status.",
            "input_schema": {
                "type": "object",
                "properties": {"text": {"type": "string", "description": f"Up to {NOTE_CHARS} characters"}},
                "required": ["text"],
            },
        },
    ]
    if s.web_search:
        tools.append({"type": "web_search_20260209", "name": "web_search", "max_uses": s.web_search_max})
    return tools


class Toolbox:
    """Executes tool calls. `state` is the worker's own persisted dict (notes etc.)."""

    def __init__(self, s: Settings, broker: Broker, risk: RiskManager, journal: Journal, state: dict,
                 notify: Callable[[str], None] = lambda _msg: None):
        self.s, self.broker, self.risk, self.journal, self.state, self.notify = s, broker, risk, journal, state, notify
        self.traded = False  # set when a session changes positions

    # ------------------------------------------------------------ dispatch
    def run(self, name: str, args: dict) -> tuple[str, bool]:
        """Return (result text, is_error)."""
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            return f"unknown tool {name}", True
        try:
            return json.dumps(fn(**(args or {})), default=str), False
        except ToolError as e:
            return str(e), True
        except TypeError as e:  # wrong/missing arguments
            return f"bad arguments for {name}: {e}", True
        except Exception as e:  # noqa: BLE001 - report to Claude instead of crashing the session
            log.exception("tool %s failed", name)
            return f"{name} failed: {e}", True

    def _symbol(self, symbol: str) -> str:
        if symbol not in self.s.symbols:
            raise ToolError(f"{symbol} is not allowed. Allowed: {', '.join(self.s.symbols)}")
        return symbol

    def _account(self) -> tuple[float, float, dict[str, float], dict[str, float]]:
        prices = {sym: self.broker.price(sym) for sym in self.s.symbols}
        equity, cash, exposure = self.broker.equity(prices)
        return equity, cash, exposure, prices

    # ------------------------------------------------------------ read tools
    def market_summary(self, symbol: str, timeframe: str) -> tuple[dict, "object"]:
        df = ohlcv_to_df(self.broker.ohlcv(symbol, limit=300, timeframe=timeframe))
        if len(df) < 30:
            raise ToolError(f"only {len(df)} candles available for {symbol} {timeframe}")
        d = add_indicators(df)
        cur = d.iloc[-2] if len(d) > 2 else d.iloc[-1]  # last closed candle
        price = float(d["close"].iloc[-1])

        def chg(n):
            return round((price / float(d["close"].iloc[-n - 1]) - 1) * 100, 2) if len(d) > n else None

        out = {
            "symbol": symbol, "timeframe": timeframe, "price": price,
            "ema12": round(float(cur.ema_fast), 6), "ema26": round(float(cur.ema_slow), 6),
            "ema200": round(float(cur.ema_trend), 6) if len(d) >= 200 else None,
            "price_vs_ema200_pct": round((price / float(cur.ema_trend) - 1) * 100, 2) if len(d) >= 200 else None,
            "rsi14": round(float(cur.rsi), 1),
            "atr14": round(float(cur.atr), 6), "atr_pct": round(float(cur.atr) / price * 100, 2),
            "change_pct": {"6_bars": chg(6), "24_bars": chg(24), "100_bars": chg(100)},
            "high_low": {"20_bars": [float(d["high"].tail(20).max()), float(d["low"].tail(20).min())],
                         "100_bars": [float(d["high"].tail(100).max()), float(d["low"].tail(100).min())]},
            "volume_vs_20bar_avg": round(float(cur.volume / cur.vol_avg), 2) if cur.vol_avg else None,
        }
        return out, df

    def _t_get_market(self, symbol: str, timeframe: str, candles: int = 30) -> dict:
        self._symbol(symbol)
        if timeframe not in TIMEFRAMES:
            raise ToolError(f"timeframe must be one of {TIMEFRAMES}")
        out, df = self.market_summary(symbol, timeframe)
        try:
            t = self.broker.ticker(symbol)
            if t.get("bid") and t.get("ask"):
                out["spread_pct"] = round((t["ask"] - t["bid"]) / t["ask"] * 100, 4)
        except Exception:  # noqa: BLE001 - spread is optional
            pass
        out["candles_csv"] = recent_candles_table(df, max(5, min(60, int(candles))))
        return out

    def portfolio(self) -> dict:
        equity, cash, exposure, prices = self._account()
        st = self.risk.state
        positions = {}
        for sym, pos in st.positions.items():
            px = prices.get(sym) or self.broker.price(sym)
            positions[sym] = {
                "qty": pos.qty, "entry": pos.entry, "price": px, "value": round(pos.qty * px, 2),
                "unrealised_pct": round((px / pos.entry - 1) * 100, 2),
                "stop": pos.stop, "take_profit": pos.take_profit, "opened_at": pos.opened_at,
            }
        ok, why = self.risk.can_open()
        return {
            "mode": self.s.mode, "quote_currency": self.s.quote_currency,
            "equity": round(equity, 2), "cash": round(cash, 2),
            "day_pnl_pct": round((equity / st.day_start_equity - 1) * 100, 2) if st.day_start_equity else 0.0,
            "positions": positions,
            "trades_today": st.trades_today, "can_open_new_positions": ok, "blocked_reason": "" if ok else why,
            "limits": {
                "max_position_pct": self.s.max_position_pct, "max_total_exposure_pct": self.s.max_total_exposure_pct,
                "risk_per_trade_pct": self.s.risk_per_trade_pct, "max_daily_loss_pct": self.s.max_daily_loss_pct,
                "max_trades_per_day": self.s.max_trades_per_day, "min_order": self.s.min_order_usd,
                "fee_per_side_pct": self.s.paper_fee_pct * 100,
            },
        }

    def _t_get_portfolio(self) -> dict:
        return self.portfolio()

    def _t_get_trade_history(self, limit: int = 15) -> dict:
        closed = self.journal.recent_events("closed", max(1, min(50, int(limit))))
        return {"closed_trades": closed, "count": len(closed)}

    # ------------------------------------------------------------ trading tools
    def _t_buy(self, symbol: str, stop_price: float, take_profit_price: float, size_fraction: float,
               reason: str) -> dict:
        self._symbol(symbol)
        if symbol in self.risk.state.positions:
            raise ToolError(f"already holding {symbol}; use set_stop or sell")
        ok, why = self.risk.can_open()
        if not ok:
            raise ToolError(f"buy refused: {why}")
        equity, cash, exposure, prices = self._account()
        price = prices[symbol]
        stop_price, take_profit_price = float(stop_price), float(take_profit_price)
        dist = price - stop_price
        if not MIN_STOP_PCT <= dist / price <= MAX_STOP_PCT:
            raise ToolError(f"buy refused: stop must be {MIN_STOP_PCT:.1%}-{MAX_STOP_PCT:.0%} below the price "
                            f"{price:.6g} (yours is {dist / price:.2%})")
        if take_profit_price - price < MIN_REWARD_RISK * dist:
            raise ToolError(f"buy refused: take-profit must be at least {MIN_REWARD_RISK}x the stop distance "
                            f"above the price, i.e. >= {price + MIN_REWARD_RISK * dist:.6g}")
        qty, sizing = self.risk.size_buy(symbol=symbol, price=price, atr=0.0, equity=equity, cash=cash,
                                         exposure=exposure, claude_fraction=float(size_fraction),
                                         stop_distance=dist)
        if qty <= 0:
            raise ToolError(f"buy refused: {sizing}")

        fill = self.broker.buy(symbol, qty)
        # keep the same stop/target distances from the actual fill price
        stop, tp = fill.price - dist, fill.price + (take_profit_price - price)
        self.risk.state.positions[symbol] = Position(fill.qty, fill.price, stop, tp,
                                                     datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                                     entry_fee=fill.fee)
        self.risk.record_trade()
        self.traded = True
        self.journal.fill(self.s.mode, fill, reason)
        self.journal.event(self.s.mode, symbol, "opened", "buy", reason,
                           {"qty": fill.qty, "entry": fill.price, "stop": stop, "take_profit": tp})
        cost = fill.qty * fill.price
        self.notify(f"BUY {symbol}\n{fill.qty:.6g} @ {fill.price:.6g} = {cost:.2f} {self.s.quote_currency}\n"
                    f"stop {stop:.6g} ({-dist / price:.1%}), target {tp:.6g}\nWhy: {reason}")
        return {"filled_qty": fill.qty, "price": fill.price, "cost": round(cost, 2), "fee": round(fill.fee, 4),
                "stop": stop, "take_profit": tp, "sizing": sizing}

    def close_position(self, symbol: str, fraction: float, reason: str, by: str = "claude") -> dict:
        pos = self.risk.state.positions.get(symbol)
        if pos is None:
            raise ToolError(f"no open position in {symbol}")
        fraction = max(0.0, min(1.0, float(fraction)))
        if fraction <= 0:
            raise ToolError("fraction must be between 0.1 and 1.0")
        qty = pos.qty * fraction
        price = self.broker.price(symbol)
        if (pos.qty - qty) * price < self.s.min_order_usd:  # don't leave dust behind
            qty = pos.qty
        fill = self.broker.sell(symbol, qty)
        # P&L is net of both fees: this sale's fee and the matching share of the buy fee
        buy_fee = pos.entry_fee * min(1.0, fill.qty / pos.qty) if pos.qty else 0.0
        pnl = (fill.price - pos.entry) * fill.qty - fill.fee - buy_fee
        pct = pnl / (pos.entry * fill.qty + buy_fee) * 100
        remaining = pos.qty - fill.qty
        if remaining * price < self.s.min_order_usd:
            del self.risk.state.positions[symbol]
            remaining = 0.0
        else:
            pos.qty, pos.entry_fee = remaining, pos.entry_fee - buy_fee
        self.risk.record_trade()
        self.traded = True
        self.journal.fill(self.s.mode, fill, reason)
        self.journal.event(self.s.mode, symbol, "closed", by, reason,
                           {"qty": fill.qty, "entry": pos.entry, "exit": fill.price, "pnl": round(pnl, 2),
                            "pnl_pct": round(pct, 2), "opened_at": pos.opened_at})
        self.notify(f"SELL {symbol}\n{fill.qty:.6g} @ {fill.price:.6g}\n"
                    f"P&L after fees {pnl:+.2f} {self.s.quote_currency} ({pct:+.2f}%)\nWhy: {reason}")
        return {"sold_qty": fill.qty, "price": fill.price, "pnl": round(pnl, 2), "pnl_pct": round(pct, 2),
                "remaining_qty": remaining}

    def _t_sell(self, symbol: str, reason: str, fraction: float = 1.0) -> dict:
        self._symbol(symbol)
        return self.close_position(symbol, fraction, reason)

    def _t_set_stop(self, symbol: str, reason: str, stop_price: float | None = None,
                    take_profit_price: float | None = None) -> dict:
        self._symbol(symbol)
        pos = self.risk.state.positions.get(symbol)
        if pos is None:
            raise ToolError(f"no open position in {symbol}")
        price = self.broker.price(symbol)
        if stop_price is not None:
            stop_price = float(stop_price)
            if stop_price < pos.stop:
                raise ToolError(f"refused: the stop can only be raised (current {pos.stop:.6g})")
            if stop_price >= price:
                raise ToolError(f"refused: stop must be below the current price {price:.6g}; use sell to exit now")
            pos.stop = stop_price
        if take_profit_price is not None:
            take_profit_price = float(take_profit_price)
            if take_profit_price <= price:
                raise ToolError(f"refused: take-profit must be above the current price {price:.6g}")
            pos.take_profit = take_profit_price
        self.journal.event(self.s.mode, symbol, "stop_moved", "set_stop", reason,
                           {"stop": pos.stop, "take_profit": pos.take_profit})
        return {"stop": pos.stop, "take_profit": pos.take_profit}

    def _t_save_note(self, text: str) -> dict:
        text = " ".join(str(text).split())[:NOTE_CHARS]
        if not text:
            raise ToolError("empty note")
        notes = self.state.setdefault("notes", [])
        notes.append({"ts": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "text": text})
        del notes[:-MAX_NOTES]
        return {"saved": True, "notes_kept": len(notes)}


class ToolError(Exception):
    """A refusal or bad input: sent back to Claude as an error result."""
