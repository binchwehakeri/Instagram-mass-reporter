import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from agent.broker import Broker, Fill
from agent.config import Settings
from agent.telegram import Telegram
from agent.worker import Worker


class FakeBroker(Broker):
    def __init__(self, s, price=100.0):
        self.s, self.px, self.cash, self.held = s, price, 10_000.0, {}

    def ohlcv(self, symbol, limit=300, timeframe=None):
        rng = np.random.default_rng(0)
        c = self.px * np.exp(np.cumsum(rng.normal(0, 0.003, 300)))
        c = c / c[-1] * self.px
        idx = pd.date_range("2026-01-01", periods=300, freq="h", tz="UTC")
        return [[int(t.timestamp() * 1000), p, p * 1.004, p * 0.996, p, 100.0] for t, p in zip(idx, c)]

    def price(self, symbol):
        return self.px

    def ticker(self, symbol):
        return {"last": self.px, "bid": self.px * 0.9995, "ask": self.px * 1.0005}

    def balances(self):
        return self.cash, dict(self.held)

    def buy(self, symbol, qty):
        self.cash -= qty * self.px
        self.held["BTC"] = self.held.get("BTC", 0) + qty
        return Fill(symbol, "buy", qty, self.px, 0.0)

    def sell(self, symbol, qty):
        self.cash += qty * self.px
        self.held["BTC"] -= qty
        return Fill(symbol, "sell", qty, self.px, 0.0)


class FakeTelegram(Telegram):
    def __init__(self):
        super().__init__("t", "42")
        self.sent, self.queue = [], []

    def send(self, text):
        self.sent.append(text)

    def commands(self, offset):
        q, self.queue = self.queue, []
        return q, offset + len(q)


def tool_use(name, args, id_="tu1"):
    return NS(type="tool_use", name=name, input=args, id=id_)


def text(t):
    return NS(type="text", text=t)


def response(blocks, stop):
    return NS(content=blocks, stop_reason=stop,
              usage=NS(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0,
                       cache_creation_input_tokens=0, server_tool_use=None))


class FakeClaude:
    """Returns scripted responses and records every request."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw, default=str)))
        return self.script.pop(0)


@pytest.fixture
def s(tmp_path, monkeypatch):
    monkeypatch.setenv("MODE", "paper")
    st = Settings()
    st.data_dir = tmp_path
    st.symbols = ["BTC/USDT"]
    st.web_search = False
    return st


def make(s, script):
    claude, tg, broker = FakeClaude(script), FakeTelegram(), FakeBroker(s)
    w = Worker(s, broker=broker, client=claude, telegram=tg)
    w.guard()
    return w, claude, tg, broker


BUY = {"symbol": "BTC/USDT", "stop_price": 96.0, "take_profit_price": 110.0, "size_fraction": 1.0,
       "reason": "uptrend pullback"}


def test_session_buys_within_limits_and_notifies(s):
    w, claude, tg, broker = make(s, [
        response([tool_use("get_market", {"symbol": "BTC/USDT", "timeframe": "4h"})], "tool_use"),
        response([tool_use("buy", BUY)], "tool_use"),
        response([text("Bought a small BTC position on the pullback.")], "end_turn"),
    ])
    final = w.think()
    assert "Bought" in final
    pos = w.risk.state.positions["BTC/USDT"]
    assert pos.stop == pytest.approx(96.0) and pos.take_profit == pytest.approx(110.0)
    # 1% risk / 4% stop = 25% of equity wanted, capped by the 10% position limit
    assert broker.held["BTC"] * 100 == pytest.approx(1000)
    assert any(m.startswith("BUY BTC/USDT") and "uptrend pullback" in m for m in tg.sent)
    # tool results went back to Claude in one user message
    last = claude.requests[-1]["messages"]
    assert last[-1]["role"] == "user" and last[-1]["content"][0]["type"] == "tool_result"
    assert claude.requests[0]["fallbacks"] == "default"
    assert w.state["usage"]["calls"] == 3


@pytest.mark.parametrize("change,expected", [
    ({"stop_price": 99.9}, "stop must be"),            # too tight
    ({"stop_price": 70.0}, "stop must be"),            # too wide
    ({"stop_price": 101.0}, "stop must be"),           # above price
    ({"take_profit_price": 104.0}, "take-profit must be"),  # reward < 1.5x risk
    ({"symbol": "DOGE/USDT"}, "not allowed"),
])
def test_buy_refusals(s, change, expected):
    w, *_ = make(s, [])
    out, is_error = w.tools.run("buy", BUY | change)
    assert is_error and expected in out
    assert not w.risk.state.positions


def test_buy_blocked_by_kill_switch_and_daily_loss(s):
    w, _, tg, broker = make(s, [])
    s.kill_switch.touch()
    out, is_error = w.tools.run("buy", BUY)
    assert is_error and "kill switch" in out
    s.kill_switch.unlink()

    broker.cash = 9_600.0  # -4% on the day
    w.guard()
    out, is_error = w.tools.run("buy", BUY)
    assert is_error and "daily loss" in out
    assert any("halted" in m for m in tg.sent)


def test_stop_can_only_be_raised(s):
    w, *_ = make(s, [])
    assert not w.tools.run("buy", BUY)[1]
    out, err = w.tools.run("set_stop", {"symbol": "BTC/USDT", "stop_price": 90.0, "reason": "x"})
    assert err and "only be raised" in out
    out, err = w.tools.run("set_stop", {"symbol": "BTC/USDT", "stop_price": 98.0, "reason": "lock in"})
    assert not err and w.risk.state.positions["BTC/USDT"].stop == 98.0
    out, err = w.tools.run("buy", BUY)
    assert err and "already holding" in out


def test_guard_closes_at_stop_without_claude(s):
    w, claude, tg, broker = make(s, [])
    w.tools.run("buy", BUY)
    broker.px = 95.0
    w.guard()
    assert not w.risk.state.positions
    assert claude.requests == []
    assert any(m.startswith("SELL BTC/USDT") and "stop-loss" in m for m in tg.sent)
    closed = w.journal.recent_events("closed", 5)
    assert closed[0]["pnl"] < 0 and closed[0]["action"] == "guard"


def test_partial_sell_and_history(s):
    w, *_ = make(s, [])
    w.tools.run("buy", BUY)
    out, err = w.tools.run("sell", {"symbol": "BTC/USDT", "fraction": 0.5, "reason": "take half"})
    assert not err and json.loads(out)["remaining_qty"] == pytest.approx(5.0)
    out, _ = w.tools.run("get_trade_history", {})
    assert json.loads(out)["count"] == 1


def test_reported_pnl_is_net_of_both_fees(s):
    class FeeBroker(FakeBroker):
        def buy(self, symbol, qty):
            f = super().buy(symbol, qty)
            f.fee = qty * self.px * 0.004
            self.cash -= f.fee
            return f

        def sell(self, symbol, qty):
            f = super().sell(symbol, qty)
            f.fee = qty * self.px * 0.004
            self.cash -= f.fee
            return f

    tg, broker = FakeTelegram(), FeeBroker(s)
    w = Worker(s, broker=broker, client=FakeClaude([]), telegram=tg)
    w.guard()
    w.tools.run("buy", BUY)                      # 10 BTC at 100 = 1000, buy fee 4
    assert w.risk.state.positions["BTC/USDT"].entry_fee == pytest.approx(4.0)
    broker.px = 106.0
    out, _ = w.tools.run("sell", {"symbol": "BTC/USDT", "fraction": 0.5, "reason": "half"})
    half = json.loads(out)                       # 5 * 6 = 30 gross, sell fee 2.12, half the buy fee 2
    assert half["pnl"] == pytest.approx(25.88) and half["pnl_pct"] == pytest.approx(25.88 / 502 * 100, abs=0.01)
    out, _ = w.tools.run("sell", {"symbol": "BTC/USDT", "reason": "rest"})
    assert json.loads(out)["pnl"] == pytest.approx(25.88)
    # the reported P&L of all sales equals the real change in the account
    assert broker.cash - 10_000 == pytest.approx(2 * 25.88)
    assert "P&L after fees +25.88" in tg.sent[-1]


def test_position_saved_before_entry_fee_existed_still_loads(s):
    from agent.risk import RiskState

    path = s.data_dir / "old_state.json"
    path.write_text(json.dumps({"positions": {"BTC/USDT": {
        "qty": 1.0, "entry": 100.0, "stop": 96.0, "take_profit": 110.0, "opened_at": "2026-12-01T00:00:00+00:00"}}}))
    assert RiskState.load(path).positions["BTC/USDT"].entry_fee == 0.0


def test_notes_persist_into_next_briefing(s):
    w, *_ = make(s, [])
    w.tools.run("save_note", {"text": "Breakouts on low volume failed twice."})
    w.save()
    w2 = Worker(s, broker=FakeBroker(s), client=FakeClaude([]), telegram=FakeTelegram())
    w2.guard()
    assert "Breakouts on low volume failed twice." in w2.briefing()


def test_turn_limit_stops_a_looping_session(s):
    s.max_turns = 3
    loop = [response([tool_use("get_portfolio", {})], "tool_use") for _ in range(10)]
    w, claude, *_ = make(s, loop)
    final = w.think()
    assert len(claude.requests) == 4 and "turn_limit" in final


def test_telegram_commands(s):
    w, claude, tg, broker = make(s, [response([text("Nothing to do.")], "end_turn")])
    w.tools.run("buy", BUY)
    tg.queue = ["/status"]
    w.state["last_think"] = 9e12  # not due
    w.tick()
    assert "Equity" in tg.sent[-1] and "BTC/USDT" in tg.sent[-1]

    tg.queue = ["/sell_all"]
    w.tick()
    assert not w.risk.state.positions and s.kill_switch.exists()
    tg.queue = ["/resume"]
    w.tick()
    assert not s.kill_switch.exists()

    tg.queue = ["/think"]
    w.tick()
    assert any("Nothing to do." in m for m in tg.sent)
    tg.queue = ["/summary"]
    w.tick()
    assert "Daily summary" in tg.sent[-1] and "vs just holding" in tg.sent[-1]


def test_telegram_ignores_other_chats():
    class Http:
        def post(self, url, json=None, timeout=None):
            return NS(json=lambda: {"ok": True, "result": [
                {"update_id": 5, "message": {"chat": {"id": 999}, "text": "/sell_all"}},
                {"update_id": 6, "message": {"chat": {"id": 42}, "text": "/status@mybot now"}},
            ]})

    cmds, offset = Telegram("t", "42", http=Http()).commands(0)
    assert cmds == ["/status"] and offset == 7


def test_idle_and_stopped_skips_claude(s):
    w, claude, *_ = make(s, [])
    s.kill_switch.touch()
    w.tick()
    assert claude.requests == []


def test_telegram_errors_never_contain_the_token(caplog):
    secret = "123456:SECRET-TOKEN"

    class Http:
        def post(self, url, json=None, timeout=None):
            raise ConnectionError(f"Max retries exceeded with url: {url}")

    tg = Telegram(secret, "42", http=Http())
    with caplog.at_level("WARNING"):
        tg.send("hello")
        assert tg.commands(0) == ([], 0)
    assert caplog.text and secret not in caplog.text and "<token>" in caplog.text


def test_only_one_worker_per_mode():
    from agent.worker import single_instance

    first = single_instance("paper")
    assert first is not None
    try:
        assert single_instance("paper") is None      # second paper worker refused
        other = single_instance("live")               # a different mode is independent
        assert other is not None
        other.close()
    finally:
        first.close()
    again = single_instance("paper")                  # released when the first one exits
    assert again is not None
    again.close()


# ---------------------------------------------------------------- problems and recovery
class FailingClaude:
    """Raises the given errors in turn, then answers normally."""

    def __init__(self, errors):
        self.errors, self.calls = list(errors), 0
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return response([text("All quiet.")], "end_turn")


def api_error(cls, status, message):
    return cls(message, response=NS(status_code=status, request=None, headers={}), body=None)


def test_a_short_outage_is_retried_quietly_and_a_long_one_is_reported_once(s, monkeypatch):
    import anthropic

    import agent.worker as worker_mod

    down = anthropic.APIConnectionError(request=None)
    tg, claude = FakeTelegram(), FailingClaude([down, down, down])
    w = Worker(s, broker=FakeBroker(s), client=claude, telegram=tg)
    clock = [1_000_000.0]
    monkeypatch.setattr(worker_mod.time, "time", lambda: clock[0])

    w.tick()                                   # first failure: nothing sent, retry booked for 10 minutes later
    assert not any("Problem" in m for m in tg.sent)
    assert w.state["last_think"] == pytest.approx(clock[0] - s.think_minutes * 60 + 600)

    clock[0] += 30 * 60                        # still down half an hour later: now the owner is told, in plain words
    w.tick()
    problems = [m for m in tg.sent if "Problem" in m]
    assert len(problems) == 1 and "cannot reach Claude" in problems[0] and "30 minutes" in problems[0]

    clock[0] += 10 * 60                        # and not told again every retry
    w.tick()
    assert len([m for m in tg.sent if "Problem" in m]) == 1

    clock[0] += 10 * 60                        # back up
    w.tick()
    assert any("working again" in m for m in tg.sent) and claude.calls == 4


def test_out_of_credit_is_reported_at_once_in_plain_words(s):
    import anthropic

    broke = api_error(anthropic.BadRequestError, 400, "Your credit balance is too low to access the Anthropic API.")
    tg = FakeTelegram()
    w = Worker(s, broker=FakeBroker(s), client=FailingClaude([broke]), telegram=tg)
    w.tick()
    assert any("credit has run out" in m and "console.anthropic.com" in m for m in tg.sent)


def test_guard_price_outage_is_quiet_then_reported(s, monkeypatch):
    import ccxt

    import agent.worker as worker_mod

    class FlakyBroker(FakeBroker):
        down = False

        def price(self, symbol):
            if self.down:
                raise ccxt.RequestTimeout("kraken GET https://api.kraken.com/0/public/Ticker")
            return self.px

    tg, broker = FakeTelegram(), FlakyBroker(s)
    w = Worker(s, broker=broker, client=FakeClaude([]), telegram=tg)
    clock = [1_000_000.0]
    monkeypatch.setattr(worker_mod.time, "time", lambda: clock[0])
    w.state["last_think"] = 9e12               # no Claude session in this test
    w.tick()
    broker.down = True
    clock[0] += s.guard_seconds
    w.tick()
    assert not any("Problem" in m for m in tg.sent)
    assert w.state["last_guard"] == pytest.approx(clock[0] - s.guard_seconds + 60)   # tries again in a minute
    clock[0] += 11 * 60
    w.tick()
    told = [m for m in tg.sent if "Problem" in m]
    assert len(told) == 1 and "cannot get prices" in told[0] and "not being checked" in told[0]
    broker.down = False
    clock[0] += 60
    w.tick()
    assert any("working again" in m for m in tg.sent)


def test_price_requests_retry_network_hiccups_but_orders_do_not(monkeypatch):
    import ccxt

    import agent.broker as broker_mod

    monkeypatch.setattr(broker_mod.time, "sleep", lambda _s: None)

    class Ex:
        def __init__(self):
            self.calls = 0

        def fetch_ticker(self, symbol):
            self.calls += 1
            if self.calls < 3:
                raise ccxt.RequestTimeout("timeout")
            return {"last": 123.0}

    b = object.__new__(Broker)
    b.s, b.ex = NS(exchange="kraken"), Ex()
    assert b.price("BTC/USD") == 123.0 and b.ex.calls == 3

    class Dead:
        calls = 0

        def fetch_ticker(self, symbol):
            Dead.calls += 1
            raise ccxt.RequestTimeout("timeout")

    b.ex = Dead()
    with pytest.raises(ccxt.NetworkError):
        b.price("BTC/USD")
    assert Dead.calls == 3                      # gives up after the retries
    import inspect

    assert "_read" not in inspect.getsource(broker_mod.LiveBroker._order)   # an order is never sent twice


def test_telegram_poll_backs_off_when_unreachable(monkeypatch):
    import agent.telegram as tg_mod

    class Http:
        calls, down = 0, True

        def post(self, url, json=None, timeout=None):
            Http.calls += 1
            if Http.down:
                raise ConnectionError("no route")
            return NS(json=lambda: {"ok": True, "result": []})

    clock = [1000.0]
    monkeypatch.setattr(tg_mod.time, "time", lambda: clock[0])
    tg = Telegram("t", "42", http=Http())
    for _ in range(5):                          # five worker ticks, one real attempt
        assert tg.commands(7) == ([], 7)
    assert Http.calls == 1
    clock[0] += 60
    Http.down = False
    assert tg.commands(7) == ([], 7) and Http.calls == 2
    assert tg.commands(7) == ([], 7) and Http.calls == 3   # back to polling every tick


def test_worker_waits_for_the_internet_at_startup(s, monkeypatch):
    import ccxt

    import agent.worker as worker_mod

    attempts = []

    class FakeWorker:
        def __init__(self, settings):
            attempts.append(1)
            if len(attempts) < 3:
                raise ccxt.NetworkError("kraken GET https://api.kraken.com/0/public/Assets")

    monkeypatch.setattr(worker_mod, "Worker", FakeWorker)
    monkeypatch.setattr(worker_mod.time, "sleep", lambda _s: None)
    assert isinstance(worker_mod.start_worker(s), FakeWorker) and len(attempts) == 3
    attempts.clear()
    with pytest.raises(SystemExit, match="cannot get prices"):
        worker_mod.start_worker(s, wait=False)


def test_log_file_is_written(s):
    import logging

    import agent.worker as worker_mod

    root = logging.getLogger()
    before = list(root.handlers)
    try:
        worker_mod.setup_logging(s)
        logging.getLogger("worker").warning("hello \u2192 log")
        for h in root.handlers:
            h.flush()
        assert "hello \u2192 log" in (s.data_dir / "worker.log").read_text(encoding="utf-8")
    finally:
        for h in root.handlers[:]:
            if h not in before:
                root.removeHandler(h)
                h.close()
