# Claude Crypto Trading Agent

An automated, long-only crypto spot trading agent. A rules-based strategy finds setups, Claude reviews each one, and hard-coded risk limits decide whether to trade and how much.

```
every LOOP_SECONDS, for each symbol:
  1. stop-loss / take-profit hit?  -> sell immediately (no AI, never blocked)
  2. rules strategy                -> BUY / SELL / HOLD
  3. Claude reviews the signal     -> approve or veto, size 0-100%, confidence
  4. risk manager                  -> caps the size, or blocks the trade
  5. broker                        -> paper fill or real market order
  6. journal                       -> every decision and fill logged to SQLite
```

> **Warning:** This is software, not financial advice. Most automated strategies lose money, and crypto is very volatile. Run it in paper mode for weeks first, and only trade live with money you can afford to lose.

## Setup

```bash
cd trading-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then fill in ANTHROPIC_API_KEY
```

## 1. Backtest the rules (free, no keys)

```bash
python -m agent.backtest --symbol BTC/USDT --timeframe 1h --bars 3000
```

Claude can only *filter* signals. If the rules lose badly here, change the strategy before doing anything else. Kraken only serves about 720 candles; for a longer history use another public price source, e.g. `--exchange bitstamp --bars 20000`.

## 1b. Tune the strategy settings (free, no keys)

```bash
python -m agent.tune --symbols BTC/USD,ETH/USD --exchange bitstamp
```

This tries 1,296 combinations of candle size, EMA lengths, RSI limits, stop and take-profit distances (about a minute). To avoid settings that only fit the past:

1. History is split by time: the first 70% is **TRAIN**, the last 30% is **TEST**.
2. Every combination is scored on TRAIN only, across all symbols together.
3. The top 10 are run once on TEST, which the search never saw. **Believe the TEST columns**; TRAIN numbers are always too optimistic.

It ends with a verdict: **PROMISING**, **WEAK**, or **NOT READY**. For PROMISING or WEAK, it prints the `.env` lines for the best setting, so you can paper trade it. Everything is saved to `data/tune_results.csv`.

Options: `--timeframes 1h,4h` (default), `--days 900` (default), `--min-trades 30`, `--refresh` (re-download).

Don't rerun the tuner over and over until TEST looks good. Each extra look at TEST makes it less trustworthy. Use the verdict once, then judge with paper trading.

## 2. Paper trade (default)

```bash
python -m agent.main --once   # one cycle
python -m agent.main          # run continuously
```

Paper mode uses real exchange prices but simulated money (`PAPER_STARTING_CASH`, 0.1% fees and slippage). You only need `ANTHROPIC_API_KEY` for this.

## 2b. Worker mode: Claude decides the trades itself

`agent.main` (above) only lets Claude approve or veto what the rules propose. **Worker mode** makes Claude the trader:

```bash
python -m agent.worker --once   # one session, prints Claude's summary
python -m agent.worker          # run forever (Windows: double-click run_worker.bat)
```

| Loop | How often | What it does |
|---|---|---|
| Think | `THINK_MINUTES` (60) | One Claude session: reads charts on several timeframes, its own notes and trade history, optionally searches the news, then buys, sells, moves stops or waits |
| Guard | `GUARD_SECONDS` (300) | No Claude: closes positions at their stop-loss or take-profit, applies the daily loss halt |
| Telegram | every 10 s | Trade alerts, a daily summary, and commands from your phone |

What Claude can and cannot do:

- It trades only `SYMBOLS`, spot, no leverage.
- Every buy needs a stop-loss 0.5%–15% below the price and a take-profit at least 1.5x as far above it, or the order is refused.
- The code sizes each buy from the stop distance (about `RISK_PER_TRADE_PCT` of equity at risk) and caps it with `MAX_POSITION_PCT` and `MAX_TOTAL_EXPOSURE_PCT`. Claude can only make it smaller.
- A stop can be raised but never lowered. Sells are never blocked.
- `MAX_DAILY_LOSS_PCT`, `MAX_TRADES_PER_DAY` and the kill switch block new buys.
- It has no memory except its saved notes (the last 30) and its trade history, which are given to it at the start of each session.

**Telegram setup**

1. In Telegram, message **@BotFather**, send `/newbot`, and follow the prompts. Copy the token into `.env` as `TELEGRAM_BOT_TOKEN=...`.
2. Run `python -m agent.telegram`, then send your new bot any message. It prints your chat id; put it in `.env` as `TELEGRAM_CHAT_ID=...`.
3. Commands: `/status`, `/summary`, `/think`, `/stop`, `/resume`, `/sell_all`, `/help`. Only messages from your chat id are obeyed.

If the log says `telegram ... failed: ConnectTimeout`, your network can't reach `api.telegram.org` (some internet providers, routers, firewalls and antivirus tools block it). Trading carries on without Telegram. To fix it, try another network or a VPN, or set a proxy in `.env` with `HTTPS_PROXY=http://host:port`. The bot token is never written to the log; if it ever leaks, send `/revoke` to @BotFather to get a new one.

**Start with Windows.** In PowerShell, inside `trading-agent`, run `.\install_autostart.ps1`. It puts a shortcut to `run_worker.bat` in your Startup folder, so the worker starts minimized each time you sign in. Turn it off with `.\install_autostart.ps1 -Remove`. Only one worker per mode can run at a time; a second one exits by itself.

**How much it invests.** Three settings in `.env` decide the size of every buy; the smallest one wins:

| Setting | Default | A bit more | Meaning |
|---|---|---|---|
| `MAX_POSITION_PCT` | `0.10` | `0.20` | Most of the account in one coin |
| `MAX_TOTAL_EXPOSURE_PCT` | `0.30` | `0.50` | Most of the account in crypto at once |
| `RISK_PER_TRADE_PCT` | `0.01` | `0.01` | Most of the account lost if a stop-loss is hit |

In practice `MAX_POSITION_PCT` is the one that limits a trade. Raising it makes wins and losses bigger by the same factor; it does not make the agent trade more often. Restart the worker after changing `.env`.

**When something goes wrong.** Short internet or exchange outages are retried quietly. You get a Telegram message only when a problem lasts (about 10 minutes for the stop-loss check, 25 for Claude sessions) or needs you, such as Claude API credit running out, and another message when it works again. Everything is also written to `data/worker.log`; the last 30 lines of that file are the thing to look at, or to show someone, when you need help.

**Cost.** Each session is several Claude calls. Expect very roughly $2–6 a day at one session an hour with `claude-opus-5-5`, and about a quarter of that with `THINK_MINUTES=240`. The daily summary reports the actual figure. `CLAUDE_MODEL=claude-sonnet-5-5` is about half the price.

**Does it make money?** Unknown. There is no way to backtest Claude's judgment fairly, so paper trade it for several weeks and compare the "agent vs just holding" line in the daily summary. Set `PAPER_FEE_PCT` to your exchange's real fee (about `0.004` on Kraken Pro) so the paper results are honest.

## 3. Live trading

1. Create an exchange API key with **trading enabled and withdrawals disabled**. If the exchange supports it, restrict the key to your IP address.
2. Optional: try it with `EXCHANGE_SANDBOX=true` first (Binance and Bybit have testnets).
3. In `.env` set:
   ```
   MODE=live
   EXCHANGE_API_KEY=...
   EXCHANGE_API_SECRET=...
   LIVE_TRADING_CONFIRM=I_ACCEPT_THE_RISK
   ```
4. Start with small limits, for example `MAX_POSITION_PCT=0.02`.

The agent refuses to start in live mode without that exact confirmation value.

## Safety controls

| Control | Default | Effect |
|---|---|---|
| `MAX_POSITION_PCT` | 10% | Most equity in any one coin |
| `MAX_TOTAL_EXPOSURE_PCT` | 30% | Most equity in crypto overall |
| `RISK_PER_TRADE_PCT` | 1% | Size so that a stop-out loses about 1% |
| `MAX_DAILY_LOSS_PCT` | 3% | Blocks new buys for the rest of the UTC day |
| `MAX_TRADES_PER_DAY` | 6 | Blocks new buys after this many trades |
| `STOP_ATR_MULT` / `TAKE_PROFIT_ATR_MULT` | 2 / 4 | Stop and target distance, as multiples of ATR |
| `MIN_CLAUDE_CONFIDENCE` | 0.6 | Skips trades Claude isn't confident about |
| **Kill switch** | — | `touch data/STOP` blocks all new buys; exits still run |

Design rules:
- Claude can only shrink or veto a trade, never make it bigger than the limits allow.
- If the Claude call fails, buys are skipped, but exits still go through.
- Spot only: no leverage, no shorting, no withdrawals.
- Stops are checked once per loop (`LOOP_SECONDS`), not placed on the exchange. A fast crash can fill below the stop price. Lower `LOOP_SECONDS` if that matters to you.

## Reviewing what it did

```bash
sqlite3 data/journal.sqlite "select ts,symbol,side,qty,price,reason from fills order by ts desc limit 20"
sqlite3 data/journal.sqlite "select ts,symbol,action,detail,data from events where kind='review' order by ts desc limit 10"
```

## Tests

```bash
python -m pytest -q
```

The tests use a fake broker and a fake reviewer, so they need no network and no API key.

## Files

| File | Role |
|---|---|
| `agent/strategy.py` | Rules: EMA crossover, trend-EMA filter, RSI filter (default 12/26/200; settable in `.env`) |
| `agent/reviewer.py` | Claude review (structured output, with a fallback model if Claude declines) |
| `agent/risk.py` | Hard limits, position sizing, stops, daily state |
| `agent/broker.py` | ccxt paper broker and live broker |
| `agent/main.py` | The rules + Claude-review trading loop |
| `agent/worker.py` | Worker mode: Claude sessions, guard loop, Telegram commands, daily summary |
| `agent/tools.py` | The tools Claude can call in worker mode, with the limits enforced |
| `agent/telegram.py` | Telegram alerts and commands; `python -m agent.telegram` finds your chat id |
| `run_worker.bat` | Windows launcher that restarts the worker if it stops |
| `install_autostart.ps1` | Turns starting the worker at Windows sign-in on or off |
| `agent/backtest.py` | Historical test of rules plus risk limits |
| `agent/tune.py` | Settings search with a train/test split |
| `agent/journal.py` | SQLite audit log |

## Cost

Claude is called only when the rules produce a BUY or SELL signal, not on every loop, which is typically a few times a day. The default model is `claude-opus-5-5` at `medium` effort. Set `CLAUDE_MODEL=claude-sonnet-5-5` in `.env` to make it cheaper.
