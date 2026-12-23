"""Minimal Telegram bot client: send messages, read commands from the owner's chat only.

Setup helper (prints your chat id after you message the bot):

    python -m agent.telegram
"""

from __future__ import annotations

import logging
import os
import time

import requests

log = logging.getLogger(__name__)
API = "https://api.telegram.org/bot{token}/{method}"


class Telegram:
    def __init__(self, token: str, chat_id: str, http=requests):
        self.token, self.chat_id, self.http = token, str(chat_id), http
        self.enabled = bool(token and chat_id)
        self._poll_failures, self._poll_after = 0, 0.0

    def _safe(self, text) -> str:
        """Error text with the bot token removed (network errors include the full URL)."""
        return str(text).replace(self.token, "<token>") if self.token else str(text)

    def _call(self, method: str, **params) -> dict:
        try:
            r = self.http.post(API.format(token=self.token, method=method), json=params, timeout=(6, 20))
            data = r.json()
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(self._safe(f"telegram {method} failed: {type(e).__name__}: {e}")) from None
        if not data.get("ok"):
            raise RuntimeError(f"telegram {method} failed: {data.get('description')}")
        return data

    def send(self, text: str) -> None:
        """Never raises: a Telegram outage must not stop trading logic."""
        if not self.enabled:
            return
        try:
            self._call("sendMessage", chat_id=self.chat_id, text=text[:4000], disable_web_page_preview=True)
        except Exception as e:  # noqa: BLE001
            log.warning("telegram send failed: %s", e)

    def commands(self, offset: int) -> tuple[list[str], int]:
        """Return (commands from the owner's chat, next offset). Other chats are ignored."""
        if not self.enabled:
            return [], offset
        if time.time() < self._poll_after:  # Telegram was unreachable a moment ago: don't hammer it
            return [], offset
        try:
            updates = self._call("getUpdates", offset=offset, timeout=0, allowed_updates=["message"])["result"]
        except Exception as e:  # noqa: BLE001
            self._poll_failures += 1
            wait = min(300, 15 * 2 ** min(self._poll_failures, 5))
            self._poll_after = time.time() + wait
            if self._poll_failures == 1 or self._poll_failures % 20 == 0:  # say it once, not every 10 seconds
                log.warning("telegram poll failed: %s (trading carries on; trying again every %ss or so)", e, wait)
            return [], offset
        if self._poll_failures:
            log.info("telegram is reachable again")
            self._poll_failures, self._poll_after = 0, 0.0
        cmds = []
        for u in updates:
            offset = max(offset, u["update_id"] + 1)
            msg = u.get("message") or {}
            if str((msg.get("chat") or {}).get("id")) != self.chat_id:
                log.warning("ignored telegram message from another chat")
                continue
            text = (msg.get("text") or "").strip()
            if text.startswith("/"):
                cmds.append(text.split()[0].split("@")[0].lower())
        return cmds, offset


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    if not token:
        raise SystemExit("Put TELEGRAM_BOT_TOKEN=... in .env first (get it from @BotFather in Telegram).")
    print("Open Telegram, find your bot, and send it any message (for example: hi). Waiting...")
    offset = 0
    while True:
        try:
            r = requests.post(API.format(token=token, method="getUpdates"), json={"offset": offset, "timeout": 20},
                              timeout=(6, 30)).json()
        except Exception as e:  # noqa: BLE001
            raise SystemExit("Could not reach api.telegram.org: "
                             + f"{type(e).__name__}: {e}".replace(token, "<token>")
                             + "\nYour network may be blocking Telegram. See the README (Telegram setup).") from None
        if not r.get("ok"):
            raise SystemExit(f"Telegram error: {r.get('description')} (is the token correct?)")
        for u in r["result"]:
            offset = u["update_id"] + 1
            chat = (u.get("message") or {}).get("chat") or {}
            if chat.get("id"):
                print(f"\nYour chat id is: {chat['id']}\nAdd this line to .env:\n  TELEGRAM_CHAT_ID={chat['id']}")
                requests.post(API.format(token=token, method="sendMessage"),
                              json={"chat_id": chat["id"], "text": "Connected. I'll report trades here."}, timeout=20)
                return
        time.sleep(1)


if __name__ == "__main__":
    main()
