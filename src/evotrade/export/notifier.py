"""Non-blocking Webhook Alert Notifier supporting Discord, Telegram, Slack, and generic JSON."""

from __future__ import annotations

import os
import threading
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx


@dataclass(slots=True)
class AlertConfig:
    """Runtime alert webhook settings."""

    webhook_url: str = ""
    telegram_chat_id: str = ""
    enabled: bool = False
    notify_on_validation: bool = True
    notify_on_kill_switch: bool = True
    notify_on_crash_regime: bool = True


class WebhookNotifier:
    """Thread-safe fire-and-forget HTTP webhook dispatcher with delivery history."""

    def __init__(self, config: AlertConfig | None = None) -> None:
        self._lock = threading.RLock()
        if config is not None:
            self._config = config
        else:
            env_url = os.environ.get("EVOTRADE_WEBHOOK_URL", "").strip()
            env_chat = os.environ.get("EVOTRADE_TELEGRAM_CHAT_ID", "").strip()
            self._config = AlertConfig(
                webhook_url=env_url,
                telegram_chat_id=env_chat,
                enabled=bool(env_url),
            )
        self._history: deque[dict[str, Any]] = deque(maxlen=40)

    def get_config(self) -> dict[str, Any]:
        with self._lock:
            url = self._config.webhook_url
            masked = (
                f"{url[:28]}...{url[-8:]}" if len(url) > 40 else url
            )
            return {
                "enabled": self._config.enabled,
                "has_webhook_url": bool(url),
                "webhook_url_masked": masked,
                "telegram_chat_id": self._config.telegram_chat_id,
                "notify_on_validation": self._config.notify_on_validation,
                "notify_on_kill_switch": self._config.notify_on_kill_switch,
                "notify_on_crash_regime": self._config.notify_on_crash_regime,
            }

    def update_config(
        self,
        *,
        webhook_url: str | None = None,
        telegram_chat_id: str | None = None,
        enabled: bool | None = None,
        notify_on_validation: bool | None = None,
        notify_on_kill_switch: bool | None = None,
        notify_on_crash_regime: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if webhook_url is not None:
                clean = str(webhook_url).strip()
                if clean and not (clean.startswith("https://") or clean.startswith("http://")):
                    raise ValueError("webhook_url must start with http:// or https://")
                self._config.webhook_url = clean
            if telegram_chat_id is not None:
                self._config.telegram_chat_id = str(telegram_chat_id).strip()
            if enabled is not None:
                self._config.enabled = bool(enabled)
            elif webhook_url is not None:
                self._config.enabled = bool(self._config.webhook_url)
            if notify_on_validation is not None:
                self._config.notify_on_validation = bool(notify_on_validation)
            if notify_on_kill_switch is not None:
                self._config.notify_on_kill_switch = bool(notify_on_kill_switch)
            if notify_on_crash_regime is not None:
                self._config.notify_on_crash_regime = bool(notify_on_crash_regime)
            return self.get_config()

    def get_history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history)

    @staticmethod
    def _build_payload(
        url: str,
        chat_id: str,
        event: str,
        title: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        full_text = f"**[EvoTrade Arena · {event}]** {title}\n{message}"
        lower = url.lower()
        if "discord.com/api/webhooks" in lower or "discordapp.com/api/webhooks" in lower:
            return {"content": full_text[:1900]}
        if "api.telegram.org" in lower:
            plain = f"[EvoTrade Arena | {event}] {title}\n{message}"
            payload: dict[str, Any] = {"text": plain[:4000]}
            if chat_id:
                payload["chat_id"] = chat_id
            return payload
        return {
            "text": f"[EvoTrade Arena | {event}] {title} — {message}",
            "event": event,
            "title": title,
            "message": message,
            "details": details or {},
            "timestamp": datetime.now(UTC).isoformat(),
        }

    def send(
        self,
        event: str,
        title: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        blocking: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Dispatch an alert asynchronously (or synchronously when blocking=True)."""
        with self._lock:
            cfg = self._config
            url = cfg.webhook_url
            chat_id = cfg.telegram_chat_id
            enabled = cfg.enabled
            if not force:
                if event == "validation" and not cfg.notify_on_validation:
                    return {"status": "skipped", "reason": "disabled_by_filter"}
                if event == "kill_switch" and not cfg.notify_on_kill_switch:
                    return {"status": "skipped", "reason": "disabled_by_filter"}
                if event == "crash_regime" and not cfg.notify_on_crash_regime:
                    return {"status": "skipped", "reason": "disabled_by_filter"}

        entry: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "event": event,
            "title": title,
            "message": message,
            "status": "pending",
            "http_status": None,
            "error": None,
        }
        if (not enabled and not force) or not url:
            entry["status"] = "recorded_local"
            with self._lock:
                self._history.append(entry)
            return entry

        payload = self._build_payload(url, chat_id, event, title, message, details)

        def _deliver() -> None:
            try:
                resp = httpx.post(url, json=payload, timeout=5.0)
                entry["http_status"] = int(resp.status_code)
                entry["status"] = "delivered" if 200 <= resp.status_code < 300 else "http_error"
                if entry["status"] != "delivered":
                    entry["error"] = f"HTTP {resp.status_code}"
            except Exception as exc:
                entry["status"] = "failed"
                entry["error"] = str(exc)
            with self._lock:
                self._history.append(dict(entry))

        if blocking:
            _deliver()
            return entry

        t = threading.Thread(target=_deliver, name="evotrade-webhook", daemon=True)
        t.start()
        return entry


__all__ = ["AlertConfig", "WebhookNotifier"]
