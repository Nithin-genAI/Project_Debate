from __future__ import annotations

from contextvars import ContextVar
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from typing import Any, Callable

from aiogram import BaseMiddleware, Bot
from aiogram.methods import TelegramMethod
from aiogram.types import TelegramObject


@dataclass
class AuditRecord:
    user_id: int | None
    input_text: str | None
    outputs: list[str] = field(default_factory=list)


_current_audit: ContextVar[AuditRecord | None] = ContextVar("telegram_audit", default=None)


def _message_text(value: Any) -> str | None:
    text = getattr(value, "text", None) or getattr(value, "caption", None)
    return text if isinstance(text, str) else None


class AuditedBot(Bot):
    async def __call__(self, method: TelegramMethod[Any], request_timeout: int | None = None) -> Any:
        result = await super().__call__(method, request_timeout=request_timeout)
        record = _current_audit.get()
        text = _message_text(method)
        if record is not None and text:
            record.outputs.append(text)
        return result


class AuditMiddleware(BaseMiddleware):
    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        user = getattr(event, "from_user", None)
        user_id = getattr(user, "id", None)
        record = AuditRecord(
            user_id=user_id if isinstance(user_id, int) else None,
            input_text=_message_text(event),
        )
        token = _current_audit.set(record)
        error: str | None = None
        try:
            result = await handler(event, data)
            if not record.outputs:
                output = _message_text(result)
                if output:
                    record.outputs.append(output)
            return result
        except Exception as exc:
            error = type(exc).__name__
            raise
        finally:
            _current_audit.reset(token)
            entry: dict[str, Any] = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "user_id": record.user_id,
                "input_text": record.input_text,
                "output": record.outputs,
            }
            if error is not None:
                entry["error"] = error
            print(json.dumps(entry, ensure_ascii=False, separators=(",", ":")), flush=True)
