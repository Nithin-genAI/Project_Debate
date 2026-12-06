from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware
from aiogram.types import Message

RATE_LIMIT_REPLY = "You have reached the limit of 2 requests for this bot process."


class InMemoryRateLimitMiddleware(BaseMiddleware):
    def __init__(self, admin_user_id: int, limit: int = 2) -> None:
        if limit < 1:
            raise ValueError("Rate limit must be at least one request.")
        self.admin_user_id = admin_user_id
        self.limit = limit
        self._usage: dict[int, int] = {}

    async def __call__(
        self,
        handler: Callable[[Message, dict[str, Any]], Awaitable[Any]],
        event: Message,
        data: dict[str, Any],
    ) -> Any:
        user = event.from_user
        if user is None:
            return await handler(event, data)
        if user.id == self.admin_user_id:
            return await handler(event, data)

        text = getattr(event, "text", None) or ""
        command = text.split(maxsplit=1)[0].split("@", maxsplit=1)[0].lower() if text else ""
        if command == "/start":
            return await handler(event, data)

        used = self._usage.get(user.id, 0)
        if used >= self.limit:
            return await event.reply(RATE_LIMIT_REPLY)

        self._usage[user.id] = used + 1
        return await handler(event, data)
