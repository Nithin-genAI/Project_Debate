from contextlib import redirect_stdout
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from typing import cast
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from aiogram import Bot
from aiogram.methods import SendMessage
from aiogram.types import Message

from middleware.audit import AuditMiddleware, AuditedBot
from middleware.rate_limit import InMemoryRateLimitMiddleware, RATE_LIMIT_REPLY
from middleware.webhook_security import (
    SECRET_HEADER,
    TELEGRAM_WEBHOOK_PATH,
    telegram_webhook_security,
)
from ui.bot import create_app


class TelegramWebhookSecurityTests(unittest.IsolatedAsyncioTestCase):
    async def invoke(self, headers: dict[str, str], method: str = "POST", path: str = TELEGRAM_WEBHOOK_PATH):
        request = make_mocked_request(method, path, headers=headers)

        async def handler(request):
            self.assertEqual(request.path, path)
            return web.Response(status=204)

        return await telegram_webhook_security("valid_secret")(request, handler)

    async def test_accepts_telegram_ip_with_secret(self):
        response = await self.invoke({
            "X-Forwarded-For": "149.154.160.20",
            SECRET_HEADER: "valid_secret",
        })
        self.assertEqual(response.status, 204)

    async def test_uses_original_ip_before_render_proxy_ip(self):
        response = await self.invoke({
            "X-Forwarded-For": "149.154.160.20, 10.28.242.133",
            SECRET_HEADER: "valid_secret",
        })
        self.assertEqual(response.status, 204)

    async def test_does_not_treat_proxy_chain_suffix_as_client_ip(self):
        response = await self.invoke({
            "X-Forwarded-For": "203.0.113.5, 149.154.160.20",
            SECRET_HEADER: "valid_secret",
        })
        self.assertEqual(response.status, 403)

    async def test_rejects_non_telegram_ip(self):
        response = await self.invoke({
            "X-Forwarded-For": "203.0.113.5",
            SECRET_HEADER: "valid_secret",
        })
        self.assertEqual(response.status, 403)

    async def test_rejects_missing_or_wrong_secret(self):
        response = await self.invoke({"X-Forwarded-For": "149.154.160.20"})
        self.assertEqual(response.status, 401)

    async def test_health_route_is_not_restricted_to_telegram(self):
        response = await self.invoke({}, method="GET", path="/healthz")
        self.assertEqual(response.status, 204)


class FakeMessage:
    def __init__(self, user_id: int, text: str):
        self.from_user = SimpleNamespace(id=user_id)
        self.text = text
        self.caption = None
        self.replies: list[str] = []

    async def reply(self, text: str):
        self.replies.append(text)
        return SimpleNamespace(text=text, caption=None)


class InMemoryRateLimitTests(unittest.IsolatedAsyncioTestCase):
    async def test_limits_non_admin_to_two_messages_but_exempts_start(self):
        middleware = InMemoryRateLimitMiddleware(admin_user_id=99, limit=2)
        message = cast(Message, FakeMessage(42, "/start"))
        handled = 0

        async def handler(event, data):
            self.assertIs(event, message)
            self.assertEqual(data, {})
            nonlocal handled
            handled += 1
            return "handled"

        await middleware(handler, message, {})
        message.text = "first request"
        await middleware(handler, message, {})
        message.text = "second request"
        await middleware(handler, message, {})
        message.text = "third request"
        response = await middleware(handler, message, {})

        self.assertEqual(handled, 3)
        self.assertEqual(response.text, RATE_LIMIT_REPLY)
        self.assertEqual(middleware._usage[42], 2)

    async def test_admin_is_not_limited(self):
        middleware = InMemoryRateLimitMiddleware(admin_user_id=99, limit=2)
        message = cast(Message, FakeMessage(99, "request"))
        handler = AsyncMock(return_value="handled")

        for _ in range(3):
            await middleware(handler, message, {})

        self.assertEqual(handler.await_count, 3)
        self.assertNotIn(99, middleware._usage)


class AuditMiddlewareTests(unittest.IsolatedAsyncioTestCase):
    async def test_logs_user_input_and_all_textual_bot_responses_as_json(self):
        bot = AuditedBot(token="123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef")
        message = cast(
            Message,
            FakeMessage(42, "https://github.com/a/b https://github.com/c/d"),
        )
        middleware = AuditMiddleware()
        captured = StringIO()

        async def handler(event, data):
            self.assertIs(event, message)
            self.assertEqual(data, {})
            await bot(SendMessage(chat_id=42, text="processing"))
            await bot(SendMessage(chat_id=42, text="finished"))

        with patch.object(Bot, "__call__", new=AsyncMock(return_value=None)):
            with redirect_stdout(captured):
                await middleware(handler, message, {})
        await bot.session.close()

        record = json.loads(captured.getvalue())
        self.assertEqual(record["user_id"], 42)
        self.assertEqual(record["input_text"], message.text)
        self.assertEqual(record["output"], ["processing", "finished"])


class WebhookAppWiringTests(unittest.IsolatedAsyncioTestCase):
    async def test_health_and_webhook_routes_are_registered(self):
        bot = AuditedBot(token="123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef")
        app = create_app(bot, "valid_secret")
        paths = {resource.canonical for resource in app.router.resources()}

        self.assertTrue({"/", "/healthz", TELEGRAM_WEBHOOK_PATH} <= paths)
        await bot.session.close()


if __name__ == "__main__":
    unittest.main()
