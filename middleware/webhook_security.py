from __future__ import annotations

import hmac
import ipaddress
import logging
import re
from collections.abc import Awaitable, Callable

from aiohttp import web
from aiohttp.typedefs import Middleware

TELEGRAM_WEBHOOK_PATH = "/telegram/webhook"
TELEGRAM_WEBHOOK_NETWORKS = (
    ipaddress.ip_network("149.154.160.0/20"),
    ipaddress.ip_network("91.108.4.0/22"),
)
SECRET_HEADER = "X-Telegram-Bot-Api-Secret-Token"
logger = logging.getLogger(__name__)


def validate_webhook_secret(secret: str) -> str:
    if not 1 <= len(secret) <= 256 or re.fullmatch(r"[A-Za-z0-9_-]+", secret) is None:
        raise ValueError(
            "TELEGRAM_WEBHOOK_SECRET must be 1-256 characters using only letters, digits, '_' or '-'."
        )
    return secret


def _client_ip(request: web.Request) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    forwarded_for = request.headers.get("X-Forwarded-For", "")
    candidate = forwarded_for.split(",", 1)[0].strip() if forwarded_for else (request.remote or "")
    try:
        return ipaddress.ip_address(candidate)
    except ValueError:
        return None


def telegram_webhook_security(secret: str) -> Middleware:
    expected_secret = validate_webhook_secret(secret)

    @web.middleware
    async def middleware(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        if request.method != "POST" or request.path != TELEGRAM_WEBHOOK_PATH:
            return await handler(request)

        client_ip = _client_ip(request)
        if client_ip is None or not any(client_ip in network for network in TELEGRAM_WEBHOOK_NETWORKS):
            logger.warning("Rejected webhook request from non-Telegram IP %s", client_ip)
            return web.Response(status=403, text="Forbidden")

        supplied_secret = request.headers.get(SECRET_HEADER, "")
        if not hmac.compare_digest(supplied_secret, expected_secret):
            logger.warning("Rejected webhook request with invalid Telegram secret")
            return web.Response(status=401, text="Unauthorized")

        return await handler(request)

    return middleware
