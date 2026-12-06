import asyncio
import logging
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from uuid import uuid4

from aiohttp import web
from aiogram import Bot, Dispatcher, types
from aiogram.filters import CommandStart
from aiogram.types.input_file import FSInputFile
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from middleware import (  # noqa: E402
    AuditMiddleware,
    AuditedBot,
    InMemoryRateLimitMiddleware,
    TELEGRAM_WEBHOOK_PATH,
    telegram_webhook_security,
    validate_webhook_secret,
)
from src.ingestor import RepositoryNotFoundError, parse_github_ref  # noqa: E402

MAIN_PATH = BASE_DIR / "main.py"
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
INVALID_INPUT_REPLY = "Kiddo, please send two valid GitHub repository URLs."
SAME_REPO_REPLY = "Kiddo, those links are the same repo. Please send two different GitHub repos."
REPO_NOT_FOUND_REPLY = "Kiddo, I couldn't access one repo. Check that both URLs are correct and public."
GITHUB_REPO_URL = re.compile(
    r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?/?",
    re.IGNORECASE,
)

load_dotenv(BASE_DIR / ".env")
TELEGRAM_ADMIN_USER_ID = os.getenv("TELEGRAM_ADMIN_USER_ID", "").strip()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

dp = Dispatcher()
dp.message.outer_middleware(AuditMiddleware())


def parse_github_urls(text: str | None) -> tuple[str, str] | None:
    if not text:
        return None

    urls = text.split()
    if len(urls) != 2 or any(GITHUB_REPO_URL.fullmatch(url) is None for url in urls):
        return None

    normalized_urls = [
        re.sub(
            r"^https?://github\.com",
            lambda match: match.group().lower(),
            url,
            flags=re.IGNORECASE,
        )
        for url in urls
    ]
    return normalized_urls[0], normalized_urls[1]


def run_main(repo_urls: tuple[str, str], output_path: Path) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        str(MAIN_PATH),
        *repo_urls,
        "--output",
        str(output_path),
    ]
    env = os.environ.copy()
    env.setdefault("DATA_DIR", str(DATA_DIR))
    env.setdefault("OUTPUT_DIR", str(REPORTS_DIR))
    return subprocess.run(
        command,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        env=env,
    )


@dp.message(CommandStart())
async def start_handler(message: types.Message) -> types.Message:
    return await message.reply(
        "Send two different public GitHub repository URLs separated by a space. "
        "Use actual repository names, not placeholders, and I will send you the PDF report."
    )


@dp.message()
async def handle_request(message: types.Message, bot: Bot) -> types.Message:
    repo_urls = parse_github_urls(message.text)
    if repo_urls is None:
        return await message.reply(INVALID_INPUT_REPLY)

    repo_a = parse_github_ref(repo_urls[0])
    repo_b = parse_github_ref(repo_urls[1])
    if tuple(part.casefold() for part in repo_a[:2]) == tuple(part.casefold() for part in repo_b[:2]):
        return await message.reply(SAME_REPO_REPLY)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / f"debate_{message.chat.id}_{uuid4().hex}.pdf"
    await message.reply("Downloading and analyzing repos... this takes a moment.")

    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(None, run_main, repo_urls, output_path)
    except OSError as exc:
        logger.exception("Could not start debate subprocess")
        return await message.reply(f"Could not start the debate process:\n{exc}")

    if result.returncode != 0:
        error = result.stderr.strip() or result.stdout.strip()
        if not error:
            error = f"Debate process exited with status {result.returncode} and no error output."
        logger.error("Debate subprocess failed (exit %s):\n%s", result.returncode, error[-3500:])
        if f"{RepositoryNotFoundError.__name__}:" in error:
            return await message.reply(REPO_NOT_FOUND_REPLY)
        if len(error) > 3500:
            error = "(last 3500 characters of stderr)\n" + error[-3500:]
        return await message.reply(f"Debate failed:\n{error}")

    if result.stdout.strip():
        logger.info("Debate subprocess output:\n%s", result.stdout[-3500:])
    if result.stderr.strip():
        logger.warning("Debate subprocess stderr:\n%s", result.stderr[-3500:])

    if output_path.exists():
        return await bot.send_document(
            chat_id=message.chat.id,
            document=FSInputFile(output_path),
            caption="Here is your factual debate verdict and scorecard.",
        )
    return await message.reply("Debate finished, but the PDF wasn't generated.")


def create_app(bot: Bot, webhook_secret: str) -> web.Application:
    app = web.Application(middlewares=[telegram_webhook_security(webhook_secret)])

    async def health(request: web.Request) -> web.Response:
        if request.path not in {"/", "/healthz"}:
            raise web.HTTPNotFound()
        return web.Response(text="ok\n", content_type="text/plain")

    app.router.add_get("/", health)
    app.router.add_get("/healthz", health)
    request_handler = SimpleRequestHandler(
        dispatcher=dp,
        bot=bot,
        secret_token=webhook_secret,
        handle_in_background=True,
    )
    request_handler.register(app, path=TELEGRAM_WEBHOOK_PATH)
    setup_application(app, dp, bot=bot)
    return app


async def serve_webhook_app(
    app: web.Application,
    bot: Bot,
    webhook_url: str,
    webhook_secret: str,
    port: int,
) -> None:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host="0.0.0.0", port=port)
    try:
        await site.start()
        await bot.set_webhook(
            url=webhook_url,
            secret_token=webhook_secret,
            allowed_updates=dp.resolve_used_update_types(),
        )
        logger.info("Telegram webhook registered at %s", webhook_url)
        logger.info("Serving Telegram webhook on 0.0.0.0:%s", port)

        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except NotImplementedError:
                pass
        await stop.wait()
    finally:
        await runner.cleanup()


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Set TELEGRAM_BOT_TOKEN in the environment or project .env file.")

    if re.fullmatch(r"[0-9]+", TELEGRAM_ADMIN_USER_ID) is None:
        raise RuntimeError("Set TELEGRAM_ADMIN_USER_ID to your numeric Telegram user ID.")

    webhook_secret = validate_webhook_secret(os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip())
    webhook_base_url = (
        os.getenv("WEBHOOK_BASE_URL", "").strip()
        or os.getenv("RENDER_EXTERNAL_URL", "").strip()
    ).rstrip("/")
    if not webhook_base_url.startswith("https://"):
        raise RuntimeError("Set WEBHOOK_BASE_URL or deploy on Render with HTTPS RENDER_EXTERNAL_URL.")

    dp.message.outer_middleware(InMemoryRateLimitMiddleware(admin_user_id=int(TELEGRAM_ADMIN_USER_ID), limit=2))
    bot = AuditedBot(token=token)
    port = int(os.getenv("PORT", "10000"))
    webhook_url = f"{webhook_base_url}{TELEGRAM_WEBHOOK_PATH}"
    app = create_app(bot, webhook_secret)
    asyncio.run(serve_webhook_app(app, bot, webhook_url, webhook_secret, port))


if __name__ == "__main__":
    main()
