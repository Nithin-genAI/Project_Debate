import asyncio
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

from aiogram import Bot, Dispatcher, types
from aiogram.filters import CommandStart
from aiogram.types.input_file import FSInputFile
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
MAIN_PATH = BASE_DIR / "main.py"
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
INVALID_INPUT_REPLY = "I am built for repo debate. Please provide two GitHub repository URLs."
GITHUB_REPO_URL = re.compile(
    r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?/?",
    re.IGNORECASE,
)

load_dotenv(BASE_DIR / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

dp = Dispatcher()


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path not in {"/", "/healthz"}:
            self.send_error(404)
            return

        body = b"ok\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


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
async def start_handler(message: types.Message) -> None:
    await message.reply(
        "Send exactly two GitHub repository URLs separated by a space (e.g.,\n"
        "https://github.com/owner1/repo1 https://github.com/owner2/repo2)\n"
        "I will debate them factually and send you the PDF report."
    )


@dp.message()
async def handle_request(message: types.Message, bot: Bot) -> None:
    repo_urls = parse_github_urls(message.text)
    if repo_urls is None:
        await message.reply(INVALID_INPUT_REPLY)
        return

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / f"debate_{message.chat.id}_{uuid4().hex}.pdf"
    await message.reply("Downloading and analyzing repos... this takes a moment.")

    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(None, run_main, repo_urls, output_path)
    except OSError as exc:
        logger.exception("Could not start debate subprocess")
        await message.reply(f"Could not start the debate process:\n{exc}")
        return

    if result.returncode != 0:
        error = result.stderr.strip() or result.stdout.strip()
        if not error:
            error = f"Debate process exited with status {result.returncode} and no error output."
        logger.error("Debate subprocess failed (exit %s):\n%s", result.returncode, error[-3500:])
        if len(error) > 3500:
            error = "(last 3500 characters of stderr)\n" + error[-3500:]
        await message.reply(f"Debate failed:\n{error}")
        return

    if result.stdout.strip():
        logger.info("Debate subprocess output:\n%s", result.stdout[-3500:])
    if result.stderr.strip():
        logger.warning("Debate subprocess stderr:\n%s", result.stderr[-3500:])

    if output_path.exists():
        await bot.send_document(
            chat_id=message.chat.id,
            document=FSInputFile(output_path),
            caption="Here is your factual debate verdict and scorecard.",
        )
    else:
        await message.reply("Debate finished, but the PDF wasn't generated.")


async def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Set TELEGRAM_BOT_TOKEN in the environment or project .env file.")

    bot = Bot(token=token)
    port = int(os.getenv("PORT", "10000"))
    health_server = ThreadingHTTPServer(("0.0.0.0", port), HealthHandler)
    health_server_task = asyncio.create_task(asyncio.to_thread(health_server.serve_forever))
    logger.info("Starting Telegram polling and health server on 0.0.0.0:%s", port)
    try:
        await dp.start_polling(bot, handle_signals=True, close_bot_session=False)
    finally:
        await asyncio.to_thread(health_server.shutdown)
        health_server.server_close()
        await health_server_task
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
