import asyncio
from pathlib import Path
import subprocess
from aiogram import Bot, Dispatcher, types
from aiogram.filters import CommandStart
from aiogram.types.input_file import FSInputFile

# Configuration
API_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN_HERE"
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "repo_debate.sqlite"

bot = Bot(token=API_TOKEN)
dp = Dispatcher()


@dp.message(CommandStart())
async def start_handler(message: types.Message):
    await message.reply(
        "Send me two GitHub repository URLs separated by a space (e.g.,\n"
        "https://github.com/owner1/repo1 https://github.com/owner2/repo2)\n"
        "I will debate them factually and send you the PDF report."
    )


@dp.message()
async def handle_request(message: types.Message):
    urls = message.text.strip().split()
    if len(urls) < 2:
        await message.reply("Please provide exactly two URLs.")
        return

    status = await message.reply("Downloading and analyzing repos... this takes a moment.")

    # Run the CLI command using asyncio to avoid blocking
    def run_cli():
        cmd = [
            "python",
            str(BASE_DIR / "main.py"),
            urls[0],
            urls[1],
            "--output",
            str(BASE_DIR / "reports" / f"debate_{message.from_user.id}.pdf"),
        ]
        return subprocess.run(cmd, capture_output=True, text=True)

    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(None, run_cli)

    if result.returncode != 0:
        await message.reply(f"Debate failed:\n{result.stderr[-200:]}")
        return

    pdf_path = BASE_DIR / "reports" / f"debate_{message.from_user.id}.pdf"
    if pdf_path.exists():
        await bot.send_document(
            chat_id=message.chat.id,
            document=FSInputFile(pdf_path),
            caption="Here is your factual debate verdict and scorecard.",
        )
    else:
        await message.reply("Debate finished, but the PDF wasn't generated.")


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())