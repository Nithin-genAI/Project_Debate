import asyncio
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from ui.bot import (
    INVALID_INPUT_REPLY,
    REPO_NOT_FOUND_REPLY,
    SAME_REPO_REPLY,
    handle_request,
)


class FakeMessage:
    def __init__(self, text: str):
        self.text = text
        self.chat = SimpleNamespace(id=1)
        self.replies: list[str] = []

    async def reply(self, text: str):
        self.replies.append(text)
        return SimpleNamespace(text=text, caption=None)


class TelegramBotResponseTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_input_gets_short_github_prompt(self):
        message = FakeMessage("Hi")

        await handle_request(message, None)

        self.assertEqual(message.replies, [INVALID_INPUT_REPLY])

    async def test_same_repository_in_different_url_forms_is_rejected(self):
        message = FakeMessage(
            "https://github.com/FastAPI/fastapi.git/ https://github.com/fastapi/FASTAPI"
        )

        await handle_request(message, None)

        self.assertEqual(message.replies, [SAME_REPO_REPLY])

    async def test_ingestor_not_found_error_gets_friendly_response(self):
        message = FakeMessage("https://github.com/owner/missing https://github.com/owner/valid")
        failed = subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout="",
            stderr="src.ingestor.RepositoryNotFoundError: owner/missing was not found",
        )
        loop = asyncio.get_running_loop()

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("ui.bot.REPORTS_DIR", Path(temp_dir)):
                with patch.object(loop, "run_in_executor", new=AsyncMock(return_value=failed)):
                    await handle_request(message, None)

        self.assertEqual(message.replies[-1], REPO_NOT_FOUND_REPLY)


if __name__ == "__main__":
    unittest.main()
