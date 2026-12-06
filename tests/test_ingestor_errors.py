from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.ingestor import RepoIngestor, RepositoryNotFoundError


class IngestorErrorTests(unittest.TestCase):
    def test_404_for_main_and_master_raises_repository_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            ingestor = RepoIngestor(Path(temp_dir))
            not_found = type(
                "CurlResult",
                (),
                {"returncode": 22, "stderr": "curl: (22) The requested URL returned error: 404"},
            )()

            with patch("src.ingestor.subprocess.run", return_value=not_found) as run:
                with self.assertRaises(RepositoryNotFoundError):
                    ingestor._download_zip_via_curl("owner", "missing", Path(temp_dir) / "repo.zip")

            self.assertEqual(run.call_count, 2)


if __name__ == "__main__":
    unittest.main()
