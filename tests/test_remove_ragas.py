import unittest
from pathlib import Path

from company_supportbot import schemas
from company_supportbot.api import routes_eval


ROOT = Path(__file__).resolve().parents[1]


class RemoveRagasTests(unittest.TestCase):
    def test_ragas_backend_and_request_models_are_removed(self):
        self.assertFalse(
            (ROOT / "src/company_supportbot/evaluation/ragas_eval.py").exists()
        )
        self.assertFalse(hasattr(routes_eval, "run"))
        self.assertFalse(hasattr(routes_eval, "get_results"))
        self.assertFalse(hasattr(schemas, "RunEvalRequest"))
        self.assertFalse(hasattr(schemas, "RunRetrievalEvalRequest") and hasattr(
            schemas.RunRetrievalEvalRequest, "provider"
        ))

    def test_retrieval_evaluation_remains_available(self):
        self.assertTrue(hasattr(routes_eval, "run_retrieval"))
        self.assertTrue(hasattr(routes_eval, "retrieval_history"))
        self.assertTrue(hasattr(routes_eval, "retrieval_history_item"))

    def test_application_sources_have_no_ragas_surface(self):
        paths = [
            ROOT / "README.md",
            ROOT / "pyproject.toml",
            ROOT / "src/company_supportbot/api/routes_eval.py",
            ROOT / "src/company_supportbot/schemas.py",
            ROOT / "src/company_supportbot/web/static/index.html",
            ROOT / "src/company_supportbot/web/static/app.js",
            ROOT / "src/company_supportbot/web/static/style.css",
        ]
        for path in paths:
            self.assertNotIn("ragas", path.read_text(encoding="utf-8").lower(), path)


if __name__ == "__main__":
    unittest.main()
