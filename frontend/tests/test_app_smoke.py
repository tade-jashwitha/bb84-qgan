import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[2]


class AppSmokeTests(unittest.TestCase):
    def test_app_startup_and_each_page_renders(self):
        app = AppTest.from_file(str(ROOT / "frontend/app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        for page in sorted((ROOT / "frontend/pages").glob("*.py")):
            compile(page.read_text(encoding="utf-8"), str(page), "exec")
            relative = page.relative_to(ROOT / "frontend").as_posix()
            page_app = app.switch_page(relative).run()
            self.assertFalse(page_app.exception, f"{page.name}: {page_app.exception}")

    def test_interactive_page_actions(self):
        app = AppTest.from_file(str(ROOT / "frontend/app.py"), default_timeout=20).run()
        app.switch_page("pages/03_noise_bb84.py").run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Observed QBER" in metric.label for metric in app.metric))
        app.switch_page("pages/09_finite_key.py").run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Conditional floored bound" in metric.label for metric in app.metric))
        app.switch_page("pages/08_assessment.py").run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Observed QBER" in metric.label for metric in app.metric))


if __name__ == "__main__":
    unittest.main()
