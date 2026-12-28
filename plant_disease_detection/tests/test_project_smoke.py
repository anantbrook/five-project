from __future__ import annotations

import ast
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from streamlit.testing.v1 import AppTest


PROJECT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT / "app.py"
NOTEBOOK_PATH = PROJECT / "notebooks" / "plant_disease_detection.ipynb"


class ProjectSmokeTests(unittest.TestCase):
    def test_app_renders_dataset_story_without_model(self) -> None:
        previous_model_dir = os.environ.get("PLANT_MODEL_DIR")
        try:
            with TemporaryDirectory() as missing_model_dir:
                os.environ["PLANT_MODEL_DIR"] = missing_model_dir
                app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
        finally:
            if previous_model_dir is None:
                os.environ.pop("PLANT_MODEL_DIR", None)
            else:
                os.environ["PLANT_MODEL_DIR"] = previous_model_dir

        self.assertFalse(app.exception)
        self.assertTrue(app.warning)
        text = "\n".join(element.value for element in app.markdown)
        headings = "\n".join(element.value for element in app.subheader)
        self.assertIn("The model learns from labeled leaf photos", headings)
        self.assertIn("Class coverage varies", text)
        self.assertTrue((PROJECT / "assets" / "example_tomato_late_blight.jpg").is_file())
        self.assertTrue((PROJECT / "assets" / "class_distribution.png").is_file())

    def test_notebook_parses_and_exports_app_contract(self) -> None:
        notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        sources: list[str] = []
        for index, cell in enumerate(notebook["cells"]):
            source = "".join(cell.get("source", []))
            if cell["cell_type"] == "code":
                python_source = "\n".join(
                    "" if line.lstrip().startswith(("%", "!")) else line
                    for line in source.splitlines()
                )
                ast.parse(python_source, filename=f"notebook cell {index}")
                sources.append(source)

        combined = "\n".join(sources)
        self.assertIn("MODEL_DIR / 'class_names.json'", combined)
        self.assertIn("'best_model.keras'", combined)
        self.assertLess(combined.index("paths = np.asarray"), combined.index("NotebookImage"))


if __name__ == "__main__":
    unittest.main()

