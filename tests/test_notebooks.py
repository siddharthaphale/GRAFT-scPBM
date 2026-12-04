"""Check that the analyses remain standalone and share the public package."""

import unittest
from pathlib import Path

import nbformat


class NotebookTests(unittest.TestCase):
    """Inspect the published notebook documents."""

    def test_notebook_structure(self) -> None:
        """Check cell schemas, local imports and clean outputs.

        Returns:
            None: Confirm the structure of each notebook.
        """
        folder = Path(__file__).resolve().parents[1] / "notebooks"
        notebooks = sorted(folder.rglob("*.ipynb"))
        self.assertTrue(notebooks)
        for path in notebooks:
            with self.subTest(notebook=path.stem):
                document = nbformat.read(path, as_version=4)
                nbformat.validate(document)
                self.assertEqual(document.cells[0].cell_type, "markdown")
                code = [cell for cell in document.cells if cell.cell_type == "code"]
                self.assertTrue(any("from graft." in cell.source for cell in code))
                self.assertFalse(any(cell.outputs for cell in code))
