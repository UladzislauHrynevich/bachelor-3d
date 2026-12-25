"""SK: Notebooky sa inak spúšťajú až na GPU; tu sa aspoň overí, že ich kód je platný Python.

EN: The notebooks otherwise run only on a GPU; here at least their code is checked to be valid Python.
"""
import ast
import json
import re
from pathlib import Path

import pytest


@pytest.mark.parametrize("path", sorted(Path("gpu").glob("*.ipynb")), ids=lambda path: path.name)
def test_cells_are_valid_python(path):
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code" and not "".join(cell["source"]).startswith("%%"):
            # príkazy notebooku !… a %… / notebook commands !… and %…
            ast.parse(re.sub(r"(?m)^(\s*)[!%].*$", r"\1pass", "".join(cell["source"])))
