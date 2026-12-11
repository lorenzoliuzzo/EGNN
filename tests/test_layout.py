import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# the one script whose job is to run the others
RUNS_OTHER_SCRIPTS = {"exam_pipeline.py"}


def benchmark_imports(path: Path) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and (
                node.module == "benchmarks" or node.module.startswith("benchmarks.")):
            found.append(node.module)
        elif isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.startswith("benchmarks")]
    return found


def test_the_scan_sees_both_import_forms(tmp_path: Path) -> None:
    script = tmp_path / "x.py"
    script.write_text("from benchmarks import a\nfrom benchmarks.b import c\nimport benchmarks.d\n"
                      "from src.experiment import train\n")
    assert benchmark_imports(script) == ["benchmarks", "benchmarks.b", "benchmarks.d"]


@pytest.mark.parametrize("script", sorted((ROOT / "benchmarks").glob("*.py")),
                         ids=lambda p: p.name)
def test_benchmarks_share_code_only_through_src(script: Path) -> None:
    if script.name in RUNS_OTHER_SCRIPTS:
        return
    assert not benchmark_imports(script), (
        f"{script.name} imports another benchmark; move the shared code into src/")
