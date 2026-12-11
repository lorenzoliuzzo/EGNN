import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS = ("summary.typ", "exam-summary.typ", "slides.typ")
KEY = re.compile(r"""\bnum\(\s*"([^"]+)\"""")


def keys(text: str) -> set[str]:
    return set(KEY.findall(text))


def test_key_pattern_reads_literal_calls_only() -> None:
    text = 'a #num("lp.L32.m-0.20.gain") b #num( "x.y", digits: 0) #let num(key, digits: 3) = 1'
    assert keys(text) == {"lp.L32.m-0.20.gain", "x.y"}


@pytest.mark.parametrize("document", DOCUMENTS)
def test_every_number_in_the_document_is_in_numbers_json(document: str) -> None:
    numbers = json.loads((ROOT / "results" / "numbers.json").read_text())
    cited = keys((ROOT / "report" / document).read_text())
    assert cited, f"{document} cites no numbers: the pattern no longer matches"
    missing = sorted(cited - numbers.keys())
    assert not missing, f"{document} cites keys that results/numbers.json lacks: {missing}"
