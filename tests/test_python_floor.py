"""Every module must parse on the oldest Python the project claims to support.

A nested *same-quote* f-string - `f"{d["k"]}"` - is PEP 701, legal on 3.12 and a
SyntaxError on 3.11. It therefore passes every check on a modern interpreter and then
fails at *import* on the CI matrix, taking the CLI, the web UI and most of the suite with
it. `ast.parse(feature_version=...)` does NOT catch it (feature_version does not reach the
f-string tokenizer), so this walks the f-strings and compares quote characters directly.
"""

import ast
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODULES = sorted((ROOT / "cora").rglob("*.py"))


def python_floor() -> tuple[int, int]:
    text = (ROOT / "pyproject.toml").read_text()
    m = re.search(r'requires-python\s*=\s*"[^0-9]*(\d+)\.(\d+)', text)
    assert m, "pyproject.toml does not declare requires-python"
    return int(m.group(1)), int(m.group(2))


def nested_same_quote(source: str) -> list[tuple[int, str]]:
    """F-strings whose own quote character appears inside their braces.

    On an interpreter older than 3.12 the source does not parse at all, and that refusal
    is the finding - there is nothing left to walk. On 3.12+ it parses, so the quote
    characters have to be compared by hand.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        if "f-string" in (e.msg or ""):
            return [(e.lineno or 0, (e.text or "").strip()[:70])]
        raise
    bad = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.JoinedStr):
            continue
        seg = ast.get_source_segment(source, node) or ""
        m = re.match(r'[a-zA-Z]*("""|\'\'\'|"|\')', seg)
        if not m:
            continue
        quote = m.group(1)
        if len(quote) == 3:          # a triple-quoted f-string may nest the single form
            continue
        for value in node.values:
            if not isinstance(value, ast.FormattedValue):
                continue
            inner = ast.get_source_segment(source, value.value) or ""
            if quote in inner:
                bad.append((node.lineno, seg[:70]))
    return bad


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_no_f_string_needs_a_newer_python_than_we_support(path):
    floor = python_floor()
    if floor >= (3, 12):
        pytest.skip("PEP 701 is available on the declared floor")
    bad = nested_same_quote(path.read_text())
    assert not bad, (f"{path.name} uses PEP 701 f-strings, a SyntaxError on "
                     f"Python {floor[0]}.{floor[1]}: " + "; ".join(f"line {n}: {s}" for n, s in bad))


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_every_module_parses_on_the_oldest_supported_python(path):
    """The rest of the grammar, which feature_version does cover."""
    try:
        ast.parse(path.read_text(), filename=str(path), feature_version=python_floor())
    except SyntaxError as e:
        pytest.fail(f"{path.name} needs newer than {python_floor()}: line {e.lineno}: {e.msg}")


def test_the_guard_catches_the_bug_it_was_written_for():
    """The regression that prompted this: it shipped and broke the 3.10 and 3.11 jobs.

    This must hold on every supported interpreter, which is the subtlety: on 3.11 the bad
    sample cannot be parsed at all, so the guard has to report it from the SyntaxError
    rather than from the tree.
    """
    assert nested_same_quote('''x = f"card {card['id']}"''') == []
    bad = nested_same_quote('''x = f"card {card["id"]} here"''')
    assert bad, "the guard missed a PEP 701 f-string"
    assert bad[0][0] == 1
