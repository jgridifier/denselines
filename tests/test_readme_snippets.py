"""Run all ```python code blocks from README.md."""
import pathlib, re, textwrap

README = pathlib.Path(__file__).parent.parent / "README.md"


def _extract_blocks():
    text = README.read_text()
    return re.findall(r"```python\n(.*?)```", text, re.DOTALL)


def test_readme_snippets():
    blocks = _extract_blocks()
    assert blocks, "no python blocks found in README.md"
    ns: dict = {}
    for block in blocks:
        exec(textwrap.dedent(block), ns)  # noqa: S102
