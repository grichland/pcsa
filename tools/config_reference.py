"""Write docs/configuration.md from config/agent.yaml: every key with its shipped value and its comment.

    uv run python tools/config_reference.py [--check]

The page is generated so that the settings and their descriptions have one source, the YAML file;
tests/unit/test_config_reference.py fails when the page is out of date. --check only compares."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "config" / "agent.yaml"
PAGE = ROOT / "docs" / "configuration.md"
KEY = re.compile(r"^(?P<indent> *)(?P<key>[A-Za-z_][\w]*):(?P<value>[^#]*?)\s*(?:#\s?(?P<comment>.*))?$")
CONTINUED = re.compile(r"^(?P<indent> +)#\s?(?P<comment>.*)$")
HEADER = """# Configuration

Generated from `config/agent.yaml` by `tools/config_reference.py`; edit the YAML file, not this page.

Every value below is the shipped one. `--set section.key=value` on any `pcsa` command, or the environment
variable `PCSA__section__key`, changes one for a single run. Unknown and missing keys are refused at start-up.
"""


TABLE = ["| Key | Value | Meaning |", "|---|---|---|"]


def _cell(text: str) -> str:
    return text.replace("|", "\\|").strip()


def entries(text: str) -> tuple[list[str], list[tuple[str, str, str]]]:
    """(the file's opening comment lines, [(dotted key, value, comment)]) in file order.

    An indented comment after a blank line or a section key opens a group: a row with an empty key whose comment is
    the group's heading line, then its other lines."""
    intro: list[str] = []
    rows: list[list[str]] = []
    stack: list[tuple[int, str]] = []
    group: list[str] | None = None
    for line in text.splitlines():
        if not rows and line.startswith("#"):
            intro.append(line.lstrip("# ").rstrip())
            continue
        if not line.strip():
            group = []
            continue
        key = KEY.match(line)
        if key:
            if group:
                rows.append(["", "", "\n".join(group)])
            group = None
            indent = len(key["indent"])
            stack = [(i, k) for i, k in stack if i < indent] + [(indent, key["key"])]
            rows.append([".".join(k for _, k in stack), key["value"].strip(), (key["comment"] or "").strip()])
            group = [] if not key["value"].strip() and indent == 0 else None  # a section may open with a heading
            continue
        more = CONTINUED.match(line)
        if more and group is not None:
            group.append(more["comment"].strip())
        elif more and rows:
            rows[-1][2] = f"{rows[-1][2]} {more['comment'].strip()}".strip()
    return intro, [(k, v, c) for k, v, c in rows]


def render(text: str) -> str:
    _, rows = entries(text)
    out = [HEADER]
    section = None
    for key, value, comment in rows:
        top = key.split(".")[0] if key else section
        if not key:  # a group heading inside the section
            heading, _, more = comment.partition("\n")
            out += ["", f"### {heading}", "", " ".join(more.split("\n")) + "\n" if more else None, *TABLE]
            continue
        if "." not in key and not value:
            section = top
            out += [f"\n## `{top}`\n", comment + "\n" if comment else "", *TABLE]
            continue
        if section != top:  # a top-level key with a value of its own
            section = None
            out += [f"\n## `{key}`\n", f"`{value}`" + (f": {comment}" if comment else ""), ""]
            continue
        shown = f"`{_cell(value)}`" if value else ""
        out.append(f"| `{key}` | {shown} | {_cell(comment)} |")
    lines = [line for line in out if line is not None]
    lines = [x for i, x in enumerate(lines) if not _unused_header(lines, i)]
    return "\n".join(lines).rstrip() + "\n"


def _unused_header(lines: list[str], i: int) -> bool:
    """A table header with no row under it (a section that opens with a group)."""
    at = i if lines[i] == TABLE[0] else i - 1 if lines[i] == TABLE[1] else -1
    has_row = at + 2 < len(lines) and lines[at + 2].startswith("| `")
    return at >= 0 and lines[at : at + 2] == TABLE and not has_row


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--check", action="store_true", help="report whether the page is current; write nothing")
    a = ap.parse_args()
    page = render(SOURCE.read_text(encoding="utf-8"))
    if a.check:
        current = PAGE.is_file() and PAGE.read_text(encoding="utf-8") == page
        print("docs/configuration.md is current" if current else "docs/configuration.md is out of date")
        return 0 if current else 1
    PAGE.write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {PAGE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
