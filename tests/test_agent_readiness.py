"""Drift and integrity tests for LazySlide's Agent Skill and llms.txt generator."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import lazyslide as zs

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = REPO_ROOT / "skills" / "lazyslide"
DOCS_SRC = REPO_ROOT / "docs" / "source"


def _load_llms_txt_module():
    ext_path = DOCS_SRC / "_ext" / "llms_txt.py"
    spec = importlib.util.spec_from_file_location("llms_txt", ext_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_skill_frontmatter_and_reference_links():
    skill_md = SKILL_DIR / "SKILL.md"
    assert skill_md.is_file()
    text = skill_md.read_text(encoding="utf-8")

    match = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    assert match is not None, "SKILL.md must begin with YAML frontmatter"
    frontmatter = match.group(1)
    assert re.search(r"^name:\s*lazyslide\s*$", frontmatter, re.MULTILINE)
    assert re.search(r"^description:\s*\S+", frontmatter, re.MULTILINE)

    links = re.findall(r"\[[^\]]+\]\((references/[^)]+)\)", text)
    assert links, "SKILL.md should route to reference files under references/"
    for rel_path in links:
        target = SKILL_DIR / rel_path
        assert target.is_file(), f"Broken skill reference link: {rel_path}"


def test_skill_referenced_symbols_exist_in_lazyslide():
    symbol_re = re.compile(
        r"\bzs\.([a-zA-Z_][a-zA-Z0-9_]*)(?:\.([a-zA-Z_][a-zA-Z0-9_]*))?"
    )
    md_files = sorted(SKILL_DIR.rglob("*.md"))
    assert md_files

    checked = 0
    for md_file in md_files:
        text = md_file.read_text(encoding="utf-8")
        for first, second in symbol_re.findall(text):
            assert hasattr(zs, first), f"{md_file.name} references missing zs.{first}"
            if second:
                sub = getattr(zs, first)
                assert hasattr(sub, second), (
                    f"{md_file.name} references missing zs.{first}.{second}"
                )
            checked += 1

    assert checked > 20, "Expected to verify LazySlide symbols in skill docs"


def test_llms_txt_generation(tmp_path: Path):
    llms_txt = _load_llms_txt_module()

    llms_path, full_path = llms_txt.write_llms_files(
        DOCS_SRC,
        tmp_path,
        base_url="https://lazyslide.readthedocs.io/en/latest",
    )

    index_text = llms_path.read_text(encoding="utf-8")
    assert index_text.startswith("# LazySlide\n")
    assert "\n> " in index_text
    assert "https://lazyslide.readthedocs.io/en/latest/llms-full.txt" in index_text
    assert "skills/lazyslide/SKILL.md" in index_text
    assert ":code:`" not in index_text
    for heading in (
        "## Getting Started",
        "## Concepts",
        "## How-To Guides",
        "## Reference",
        "## API Reference",
        "## Optional",
    ):
        assert heading in index_text

    full_text = full_path.read_text(encoding="utf-8")
    assert "# LazySlide — Full Documentation for LLMs" in full_text
    assert "# LazySlide Public API Summary" in full_text
    assert "`zs.pp.find_tissues`" in full_text
    assert "`zs.tl.feature_extraction`" in full_text
    assert "`zs.tl.tile_decision`" in full_text
    assert "<script" not in full_text
