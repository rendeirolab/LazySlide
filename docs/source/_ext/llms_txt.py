"""Sphinx extension and generator for ``llms.txt`` and ``llms-full.txt``.

Produces machine-readable documentation indexes following the https://llmstxt.org/
specification at the root of the HTML documentation build so coding agents and
LLMs can discover LazySlide's guides, conventions, and public API.
"""

from __future__ import annotations

import inspect
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sphinx.application import Sphinx

DEFAULT_BASE_URL = "https://lazyslide.readthedocs.io/en/stable/"
SKILL_URL = (
    "https://github.com/rendeirolab/LazySlide/blob/main/skills/lazyslide/SKILL.md"
)

# Ordered documentation sections: (section heading, list of docnames without suffix).
# "Optional" follows the llmstxt.org convention for secondary context.
DOC_SECTIONS: list[tuple[str, list[str]]] = [
    (
        "Getting Started",
        [
            "installation",
            "getting-started/digital-pathology-primer",
            "getting-started/first-analysis",
        ],
    ),
    (
        "Concepts",
        [
            "concepts/workflow",
            "concepts/data-model",
            "concepts/resolution",
            "concepts/choosing-models",
        ],
    ),
    (
        "How-To Guides",
        [
            "how-to/installation",
            "how-to/slides-and-storage",
            "how-to/tissue-and-tiles",
            "how-to/models-and-features",
            "how-to/segmentation",
            "how-to/annotations",
            "how-to/visualization",
            "how-to/multiple-slides",
            "how-to/troubleshooting",
        ],
    ),
    (
        "Reference",
        [
            "reference/workflow-cheatsheet",
            "reference/outputs",
            "reference/formats",
            "avail_models",
        ],
    ),
    (
        "API Reference",
        [
            "api/preprocess",
            "api/tools",
            "api/segmentation",
            "api/plotting",
            "api/io",
            "api/metrics",
            "api/cv",
            "api/datasets",
            "api/models",
        ],
    ),
    (
        "Optional",
        [
            "tutorials/index",
            "glossary",
            "contributing/index",
        ],
    ),
]

# Sections included verbatim in llms-full.txt (excluding API stubs and Optional).
FULL_TEXT_SECTIONS = {"Getting Started", "Concepts", "How-To Guides", "Reference"}

_RST_UNDERLINE_RE = re.compile(r"^[=\-~^\"'`#*+:._]{3,}\s*$")
_RAW_HTML_BLOCK_RE = re.compile(r"```\{raw\}\s+html.*?```", re.DOTALL)
_SPHINX_ROLE_RE = re.compile(
    r":(?:func|class|mod|doc|ref|term|code):`~?([^`<>]+?)(?:\s*<[^>]+>)?`"
)
_MYST_ROLE_RE = re.compile(
    r"\{(?:func|class|mod|doc|ref|term|code)\}`~?([^`<>]+?)(?:\s*<[^>]+>)?`"
)


# Concise curated descriptions for pages whose first prose line is a recipe step
# or an autosummary stub; falls back to auto-extraction for all other pages.
DOC_DESCRIPTIONS: dict[str, str] = {
    "how-to/installation": "Install LazySlide, optional model extras, and slide readers across environments.",
    "how-to/slides-and-storage": "Open slides, inspect MPP/pyramids, persist analyses to Zarr, and manage keys.",
    "how-to/tissue-and-tiles": "Detect tissues, tile at target MPP/overlap, and build tile neighbor graphs.",
    "how-to/models-and-features": "Extract and aggregate foundation-model features, run tile predictions, and structured tile decisions.",
    "how-to/segmentation": "Run cell, tissue, semantic, and artifact segmentation with memory and overlap tuning.",
    "how-to/visualization": "Plot tissues, tiles, feature maps, and annotations; export publication-quality figures.",
    "how-to/troubleshooting": "Diagnose slide reading, missing MPP, OOM, gated-model auth, key errors, and alignment issues.",
    "api/preprocess": "API reference for `zs.pp` (`find_tissues`, `tile_tissues`, `tile_graph`).",
    "api/tools": "API reference for `zs.tl` (feature extraction, aggregation, zero-shot, tile_decision, spatial domains, virtual staining).",
    "api/segmentation": "API reference for `zs.seg` (`cells`, `cell_types`, `tissue`, `semantic`, `artifact`, `zero_shot`).",
    "api/plotting": "API reference for `zs.pl` (`tissue`, `tiles`, `annotations`, `WSIViewer`).",
    "api/io": "API reference for `zs.io` (QuPath/GeoJSON and NDPA annotation import/export).",
    "api/metrics": "API reference for `zs.metrics` (semantic and instance segmentation metrics).",
    "api/cv": "API reference for `zs.cv` (mask utilities and polygon merging/NMS).",
    "api/datasets": "API reference for `zs.datasets` (bundled sample slides).",
    "api/models": "Generated API reference for `lazyslide_models`.",
}


def resolve_base_url(base_url: str | None = None) -> str:
    """Resolve the canonical docs URL with a trailing slash."""
    url = base_url or os.environ.get("READTHEDOCS_CANONICAL_URL") or DEFAULT_BASE_URL
    return url.rstrip("/") + "/"


def _find_doc_file(srcdir: Path, docname: str) -> Path | None:
    for suffix in (".md", ".rst"):
        candidate = srcdir / f"{docname}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def _clean_inline_markup(text: str) -> str:
    text = _SPHINX_ROLE_RE.sub(r"`\1`", text)
    text = _MYST_ROLE_RE.sub(r"`\1`", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_title_and_summary(path: Path) -> tuple[str, str]:
    """Extract the document title and a concise one-line summary."""
    lines = path.read_text(encoding="utf-8").splitlines()
    title = path.stem.replace("-", " ").replace("_", " ").title()
    body_start = 0

    if path.suffix == ".md":
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip()
                body_start = idx + 1
                break
    else:
        for idx in range(len(lines) - 1):
            current = lines[idx].strip()
            nxt = lines[idx + 1].strip()
            if (
                current
                and not current.startswith("..")
                and _RST_UNDERLINE_RE.match(nxt)
                and len(nxt) >= len(current)
            ):
                title = current
                body_start = idx + 2
                break

    title = _clean_inline_markup(title)

    summary_parts: list[str] = []
    in_fence = False
    in_directive = False
    body_lines = lines[body_start:]
    for idx, raw_line in enumerate(body_lines):
        stripped = raw_line.strip()
        if stripped.startswith(("```", ":::")):
            in_fence = not in_fence
            if summary_parts:
                break
            continue
        if in_fence:
            continue
        if stripped.startswith(".. "):
            in_directive = True
            if summary_parts:
                break
            continue
        if in_directive:
            if stripped == "" or raw_line.startswith((" ", "\t")):
                continue
            in_directive = False
        if not stripped:
            if summary_parts:
                break
            continue
        if idx + 1 < len(body_lines) and _RST_UNDERLINE_RE.match(
            body_lines[idx + 1].strip()
        ):
            if summary_parts:
                break
            continue
        if stripped.startswith(("#", "|", "-", "*", ":")) or _RST_UNDERLINE_RE.match(
            stripped
        ):
            if summary_parts:
                break
            continue
        summary_parts.append(stripped)

    summary = _clean_inline_markup(" ".join(summary_parts))
    if len(summary) > 180:
        summary = summary[:177].rsplit(" ", 1)[0].rstrip(".,;:") + "..."
    return title, summary


def _render_api_summary() -> str:
    """Render a compact summary of LazySlide's public Python API."""
    import lazyslide as zs

    lines = [
        "# LazySlide Public API Summary",
        "",
        "Top-level imports: `import lazyslide as zs` (`zs.open_wsi`, `zs.agg_wsi`, `zs.settings`).",
        "Models live in `lazyslide_models` (`from lazyslide_models import list_models, MODEL_REGISTRY`).",
        "",
    ]

    for mod_name in ("pp", "tl", "seg", "pl", "io", "datasets", "metrics", "cv"):
        mod = getattr(zs, mod_name)
        exports = getattr(mod, "__all__", [])
        if not exports:
            continue
        lines.append(f"## `zs.{mod_name}`")
        lines.append("")
        for name in exports:
            obj = getattr(mod, name)
            doc = inspect.getdoc(obj) or ""
            first_line = doc.splitlines()[0].strip() if doc else ""
            if first_line:
                lines.append(f"- `zs.{mod_name}.{name}`: {first_line}")
            else:
                lines.append(f"- `zs.{mod_name}.{name}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_llms_txt(srcdir: Path, base_url: str | None = None) -> str:
    """Build the concise ``llms.txt`` index following llmstxt.org."""
    root = resolve_base_url(base_url)

    lines = [
        "# LazySlide",
        "",
        (
            "> Accessible and interoperable whole-slide image (WSI) analysis in Python, "
            "built on WSIData and SpatialData for the scverse ecosystem."
        ),
        "",
        (
            "LazySlide (`import lazyslide as zs`) provides preprocessing (tissue detection, "
            "MPP-aware tiling, tile graphs), 30+ pathology foundation models via "
            "`lazyslide_models`, cell/tissue/semantic/artifact segmentation, vision-language "
            "zero-shot analysis and structured tile decisions, spatial domains, and scverse "
            "interoperability."
        ),
        "",
        f"- Full documentation in a single file: [llms-full.txt]({root}llms-full.txt)",
        f"- Coding-agent skill (`SKILL.md` + references): [skills/lazyslide/SKILL.md]({SKILL_URL})",
        "",
    ]

    for section_title, docnames in DOC_SECTIONS:
        entries: list[str] = []
        for docname in docnames:
            path = _find_doc_file(srcdir, docname)
            url = f"{root}{docname}.html"
            if path is not None:
                title, extracted_summary = _extract_title_and_summary(path)
                summary = DOC_DESCRIPTIONS.get(docname, extracted_summary)
                if summary:
                    entries.append(f"- [{title}]({url}): {summary}")
                else:
                    entries.append(f"- [{title}]({url})")
            elif docname == "api/models":
                entries.append(f"- [Models API]({url}): {DOC_DESCRIPTIONS[docname]}")
        if entries:
            lines.append(f"## {section_title}")
            lines.append("")
            lines.extend(entries)
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_llms_full_txt(srcdir: Path, base_url: str | None = None) -> str:
    """Build ``llms-full.txt`` combining core guides and the public API summary."""
    root = resolve_base_url(base_url)
    chunks = [
        "\n".join(
            [
                "# LazySlide — Full Documentation for LLMs",
                "",
                f"> Canonical docs: {root}",
                f"> Concise index: {root}llms.txt",
            ]
        )
    ]

    for section_title, docnames in DOC_SECTIONS:
        if section_title not in FULL_TEXT_SECTIONS:
            continue
        for docname in docnames:
            path = _find_doc_file(srcdir, docname)
            if path is None:
                continue
            raw = path.read_text(encoding="utf-8")
            cleaned = _RAW_HTML_BLOCK_RE.sub("", raw).strip()
            chunks.append(f"<!-- Source: {root}{docname}.html -->\n\n{cleaned}")

    chunks.append(_render_api_summary().strip())
    return "\n\n---\n\n".join(chunk for chunk in chunks if chunk) + "\n"


def write_llms_files(
    srcdir: Path, outdir: Path, base_url: str | None = None
) -> tuple[Path, Path]:
    """Generate and write ``llms.txt`` and ``llms-full.txt`` into ``outdir``."""
    outdir.mkdir(parents=True, exist_ok=True)
    llms_path = outdir / "llms.txt"
    llms_full_path = outdir / "llms-full.txt"

    llms_path.write_text(build_llms_txt(srcdir, base_url=base_url), encoding="utf-8")
    llms_full_path.write_text(
        build_llms_full_txt(srcdir, base_url=base_url), encoding="utf-8"
    )
    return llms_path, llms_full_path


def _on_build_finished(app: Sphinx, exception: Exception | None) -> None:
    if exception is not None:
        return
    if getattr(app.builder, "format", None) != "html":
        return
    llms_path, llms_full_path = write_llms_files(Path(app.srcdir), Path(app.outdir))
    print(f"Generated {llms_path} and {llms_full_path}")


def setup(app: Sphinx) -> dict[str, object]:
    """Register the ``llms.txt`` generator on Sphinx HTML builds."""
    app.connect("build-finished", _on_build_finished)
    return {"version": "0.1", "parallel_read_safe": True}
