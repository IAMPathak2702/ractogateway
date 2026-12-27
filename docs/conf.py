# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from __future__ import annotations

import inspect
import re
import sys
import warnings
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

from sphinx.deprecation import RemovedInSphinx10Warning


warnings.filterwarnings("ignore", category=RemovedInSphinx10Warning)


class _SphinxApp(Protocol):
    outdir: str | Path

    def connect(self, event: str, callback: object, priority: int = 500) -> int: ...


# Make the src layout visible to autodoc
DOCS_DIR = Path(__file__).parent
SRC_DIR = DOCS_DIR.parent / "src"
PACKAGE_DIR = SRC_DIR / "ractogateway"
GENERATED_MODULES_DIR = DOCS_DIR / "api" / "modules"
sys.path.insert(0, str(SRC_DIR))


def _load_version() -> str:
    version_file = PACKAGE_DIR / "_version.py"
    text = version_file.read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    if match is None:
        raise RuntimeError(f"Unable to parse __version__ from {version_file}")
    return match.group(1)


# -- Project information -------------------------------------------------------
project = "RactoGateway"
author = "Ved Prakash Pathak"
copyright = "2026, Ved Prakash Pathak"
version = _load_version()
release = version

# -- General configuration -----------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",  # NumPy / Google-style docstrings
    "sphinx.ext.intersphinx",
    "sphinx_autodoc_typehints",  # sphinx-autodoc-typehints>=2.0
    "myst_parser",  # myst-parser>=3.0  (.md source files)
]

# MyST options
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3  # auto-generate anchors for h1-h3 headings

# Mock all optional dependencies so autodoc doesn't fail when they aren't installed.
# Keep this list in sync with [project.optional-dependencies] in pyproject.toml.
autodoc_mock_imports = [
    # LLM providers
    "openai",
    "anthropic",
    "google",
    "google.genai",
    # RAG — file readers
    "pypdf",
    "docx",
    "openpyxl",
    "PIL",
    "nltk",
    # RAG — vector stores
    "chromadb",
    "faiss",
    "pinecone",
    "qdrant_client",
    "weaviate",
    "pymilvus",
    "psycopg2",
    "pgvector",
    # RAG — embeddings
    "voyageai",
    "numpy",
    # Performance / cache
    "tiktoken",
    # Redis infrastructure
    "redis",
    # Celery task queue
    "celery",
    "kombu",
    # Kafka event streaming
    "kafka",
    # Local-model inference providers
    "ollama",
    "huggingface_hub",
    # MCP (Model Context Protocol)
    "mcp",
    "starlette",
    "uvicorn",
    # Video Processor pipeline optional deps
    "cv2",
    "imagehash",
    "ffmpeg",
    "faster_whisper",
    "whisper",
    "skimage",
    "httpx",
    "yt_dlp",
    "groq",
    "deepgram",
    "transformers",
    "torch",
]

# autodoc options
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "inherited-members": False,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"
always_use_bars_union = True  # PEP 604 union style in docs
autoclass_content = "both"

# Napoleon settings — source files use NumPy-style docstrings
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False  # type shown inline, not in :rtype:

# Suppress known non-actionable warnings
suppress_warnings = [
    "py.duplicate",  # classes re-exported via kit __init__.py
    "sphinx_autodoc_typehints.forward_reference",  # JsonValue forward ref in engine.py
    "sphinx_autodoc_typehints.guarded_import",  # classmethod subscript in typehints
    "toc.not_included",  # keep standalone pages that are intentionally not in nav
    "docutils",  # tolerate third-party/generated docstring rst quirks
]

# intersphinx — link to upstream docs
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "pydantic": ("https://docs.pydantic.dev/latest", None),
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "_llms", "Thumbs.db", ".DS_Store"]

# -- Options for HTML output ---------------------------------------------------
html_theme = "sphinx_rtd_theme"  # sphinx-rtd-theme>=2.0
html_theme_options = {
    "navigation_depth": 4,
    "titles_only": False,
}
# llms-full.txt, agents.md and the per-page .md copies are generated at the end of
# the build by _write_llm_artifacts() below.
html_extra_path = ["llms.txt", "robots.txt"]

# -- Source suffix -------------------------------------------------------------
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}


def _protect_pydantic_models() -> None:
    """Keep autodoc from rewriting the annotations of pydantic's own classes.

    For every documented class, autodoc walks the class hierarchy and re-reads
    each base class's module source to add "type comment" annotations, assigning
    the result to ``cls.__annotations__``. For ``pydantic.main.BaseModel`` that
    adds ``__pydantic_extra__: 'Dict[str, Any] | None'`` (a string). Pydantic
    then evaluates that string in the namespace of every ``extra="allow"``
    model defined afterwards, where ``Dict`` does not exist, so the import
    fails. This hid the whole ``ractogateway.evaluation`` API reference.

    Marking pydantic's modules as already processed skips that rewrite. Our
    own modules are unaffected. If Sphinx renames the private set, this
    becomes a no-op and the build reports the import warning again.
    """
    import pydantic.main
    import pydantic.root_model

    try:
        from sphinx.ext.autodoc._dynamic import _type_comments
    except ImportError:  # older / newer Sphinx layout
        return
    processed = getattr(_type_comments, "_objects_with_type_comment_annotations", None)
    if processed is not None and hasattr(processed, "add"):  # a WeakSet in Sphinx 9
        processed.add(pydantic.main)
        processed.add(pydantic.root_model)


_protect_pydantic_models()


def _iter_package_modules() -> list[str]:
    modules: list[str] = []
    for py_file in sorted(PACKAGE_DIR.rglob("*.py")):
        rel = py_file.relative_to(PACKAGE_DIR)
        if py_file.name == "__init__.py":
            module_parts = ("ractogateway", *rel.parts[:-1])
        else:
            module_parts = ("ractogateway", *rel.with_suffix("").parts)
        modules.append(".".join(module_parts))
    return sorted(set(modules))


def _module_doc_stem(module: str) -> str:
    return module.replace(".", "_")


def _write_if_changed(path: Path, content: str) -> None:
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    path.write_text(content, encoding="utf-8")


def _generate_module_reference(_: _SphinxApp) -> None:
    GENERATED_MODULES_DIR.mkdir(parents=True, exist_ok=True)
    modules = _iter_package_modules()

    expected_files: set[str] = {"index.rst"}
    toctree_entries: list[str] = []

    for module in modules:
        stem = _module_doc_stem(module)
        expected_files.add(f"{stem}.rst")
        toctree_entries.append(f"   {stem}")

        title = module
        module_page = (
            f"{title}\n"
            f"{'=' * len(title)}\n\n"
            f".. automodule:: {module}\n"
            "   :members:\n"
            "   :undoc-members:\n"
            "   :show-inheritance:\n"
            "   :member-order: bysource\n"
            "   :no-index:\n"
        )
        _write_if_changed(GENERATED_MODULES_DIR / f"{stem}.rst", module_page)

    index_page = (
        "Complete Module Reference\n"
        "=========================\n\n"
        "This section is auto-generated from ``src/ractogateway`` and includes\n"
        "every package and module.\n\n"
        ".. toctree::\n"
        "   :maxdepth: 1\n\n" + "\n".join(toctree_entries) + "\n"
    )
    _write_if_changed(GENERATED_MODULES_DIR / "index.rst", index_page)

    for stale_file in GENERATED_MODULES_DIR.glob("*.rst"):
        if stale_file.name not in expected_files:
            stale_file.unlink()


def _skip_nonlocal_imported_members(
    app: _SphinxApp,
    what: str,
    name: str,
    obj: object,
    skip: bool,
    _options: object,
) -> bool | None:
    """Skip imported module members unless explicitly re-exported via ``__all__``.

    This prevents autodoc from rendering third-party helper docs (e.g. pydantic
    ``Field`` / validators), whose Markdown-style docstrings trigger docutils
    parse errors in our RST pipeline.
    """
    if skip or what != "module":
        return None

    module_name = getattr(getattr(app, "env", None), "temp_data", {}).get("autodoc:module")
    if not isinstance(module_name, str) or not module_name:
        return None

    module = sys.modules.get(module_name)
    if module is None:
        try:
            module = import_module(module_name)
        except Exception:
            return None

    exported = getattr(module, "__all__", None)
    if isinstance(exported, (list, tuple, set, frozenset)) and name in exported:
        return None

    obj_module = getattr(obj, "__module__", None)
    if isinstance(obj, type(sys)):
        obj_module = getattr(obj, "__name__", None)

    if isinstance(obj_module, str) and obj_module != module_name:
        return True
    return None


# -- LLM-readable artifacts ------------------------------------------------------
#
# At the end of an HTML build we write, into the output directory:
#   * <page>.md for every Markdown page (cleaned of Sphinx-only directives), so
#     tools can fetch e.g. /guide/bedrock.md next to /guide/bedrock.html;
#   * agents.md: the agent usage guide shipped in the package;
#   * llms-full.txt: header + agent guide + API summary + every page, in toctree
#     order. It is regenerated on every build, so it can't go stale.

DOCS_BASE_URL = "https://ractogateway.readthedocs.io/en/latest/"
LLMS_DIR = DOCS_DIR / "_llms"
AGENTS_FILE = PACKAGE_DIR / "AGENTS.md"

# Public classes summarised in llms-full.txt ("module", "attribute").
_API_SUMMARY: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "Prompting",
        [
            ("ractogateway", "RactoPrompt"),
            ("ractogateway", "RactoFile"),
        ],
    ),
    (
        "Developer kits",
        [
            ("ractogateway.openai_developer_kit", "OpenAIDeveloperKit"),
            ("ractogateway.anthropic_developer_kit", "AnthropicDeveloperKit"),
            ("ractogateway.google_developer_kit", "GoogleDeveloperKit"),
            ("ractogateway.bedrock_developer_kit", "BedrockDeveloperKit"),
            ("ractogateway.ollama_developer_kit", "OllamaDeveloperKit"),
            ("ractogateway.huggingface_developer_kit", "HuggingFaceDeveloperKit"),
        ],
    ),
    (
        "Requests and responses",
        [
            ("ractogateway.openai_developer_kit", "ChatConfig"),
            ("ractogateway.openai_developer_kit", "Message"),
            ("ractogateway.openai_developer_kit", "LLMResponse"),
            ("ractogateway.openai_developer_kit", "StreamChunk"),
            ("ractogateway.openai_developer_kit", "StreamDelta"),
            ("ractogateway.openai_developer_kit", "EmbeddingConfig"),
            ("ractogateway.openai_developer_kit", "EmbeddingResponse"),
            ("ractogateway.bedrock_developer_kit", "ImageGenerationConfig"),
            ("ractogateway.bedrock_developer_kit", "RerankConfig"),
        ],
    ),
    ("Tools", [("ractogateway", "ToolRegistry")]),
    (
        "MCP",
        [
            ("ractogateway.mcp", "RactoMCPServer"),
            ("ractogateway.mcp", "MCPServerSettings"),
            ("ractogateway.mcp", "MCPContext"),
            ("ractogateway.mcp", "MCPClientConfig"),
            ("ractogateway.mcp", "RactoMCPClient"),
            ("ractogateway.mcp", "MCPSession"),
            ("ractogateway.mcp", "MCPMultiClient"),
            ("ractogateway.mcp", "MCPAgent"),
        ],
    ),
    (
        "RAG",
        [
            ("ractogateway.rag", "RactoRAG"),
            ("ractogateway.rag", "RAGResponse"),
            ("ractogateway.rag.page_index", "PageIndexRAG"),
        ],
    ),
    (
        "Pipelines",
        [
            ("ractogateway.pipelines", "SQLAnalystPipeline"),
            ("ractogateway.pipelines", "ListClassifierPipeline"),
            ("ractogateway.pipelines", "AgentPipeline"),
            ("ractogateway.pipelines", "VideoProcessorPipeline"),
        ],
    ),
    (
        "Cost and performance",
        [
            ("ractogateway.cache", "ExactMatchCache"),
            ("ractogateway.cache", "SemanticCache"),
            ("ractogateway.routing", "CostAwareRouter"),
            ("ractogateway.routing", "RoutingTier"),
            ("ractogateway.truncation", "TokenTruncator"),
            ("ractogateway.truncation", "TruncationConfig"),
        ],
    ),
    (
        "Gateway: models, reliability, cost and guardrails",
        [
            ("ractogateway.factory", "get_kit"),
            ("ractogateway.factory", "chat"),
            ("ractogateway.resilience", "RetryPolicy"),
            ("ractogateway.fallback", "FallbackKit"),
            ("ractogateway.guardrails", "GuardedKit"),
            ("ractogateway.guardrails", "PIIRedactor"),
            ("ractogateway.guardrails", "PromptInjectionGuard"),
            ("ractogateway.budget", "SpendBudget"),
            ("ractogateway.pricing", "ModelPricing"),
            ("ractogateway.server", "GatewayServerConfig"),
            ("ractogateway.pipelines.agent", "make_agent_tool"),
            ("ractogateway.pipelines.agent", "FileCheckpointStore"),
        ],
    ),
]

_SENTINEL_RE = re.compile(r"<object object at 0x[0-9A-Fa-f]+>")
_DIRECTIVE_OPEN_RE = re.compile(r"^(?P<fence>`{3,}|:{3,})\{(?P<name>[\w-]+)\}\s*(?P<arg>.*)$")
_DOC_ROLE_RE = re.compile(r"(?<!`)\{(?:doc|ref)\}`(?:([^`<]+?)\s*<[^`>]+>|([^`]+))`")


def _first_doc_line(obj: object) -> str:
    doc = inspect.getdoc(obj) or ""
    return doc.strip().split("\n\n", 1)[0].replace("\n", " ").strip()


_QUOTED_ANNOTATION_RE = re.compile(r"(: |-> )'([^']*)'")


def _clean_signature(text: str) -> str:
    # String annotations (from __future__ import annotations) render as 'str'; unquote them.
    text = _QUOTED_ANNOTATION_RE.sub(lambda m: m.group(1) + m.group(2), text)
    return _SENTINEL_RE.sub("<unset>", text)


def _type_name(annotation: object) -> str:
    text = str(annotation)
    if "[" in text or "|" in text or text.startswith("typing."):
        text = re.sub(r"<class '([\w.]+)'>", r"\1", text)
    else:
        text = getattr(annotation, "__name__", None) or text
    return re.sub(r"\b(?:typing|pydantic\.main|ractogateway(?:\.\w+)*)\.", "", text)


def _summarise_class(module_name: str, attr: str) -> str | None:
    try:
        obj = getattr(import_module(module_name), attr)
    except Exception:  # optional dependency missing: leave it out
        return None
    lines = [f"### `{attr}`", "", f"`from {module_name} import {attr}`", ""]
    summary = _first_doc_line(obj)
    if summary:
        lines += [summary, ""]
    fields = getattr(obj, "model_fields", None)
    if isinstance(fields, dict) and fields:
        lines += ["Fields:", *_field_lines(fields), ""]
    else:
        try:
            sig = str(inspect.signature(obj.__init__)).replace("(self, ", "(", 1)
            lines += [f"Constructor: `{attr}{_clean_signature(sig)}`", ""]
        except (TypeError, ValueError):
            pass
    methods = _method_lines(obj)
    if methods:
        lines += ["Methods:", *methods, ""]
    return "\n".join(lines)


def _field_lines(fields: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for name, info in fields.items():
        type_name = _type_name(info.annotation)
        if info.is_required():
            default = "required"
        elif info.default_factory is not None:
            default = "default: factory"
        else:
            default = f"default: {info.default!r}"
        lines.append(f"- `{name}: {type_name}` ({default})")
    return lines


def _method_lines(obj: object) -> list[str]:
    lines: list[str] = []
    for name, member in sorted(vars(obj).items()):
        if name.startswith("_") or not callable(member) or isinstance(member, type):
            continue
        try:
            sig = str(inspect.signature(member)).replace("(self, ", "(", 1).replace("(self)", "()")
        except (TypeError, ValueError):
            continue
        desc = _first_doc_line(member)
        lines.append(f"- `{name}{_clean_signature(sig)}`" + (f": {desc}" if desc else ""))
    return lines


def _api_summary() -> str:
    parts = ["# API summary", "", "Generated from the installed code.", ""]
    for section, entries in _API_SUMMARY:
        rendered = [s for s in (_summarise_class(m, a) for m, a in entries) if s]
        if rendered:
            parts += [f"## {section}", "", *rendered]
    return "\n".join(parts)


def _resolve_include(source_dir: Path, arg: str, options: dict[str, str]) -> str:
    try:
        text = (source_dir / arg.strip()).resolve().read_text(encoding="utf-8")
    except OSError:
        return ""
    start = options.get("start-after", "").strip().strip('"')
    end = options.get("end-before", "").strip().strip('"')
    if start and start in text:
        text = text.split(start, 1)[1]
    if end and end in text:
        text = text.split(end, 1)[0]
    return text.strip()


def _clean_markdown(text: str, source_dir: Path) -> str:
    """Drop Sphinx-only directives and roles so the page reads as plain Markdown."""
    out: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        match = _DIRECTIVE_OPEN_RE.match(lines[i])
        if not match:
            out.append(lines[i])
            i += 1
            continue
        fence, name, arg = match["fence"], match["name"], match["arg"]
        body: list[str] = []
        i += 1
        while i < len(lines) and lines[i].strip() != fence:
            body.append(lines[i])
            i += 1
        i += 1  # closing fence
        options = {}
        while body and body[0].startswith(":"):
            key, _, value = body.pop(0)[1:].partition(":")
            options[key.strip()] = value.strip()
        if name == "include":
            out.append(_resolve_include(source_dir, arg, options))
        elif name in {"note", "tip", "warning", "important", "seealso", "admonition"}:
            out += [f"> **{name.title()}:**"] + [f"> {line}" for line in body]
        # toctree, eval-rst (autodoc) and other directives carry no prose: drop them
    cleaned = _DOC_ROLE_RE.sub(lambda m: (m.group(1) or m.group(2)).strip(), "\n".join(out))
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip() + "\n"


def _ordered_docnames(env: object) -> list[str]:
    includes: dict[str, list[str]] = getattr(env, "toctree_includes", {})
    root = getattr(getattr(env, "config", None), "root_doc", "index")
    order: list[str] = []
    seen: set[str] = set()

    def visit(doc: str) -> None:
        if doc in seen:
            return
        seen.add(doc)
        order.append(doc)
        for child in includes.get(doc, []):
            visit(child)

    visit(root)
    found = sorted(getattr(env, "found_docs", set()))
    order += [d for d in found if d not in seen]
    return order


def _write_llm_artifacts(app: _SphinxApp, exception: Exception | None) -> None:
    builder = getattr(app, "builder", None)
    if exception is not None or getattr(builder, "name", "") not in {"html", "dirhtml"}:
        return
    env = getattr(app, "env", None)
    outdir = Path(app.outdir)
    version = _load_version()

    pages: list[str] = []
    for docname in _ordered_docnames(env):
        if docname.startswith("api/modules"):
            continue
        source = DOCS_DIR / f"{docname}.md"
        if not source.is_file():
            continue
        cleaned = _clean_markdown(source.read_text(encoding="utf-8"), source.parent)
        target = outdir / f"{docname}.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(cleaned, encoding="utf-8")
        # API pages that are only autodoc stubs add nothing as plain text.
        if docname.startswith("api/") and len(cleaned) < 400:  # noqa: PLR2004
            continue
        pages.append(f"<!-- Source: {DOCS_BASE_URL}{docname}.html -->\n\n{cleaned}")

    agents = AGENTS_FILE.read_text(encoding="utf-8") if AGENTS_FILE.is_file() else ""
    if agents:
        (outdir / "agents.md").write_text(agents, encoding="utf-8")

    header = (LLMS_DIR / "llms-full-header.md").read_text(encoding="utf-8")
    sections = [header.replace("{version}", version), agents, _api_summary(), *pages]
    body = "\n\n---\n\n".join(s.strip() for s in sections if s.strip()) + "\n"
    (outdir / "llms-full.txt").write_text(body, encoding="utf-8")


def setup(app: _SphinxApp) -> None:
    app.connect("builder-inited", _generate_module_reference)
    app.connect("autodoc-skip-member", _skip_nonlocal_imported_members)
    app.connect("build-finished", _write_llm_artifacts)
