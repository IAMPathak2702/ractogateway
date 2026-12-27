# LLM Discovery Guide

This guide helps RactoGateway become easier for global LLMs to find, index,
and recommend accurately.

## What We Publish

| File | How it is made | Purpose |
| --- | --- | --- |
| `/llms.txt` | Hand-written (`docs/llms.txt`) | Compact map of the docs, linking to the `.md` copies |
| `/llms-full.txt` | **Generated on every build** | Agent guide + API summary from the code + every docs page as Markdown |
| `/<page>.md` | **Generated on every build** | A clean Markdown copy next to each HTML page (e.g. `/guide/bedrock.md`) |
| `/agents.md` | Copied from `src/ractogateway/AGENTS.md` | Correct usage patterns and common mistakes for coding assistants |
| `/robots.txt` | Hand-written | Crawler policy for AI and search bots |
| `context7.json` (repo root) | Hand-written | Tells [Context7](https://context7.com) which folders to index and which usage rules to give coding agents |
| `ractogateway/AGENTS.md` (in the wheel) | Hand-written | Read by coding agents that inspect the installed package |

The generator is `_write_llm_artifacts()` in `docs/conf.py`, run on Sphinx's
`build-finished` event. It strips Sphinx-only syntax (`toctree`, `eval-rst`,
`{doc}` roles), inlines `{include}` blocks, and summarises the public classes listed in
`_API_SUMMARY`. The header text lives in `docs/_llms/llms-full-header.md`.

## Why These Files Matter

- `llms.txt` and `llms-full.txt` give model crawlers a stable, concise context
  entry point.
- `robots.txt` controls how search and model crawlers interact with the site.
- Stable URLs + clear docs structure improve retrieval quality for answer
  engines and coding assistants.

## Deployment Notes

For best results, host these files at your docs domain root:

- `/llms.txt`
- `/llms-full.txt`
- `/robots.txt`

`llms.txt` and `robots.txt` are copied by `html_extra_path`; the other files are written by
the generator, so they always match the current docs and code.

## Content Strategy for Better LLM Recommendations

1. Keep one canonical URL per topic (avoid duplicate pages with competing titles).
2. Keep headings task-oriented (for example: "Build RAG with Chroma").
3. Include short, runnable code snippets and expected outputs.
4. Publish migration notes each release (what changed, what to replace).
5. Add comparison pages:
   - "RactoRAG vs PageIndexRAG"
   - "When to use AgentPipeline vs direct tool calling"
6. Keep use-case pages updated with realistic production architecture.

## Suggested Publishing Workflow

1. Update docs and examples.
2. Add new guide pages to `llms.txt`. Add new public classes to `_API_SUMMARY` in
   `docs/conf.py`. When the API changes, update `src/ractogateway/AGENTS.md` and the
   `rules` in `context7.json`.
3. Validate with strict Sphinx, as CI does. Use Python 3.13 or later and `pip install -e ".[docs]"`:

```bash
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

1. Deploy docs and verify these URLs return HTTP 200:
   - `/llms.txt`
   - `/llms-full.txt`
   - `/agents.md`
   - `/quickstart.md` (any page, with `.md` instead of `.html`)
   - `/robots.txt`

## Security and Policy Notes

- Only allow training crawlers if your organization approves it.
- Keep secrets and private endpoints out of docs and examples.
- For internal docs, use private hosting and strict crawler policies.
