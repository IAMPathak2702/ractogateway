"""Synthetic golden-set generation from documents (Ragas TestsetGenerator-style).

Documents become *nodes* (chunks with keyphrases).  Keyphrase overlap links
nodes; scenarios are drawn per synthesizer:

* ``single_hop_specific`` (0.5) — one node + one keyphrase,
* ``multi_hop_abstract`` (0.25) — a cluster of nodes sharing a theme,
* ``multi_hop_specific`` (0.25) — two nodes joined by a bridging keyphrase.

With ``llm=`` the question / answer are written by an :class:`LLMJudge`; without
it a deterministic extractive fallback builds them from sentences, so a usable
:class:`GoldenDataset` is produced fully offline.  Every sample carries
``reference_contexts`` and ``reference_context_ids`` so retrieval metrics work
directly against the same chunk ids.
"""

from __future__ import annotations

import asyncio
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ractogateway.evaluation._dataset import GoldenDataset, GoldenSample
from ractogateway.evaluation._judge import LLMJudge
from ractogateway.evaluation._text import split_sentences, token_containment
from ractogateway.evaluation.ingestion._inputs import (
    ChunkRecord,
    DocRecord,
    coerce_chunks,
    coerce_documents,
)
from ractogateway.evaluation.ingestion._textlib import jaccard, keyphrases, tokens

DEFAULT_DISTRIBUTION: dict[str, float] = {
    "single_hop_specific": 0.5,
    "multi_hop_abstract": 0.25,
    "multi_hop_specific": 0.25,
}
QUERY_STYLES = ("perfect_grammar", "web_search_like", "poor_grammar", "misspelled")
QUERY_LENGTHS = ("short", "medium", "long")

_SENT_RE = re.compile(r"(?<=[.!?。！？।؟])\s+|(?<=[。！？])|\n{2,}")


@dataclass
class _Node:
    node_id: str
    doc_id: str | None
    text: str
    keyphrases: list[str]


@dataclass
class _Scenario:
    synthesizer: str
    nodes: list[_Node]
    keyphrase: str
    persona: str
    style: str
    length: str


_LLM_INSTRUCTIONS = """\
You create one test question for a retrieval-augmented QA system.
Persona asking: {persona}.
Synthesizer: {synth} — {synth_help}
Query style: {style}. Query length: {length}.
Focus term: {term}.
Rules: the question must be answerable ONLY from the given context(s); do not say
"according to the context"; the answer must be fully supported by the context(s) and written
in the language of the context.
First explain in "reason" which facts connect the question to the context, then write
"question" and "answer"."""

_SYNTH_HELP = {
    "single_hop_specific": "a specific factual question answered by the single context.",
    "multi_hop_abstract": "an abstract / comparative question that needs ALL contexts "
    "(themes, trends, differences).",
    "multi_hop_specific": "a specific question whose answer combines a fact from EACH "
    "context, linked by the focus term.",
}
_LLM_SPEC = '{"reason": "<short>", "question": "<question>", "answer": "<answer>"}'


def _validate_qa(data: Any) -> tuple[str, str]:
    if not isinstance(data, Mapping):
        raise ValueError("expected an object")
    q, a = str(data.get("question") or "").strip(), str(data.get("answer") or "").strip()
    if not q or not a:
        raise ValueError("question and answer are required")
    return q, a


def _split_passages(doc: DocRecord, max_chars: int) -> list[tuple[int, int]]:
    """Paragraph-aligned passages of at most *max_chars* characters (offsets)."""
    text = doc.text
    spans: list[tuple[int, int]] = []
    start = None
    last_end = 0
    for m in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", text):
        s, e = m.span()
        if start is None:
            start = s
        if e - start > max_chars and last_end > start:
            spans.append((start, last_end))
            start = s
        last_end = e
    if start is not None:
        spans.append((start, last_end))
    out: list[tuple[int, int]] = []
    for s, e in spans:
        while e - s > max_chars * 1.5:
            cut = text.rfind(" ", s, s + max_chars)
            cut = cut if cut > s else s + max_chars
            out.append((s, cut))
            s = cut
        out.append((s, e))
    return [(s, e) for s, e in out if text[s:e].strip()]


class SyntheticTestsetGenerator:
    """Build a :class:`GoldenDataset` from documents or chunks.

    Parameters
    ----------
    llm:
        Kit / callable / :class:`LLMJudge` used to write questions and answers.
        ``None`` = deterministic extractive fallback (offline).
    distribution:
        Synthesizer weights (default ``single_hop_specific`` 0.5,
        ``multi_hop_abstract`` 0.25, ``multi_hop_specific`` 0.25).
    personas:
        ``[(name, description), ...]``; a generic default is used when omitted.
    query_styles / query_lengths:
        Drawn uniformly per sample (stored in metadata).
    passage_chars:
        Passage size when splitting raw documents (ignored when chunks are given).
    filter_ungrounded:
        Drop LLM samples whose reference answer is not supported by the contexts
        (token containment < 0.5) — a cheap deterministic grounding filter.
    """

    def __init__(
        self,
        llm: Any = None,
        *,
        distribution: Mapping[str, float] | None = None,
        personas: Sequence[tuple[str, str]] | None = None,
        query_styles: Sequence[str] = QUERY_STYLES,
        query_lengths: Sequence[str] = QUERY_LENGTHS,
        passage_chars: int = 800,
        seed: int = 0,
        filter_ungrounded: bool = True,
        max_concurrency: int = 8,
    ) -> None:
        self.judge = None if llm is None else (llm if isinstance(llm, LLMJudge) else LLMJudge(llm))
        dist = dict(distribution or DEFAULT_DISTRIBUTION)
        unknown = set(dist) - set(DEFAULT_DISTRIBUTION)
        if unknown:
            raise ValueError(f"unknown synthesizer(s): {sorted(unknown)}")
        if sum(dist.values()) <= 0:
            raise ValueError("distribution weights must sum to > 0")
        self.distribution = dist
        self.personas = list(personas or [("curious_user", "a user looking up facts")])
        self.query_styles = list(query_styles)
        self.query_lengths = list(query_lengths)
        self.passage_chars = passage_chars
        self.seed = seed
        self.filter_ungrounded = filter_ungrounded
        self.max_concurrency = max_concurrency

    # ── nodes & scenarios ────────────────────────────────────────────────
    def _nodes(self, documents: Any, chunks: Any) -> list[_Node]:
        recs: list[ChunkRecord]
        if chunks is not None:
            recs = [c for c in coerce_chunks(chunks) if c.text.strip()]
        else:
            recs = []
            for d in coerce_documents(documents):
                for i, (s, e) in enumerate(_split_passages(d, self.passage_chars)):
                    recs.append(
                        ChunkRecord(
                            chunk_id=f"{d.doc_id}:{i}",
                            text=d.text[s:e],
                            doc_id=d.doc_id,
                            start=s,
                            end=e,
                        )
                    )
        df: Counter[str] = Counter()
        for r in recs:
            df.update(set(tokens(r.text)))
        return [
            _Node(r.chunk_id, r.doc_id, r.text, keyphrases(r.text, df, len(recs), top=8))
            for r in recs
        ]

    @staticmethod
    def _allocate(n: int, dist: Mapping[str, float]) -> dict[str, int]:
        total = sum(dist.values())
        raw = {k: n * v / total for k, v in dist.items()}
        out = {k: int(v) for k, v in raw.items()}
        rest = n - sum(out.values())
        for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[:rest]:
            out[k] += 1
        return out

    def _scenarios(self, nodes: list[_Node], size: int) -> list[_Scenario]:
        rng = random.Random(self.seed)
        by_kp: dict[str, list[_Node]] = defaultdict(list)
        for nd in nodes:
            for kp in nd.keyphrases:
                by_kp[kp].append(nd)
        shared = {kp: ns for kp, ns in by_kp.items() if len(ns) >= 2}
        counts = self._allocate(size, self.distribution)
        if not shared:  # multi-hop impossible: everything becomes single-hop
            counts = {"single_hop_specific": size}
        out: list[_Scenario] = []

        def extra() -> tuple[str, str, str]:
            persona = rng.choice(self.personas)[0]
            return persona, rng.choice(self.query_styles), rng.choice(self.query_lengths)

        usable = [nd for nd in nodes if nd.keyphrases]
        order = rng.sample(usable, len(usable)) if usable else []
        for i in range(counts.get("single_hop_specific", 0)):
            if not order:
                break
            nd = order[i % len(order)]
            kp = nd.keyphrases[(i // len(order)) % len(nd.keyphrases)]
            out.append(_Scenario("single_hop_specific", [nd], kp, *extra()))
        themes = sorted(shared, key=lambda k: (-len(shared[k]), k))
        for i in range(counts.get("multi_hop_abstract", 0)):
            if not themes:
                break
            kp = themes[i % len(themes)]
            members = shared[kp][:]
            rng.shuffle(members)
            out.append(_Scenario("multi_hop_abstract", members[:3], kp, *extra()))
        pairs: list[tuple[str, _Node, _Node]] = []
        for kp in themes:
            ns = shared[kp]
            for a in range(len(ns)):
                for b in range(a + 1, len(ns)):
                    if ns[a].node_id != ns[b].node_id:
                        pairs.append((kp, ns[a], ns[b]))
        pairs.sort(
            key=lambda p: (
                p[1].doc_id == p[2].doc_id,
                -jaccard(set(p[1].keyphrases), set(p[2].keyphrases)),
            )
        )
        for i in range(counts.get("multi_hop_specific", 0)):
            if not pairs:
                break
            kp, left, right = pairs[i % len(pairs)]
            out.append(_Scenario("multi_hop_specific", [left, right], kp, *extra()))
        return out

    # ── offline fallback ─────────────────────────────────────────────────
    @staticmethod
    def _sentence_with(text: str, term: str) -> str:
        sents = split_sentences(text) or [p for p in _SENT_RE.split(text) if p.strip()]
        for s in sents:
            if term in tokens(s):
                return s.strip()
        return (sents[0] if sents else text).strip()

    def _offline(self, sc: _Scenario) -> tuple[str, str]:
        kp = sc.keyphrase
        if sc.synthesizer == "single_hop_specific":
            nd = sc.nodes[0]
            sent = self._sentence_with(nd.text, kp)
            others = [k for k in keyphrases(sent, top=4) if k != kp][:2]
            ctx = f" in relation to {' and '.join(others)}" if others else ""
            return f"What is stated about {kp}{ctx}?", sent
        if sc.synthesizer == "multi_hop_specific":
            a, b = sc.nodes
            sa, sb = self._sentence_with(a.text, kp), self._sentence_with(b.text, kp)
            ka = next((k for k in a.keyphrases if k != kp), "")
            kb = next((k for k in b.keyphrases if k not in (kp, ka)), "")
            extra = f" with respect to {ka} and {kb}" if ka and kb else ""
            return f"How is {kp} described{extra}?", f"{sa} {sb}".strip()
        sents = [self._sentence_with(nd.text, kp) for nd in sc.nodes]
        return f"Summarise what the sources say about {kp}.", " ".join(sents)

    # ── sample assembly ──────────────────────────────────────────────────
    def _prompt(self, sc: _Scenario) -> str:
        persona = next((d for n, d in self.personas if n == sc.persona), sc.persona)
        payload = {f"Context {i + 1}": nd.text for i, nd in enumerate(sc.nodes)}
        return LLMJudge.build_prompt(
            _LLM_INSTRUCTIONS.format(
                persona=persona,
                synth=sc.synthesizer,
                synth_help=_SYNTH_HELP[sc.synthesizer],
                style=sc.style,
                length=sc.length,
                term=sc.keyphrase,
            ),
            payload,
            _LLM_SPEC,
        )

    def _sample(self, i: int, sc: _Scenario, qa: tuple[str, str], by: str) -> GoldenSample:
        q, a = qa
        return GoldenSample(
            id=f"synthetic-{i}",
            user_input=q,
            reference=a,
            reference_contexts=[nd.text for nd in sc.nodes],
            reference_context_ids=[nd.node_id for nd in sc.nodes],
            metadata={
                "synthesizer_name": sc.synthesizer,
                "persona_name": sc.persona,
                "query_style": sc.style,
                "query_length": sc.length,
                "keyphrase": sc.keyphrase,
                "source_doc_ids": sorted({nd.doc_id for nd in sc.nodes if nd.doc_id}),
                "generated_by": by,
            },
        )

    def _finalise(self, samples: list[GoldenSample], name: str) -> GoldenDataset:
        kept: list[GoldenSample] = []
        seen: list[set[str]] = []
        for s in samples:
            if (
                self.filter_ungrounded
                and s.metadata.get("generated_by") == "llm"
                and token_containment(s.reference or "", " ".join(s.reference_contexts or []))
                < 0.5
            ):
                continue
            qt = set(tokens(s.user_input or ""))
            if any(jaccard(qt, o) >= 0.9 for o in seen):
                continue
            seen.append(qt)
            kept.append(s)
        for i, s in enumerate(kept):
            s.id = f"synthetic-{i}"
        return GoldenDataset(name=name, samples=kept)

    def generate(
        self,
        documents: Any = None,
        *,
        testset_size: int = 10,
        chunks: Any = None,
        name: str = "synthetic",
    ) -> GoldenDataset:
        """Generate up to *testset_size* samples (fewer if the corpus is tiny)."""
        nodes = self._nodes(documents, chunks)
        scenarios = self._scenarios(nodes, testset_size)
        samples: list[GoldenSample] = []
        for i, sc in enumerate(scenarios):
            if self.judge is None:
                samples.append(self._sample(i, sc, self._offline(sc), "offline"))
            else:
                qa = self.judge.ask_json(self._prompt(sc), _validate_qa)
                samples.append(self._sample(i, sc, qa, "llm"))
        return self._finalise(samples, name)

    async def agenerate(
        self,
        documents: Any = None,
        *,
        testset_size: int = 10,
        chunks: Any = None,
        name: str = "synthetic",
    ) -> GoldenDataset:
        """Async :meth:`generate`; LLM calls run concurrently."""
        nodes = self._nodes(documents, chunks)
        scenarios = self._scenarios(nodes, testset_size)
        judge = self.judge
        if judge is None:
            samples = [
                self._sample(i, sc, self._offline(sc), "offline") for i, sc in enumerate(scenarios)
            ]
            return self._finalise(samples, name)
        sem = asyncio.Semaphore(max(1, self.max_concurrency))

        async def one(i: int, sc: _Scenario) -> GoldenSample:
            async with sem:
                qa = await judge.aask_json(self._prompt(sc), _validate_qa)
            return self._sample(i, sc, qa, "llm")

        out = await asyncio.gather(*(one(i, sc) for i, sc in enumerate(scenarios)))
        return self._finalise(list(out), name)
