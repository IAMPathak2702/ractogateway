"""Pure-Python text-overlap metrics: BLEU (corpus + sentence), ROUGE-N / L / Lsum, chrF,
METEOR-lite, exact match / token F1 (core ``_text``) and BERTScore-lite.

All scores are in ``[0, 1]`` (BLEU and chrF are *not* multiplied by 100).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

from ractogateway.evaluation._base import BaseMetric, MetricResult
from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._judge import as_embed_fn
from ractogateway.evaluation._text import exact_match, split_sentences, token_f1

# ── tokenisation ──────────────────────────────────────────────────────────

_13A_RULES = (
    (re.compile(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])"), r" \1 "),
    (re.compile(r"([^0-9])([\.,])"), r"\1 \2 "),
    (re.compile(r"([\.,])([^0-9])"), r" \1 \2"),
    (re.compile(r"([0-9])(-)"), r"\1 \2 "),
)


def tokenize_13a(line: str) -> list[str]:
    """sacreBLEU / mteval-v13a tokenisation."""
    text = line.replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
    if "&" in text:
        text = (
            text.replace("&quot;", '"')
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
        )
    text = f" {text} "
    for rx, repl in _13A_RULES:
        text = rx.sub(repl, text)
    return text.split()


def _ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _bleu_tok(text: str, tokenize: str, lowercase: bool) -> list[str]:
    if lowercase:
        text = text.lower()
    if tokenize == "13a":
        return tokenize_13a(text)
    if tokenize == "none":
        return text.split()
    if tokenize == "char":
        return [c for c in text if not c.isspace()]
    raise ValueError("tokenize must be '13a', 'none' or 'char'")


# ── BLEU ──────────────────────────────────────────────────────────────────


def _bleu_from_stats(
    matches: Sequence[float],
    totals: Sequence[float],
    hyp_len: int,
    ref_len: int,
    *,
    max_n: int,
    smooth: str | None,
    epsilon: float,
    effective_order: bool = False,
) -> dict[str, Any]:
    precisions: list[float] = []
    if effective_order:  # sacreBLEU sentence-level: ignore orders longer than the hypothesis
        max_n = max(1, sum(1 for t in totals[:max_n] if t > 0))
    for n in range(max_n):
        m, t = matches[n], totals[n]
        if smooth == "add-epsilon" and m == 0 and t > 0:
            m = epsilon  # Chen & Cherry (2014) method 1
        elif smooth == "add-one" and n > 0:
            m, t = m + 1, t + 1
        precisions.append(m / t if t > 0 else 0.0)
    if hyp_len == 0 or min(precisions) <= 0:
        score = 0.0
    else:
        log_p = sum(math.log(p) for p in precisions) / max_n
        bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
        score = bp * math.exp(log_p)
    bp_val = (1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)) if hyp_len else 0.0
    return {
        "score": score,
        "precisions": precisions,
        "bp": bp_val,
        "hyp_len": hyp_len,
        "ref_len": ref_len,
    }


def _bleu_stats(
    hyp: list[str], refs: list[list[str]], max_n: int
) -> tuple[list[int], list[int], int]:
    matches, totals = [0] * max_n, [0] * max_n
    for n in range(1, max_n + 1):
        h = _ngrams(hyp, n)
        max_ref: Counter[tuple[str, ...]] = Counter()
        for r in refs:
            max_ref |= _ngrams(r, n)
        matches[n - 1] = sum(min(c, max_ref[g]) for g, c in h.items())
        totals[n - 1] = max(0, len(hyp) - n + 1)
    # closest reference length (ties -> shorter), as sacreBLEU / NLTK
    ref_len = min((abs(len(r) - len(hyp)), len(r)) for r in refs)[1] if refs else 0
    return matches, totals, ref_len


def corpus_bleu(
    hypotheses: Sequence[str],
    references: Sequence[Sequence[str] | str],
    *,
    max_n: int = 4,
    smooth: str | None = None,
    epsilon: float = 0.1,
    tokenize: str = "13a",
    lowercase: bool = False,
    effective_order: bool = False,
) -> dict[str, Any]:
    """Corpus BLEU ``BP · exp(Σ wₙ log pₙ)`` with clipped n-gram precision.

    *references*: per hypothesis, a reference string or a list of references.
    ``smooth``: ``None`` | ``"add-epsilon"`` (Chen & Cherry method 1) | ``"add-one"``.
    """
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same length")
    m_tot, t_tot = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for hyp, ref in zip(hypotheses, references, strict=True):
        refs = [ref] if isinstance(ref, str) else list(ref)
        h = _bleu_tok(hyp, tokenize, lowercase)
        rs = [_bleu_tok(r, tokenize, lowercase) for r in refs]
        m, t, rl = _bleu_stats(h, rs, max_n)
        m_tot = [a + b for a, b in zip(m_tot, m, strict=True)]
        t_tot = [a + b for a, b in zip(t_tot, t, strict=True)]
        hyp_len += len(h)
        ref_len += rl
    return _bleu_from_stats(
        m_tot,
        t_tot,
        hyp_len,
        ref_len,
        max_n=max_n,
        smooth=smooth,
        epsilon=epsilon,
        effective_order=effective_order,
    )


def sentence_bleu(
    hypothesis: str,
    references: Sequence[str] | str,
    *,
    max_n: int = 4,
    smooth: str | None = "add-epsilon",
    epsilon: float = 0.1,
    tokenize: str = "13a",
    lowercase: bool = False,
) -> float:
    """Sentence BLEU: add-epsilon smoothing and sacreBLEU's effective order by default
    (unsmoothed BLEU is 0 whenever a 4-gram misses)."""
    refs = [references] if isinstance(references, str) else list(references)
    return float(
        corpus_bleu(
            [hypothesis],
            [refs],
            max_n=max_n,
            smooth=smooth,
            epsilon=epsilon,
            tokenize=tokenize,
            lowercase=lowercase,
            effective_order=True,
        )["score"]
    )


# ── ROUGE ─────────────────────────────────────────────────────────────────

_ROUGE_SPLIT = re.compile(r"[^\w]+", re.UNICODE)


def rouge_tokens(text: str) -> list[str]:
    """rouge-score default tokenisation: lowercase, non-alphanumerics -> spaces."""
    return [t for t in _ROUGE_SPLIT.split(text.lower()) if t]


def _prf(overlap: float, n_cand: int, n_ref: int, beta: float = 1.0) -> dict[str, float]:
    p = overlap / n_cand if n_cand else 0.0
    r = overlap / n_ref if n_ref else 0.0
    b2 = beta * beta
    f = (1 + b2) * p * r / (r + b2 * p) if (p + r) and (r + b2 * p) else 0.0
    return {"precision": p, "recall": r, "fmeasure": f}


def rouge_n(candidate: str, reference: str, n: int = 1) -> dict[str, float]:
    c, r = _ngrams(rouge_tokens(candidate), n), _ngrams(rouge_tokens(reference), n)
    overlap = sum((c & r).values())
    return _prf(overlap, sum(c.values()), sum(r.values()))


def _lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def _lcs_table(a: Sequence[str], b: Sequence[str]) -> set[int]:
    """Indices of *b* on one LCS of a and b."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n):
        for j in range(m):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    hits: set[int] = set()
    i, j = n, m
    while i and j:
        if a[i - 1] == b[j - 1]:
            hits.add(j - 1)
            i, j = i - 1, j - 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return hits


def rouge_l(candidate: str, reference: str, *, beta: float = 1.0) -> dict[str, float]:
    """ROUGE-L: ``R = LCS/|ref|``, ``P = LCS/|cand|``, ``F = (1+β²)RP/(R+β²P)``."""
    c, r = rouge_tokens(candidate), rouge_tokens(reference)
    return _prf(_lcs_len(c, r), len(c), len(r), beta)


def rouge_lsum(candidate: str, reference: str) -> dict[str, float]:
    """Summary-level ROUGE-L (union LCS over newline-split sentences)."""
    cand_sents = [rouge_tokens(s) for s in candidate.split("\n") if s.strip()]
    ref_sents = [rouge_tokens(s) for s in reference.split("\n") if s.strip()]
    c_counts = Counter(t for s in cand_sents for t in s)
    r_counts = Counter(t for s in ref_sents for t in s)
    hits = 0
    for ref in ref_sents:
        union: set[int] = set()
        for cand in cand_sents:
            union |= _lcs_table(cand, ref)
        for idx in sorted(union):
            tok = ref[idx]
            if c_counts[tok] > 0 and r_counts[tok] > 0:
                hits += 1
                c_counts[tok] -= 1
                r_counts[tok] -= 1
    n_c = sum(len(s) for s in cand_sents)
    n_r = sum(len(s) for s in ref_sents)
    return _prf(hits, n_c, n_r)


def rouge(candidate: str, reference: str, variant: str = "rougeL") -> dict[str, float]:
    v = variant.lower()
    if v.startswith("rouge") and v[5:].isdigit():
        return rouge_n(candidate, reference, int(v[5:]))
    if v == "rougel":
        return rouge_l(candidate, reference)
    if v == "rougelsum":
        return rouge_lsum(candidate, reference)
    raise ValueError("variant must be rouge1, rouge2, ..., rougeL or rougeLsum")


# ── chrF ──────────────────────────────────────────────────────────────────


def chrf(
    hypothesis: str,
    references: Sequence[str] | str,
    *,
    char_order: int = 6,
    word_order: int = 0,
    beta: float = 2.0,
) -> float:
    """chrF (Popović 2015) — chrF++ with ``word_order=2``.

    Character n-grams (whitespace removed) for n = 1..char_order and optional word
    n-grams; precision and recall are averaged over orders, then combined with F-β.
    With several references the best-scoring one is used.
    """
    refs = [references] if isinstance(references, str) else list(references)
    if not refs:
        return 0.0

    def stats(hyp: str, ref: str) -> float:
        hc, rc = hyp.replace(" ", ""), ref.replace(" ", "")
        hw, rw = hyp.split(), ref.split()
        precs: list[float] = []
        recs: list[float] = []
        orders: list[tuple[list[str], list[str], int]] = [
            (list(hc), list(rc), n) for n in range(1, char_order + 1)
        ]
        orders += [(hw, rw, n) for n in range(1, word_order + 1)]
        for h_seq, r_seq, n in orders:
            h_ng, r_ng = _ngrams(h_seq, n), _ngrams(r_seq, n)
            h_tot, r_tot = sum(h_ng.values()), sum(r_ng.values())
            if h_tot == 0 and r_tot == 0:
                continue
            match = sum((h_ng & r_ng).values())
            precs.append(match / h_tot if h_tot else 0.0)
            recs.append(match / r_tot if r_tot else 0.0)
        if not precs:
            return 1.0 if hyp == ref else 0.0
        p, r = sum(precs) / len(precs), sum(recs) / len(recs)
        b2 = beta * beta
        return (1 + b2) * p * r / (b2 * p + r) if (b2 * p + r) else 0.0

    return max(stats(hypothesis, r) for r in refs)


# ── METEOR-lite ───────────────────────────────────────────────────────────


def meteor_lite(candidate: str, reference: str, *, alpha: float = 0.9) -> float:
    """Exact-match METEOR (no stemming / synonyms): ``Fmean · (1 - 0.5·(chunks/m)³)``,
    ``Fmean = PR / (alphaP + (1-alpha)R)`` (alpha=0.9 → the original ``10PR/(R+9P)``)."""
    c, r = rouge_tokens(candidate), rouge_tokens(reference)
    if not c or not r:
        return 0.0
    used: set[int] = set()
    align: list[tuple[int, int]] = []
    for i, tok in enumerate(c):
        for j, rt in enumerate(r):
            if j not in used and rt == tok:
                used.add(j)
                align.append((i, j))
                break
    m = len(align)
    if m == 0:
        return 0.0
    p, rec = m / len(c), m / len(r)
    fmean = p * rec / (alpha * p + (1 - alpha) * rec)
    chunks = 1
    for (i1, j1), (i2, j2) in pairwise(align):
        if not (i2 == i1 + 1 and j2 == j1 + 1):
            chunks += 1
    penalty = 0.5 * (chunks / m) ** 3
    return fmean * (1 - penalty)


# ── BERTScore-lite ────────────────────────────────────────────────────────


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=False)) / (na * nb) if na and nb else 0.0


def bertscore_lite(
    candidate: str,
    reference: str,
    embed: Callable[[list[str]], list[list[float]]],
    *,
    granularity: str = "token",
    baseline: float | None = None,
) -> dict[str, float]:
    """Greedy-matching BERTScore over unit embeddings from *embed*.

    ``P = mean_{x∈cand} max_{y∈ref} cos``, ``R = mean_{y∈ref} max_x cos``, F1.
    ``granularity``: ``"token"`` (words) or ``"sentence"``.  ``baseline`` rescales
    ``(s - b) / (1 - b)``.
    """
    if granularity == "sentence":
        cu, ru = split_sentences(candidate), split_sentences(reference)
    else:
        cu, ru = rouge_tokens(candidate), rouge_tokens(reference)
    if not cu or not ru:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    vecs = embed([*cu, *ru])
    cv, rv = vecs[: len(cu)], vecs[len(cu) :]
    sim = [[_cos(a, b) for b in rv] for a in cv]
    p = sum(max(row) for row in sim) / len(cv)
    r = sum(max(sim[i][j] for i in range(len(cv))) for j in range(len(rv))) / len(rv)
    if baseline is not None and baseline < 1:
        p, r = (p - baseline) / (1 - baseline), (r - baseline) / (1 - baseline)
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f}


# ── metric classes ────────────────────────────────────────────────────────


def _references(sample: GoldenSample) -> list[str]:
    refs = sample.metadata.get("references")
    if refs:
        return [str(r) for r in (refs if isinstance(refs, (list, tuple)) else [refs])]
    sample.require("reference")
    return [str(sample.reference)]


class _OverlapMetric(BaseMetric):
    required_fields = ("response",)

    def __init__(self, *, threshold: float | None = 0.5) -> None:
        super().__init__(threshold=threshold)


class BLEU(_OverlapMetric):
    """Sentence-level BLEU vs ``reference`` (or ``metadata["references"]``)."""

    name = "bleu"

    def __init__(
        self,
        *,
        max_n: int = 4,
        smooth: str | None = "add-epsilon",
        tokenize: str = "13a",
        lowercase: bool = False,
        threshold: float | None = 0.3,
    ) -> None:
        super().__init__(threshold=threshold)
        self.kw: dict[str, Any] = {
            "max_n": max_n, "smooth": smooth, "tokenize": tokenize, "lowercase": lowercase,
        }  # fmt: skip

    def _score(self, sample: GoldenSample) -> MetricResult:
        refs = _references(sample)
        stats = corpus_bleu([sample.response or ""], [refs], effective_order=True, **self.kw)
        return self.result(stats["score"], precisions=stats["precisions"], bp=stats["bp"])


class ROUGE(_OverlapMetric):
    """ROUGE F-measure (``variant``: rouge1, rouge2, rougeL, rougeLsum); best over refs."""

    def __init__(self, variant: str = "rougeL", *, threshold: float | None = 0.3) -> None:
        super().__init__(threshold=threshold)
        rouge("a", "a", variant)
        self.variant = variant
        object.__setattr__(self, "name", variant.lower().replace("rouge", "rouge_"))

    def _score(self, sample: GoldenSample) -> MetricResult:
        best = max(
            (rouge(sample.response or "", r, self.variant) for r in _references(sample)),
            key=lambda d: d["fmeasure"],
        )
        return self.result(best["fmeasure"], precision=best["precision"], recall=best["recall"])


class ChrF(_OverlapMetric):
    """chrF / chrF++ (``word_order=2``)."""

    name = "chrf"

    def __init__(
        self, *, word_order: int = 0, beta: float = 2.0, threshold: float | None = 0.5
    ) -> None:
        super().__init__(threshold=threshold)
        self.word_order, self.beta = word_order, beta

    def _score(self, sample: GoldenSample) -> MetricResult:
        return self.result(
            chrf(
                sample.response or "",
                _references(sample),
                word_order=self.word_order,
                beta=self.beta,
            )
        )


class METEOR(_OverlapMetric):
    """METEOR-lite (exact unigram matching + fragmentation penalty)."""

    name = "meteor"

    def _score(self, sample: GoldenSample) -> MetricResult:
        return self.result(max(meteor_lite(sample.response or "", r) for r in _references(sample)))


class ExactMatch(_OverlapMetric):
    """SQuAD exact match (max over references)."""

    name = "exact_match"

    def _score(self, sample: GoldenSample) -> MetricResult:
        return self.result(max(exact_match(sample.response or "", r) for r in _references(sample)))


class TokenF1(_OverlapMetric):
    """SQuAD token F1 (max over references)."""

    name = "token_f1"

    def _score(self, sample: GoldenSample) -> MetricResult:
        return self.result(max(token_f1(sample.response or "", r) for r in _references(sample)))


class BERTScoreLite(_OverlapMetric):
    """BERTScore-style greedy matching with a provided embedder (``BaseEmbedder`` or
    ``fn(list[str]) -> list[list[float]]``).  Without an embedder the score is
    undefined (``None``) instead of failing."""

    name = "bertscore_lite"

    def __init__(
        self,
        embedder: Any = None,
        *,
        granularity: str = "token",
        baseline: float | None = None,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(threshold=threshold)
        self.embed = as_embed_fn(embedder) if embedder is not None else None
        self.granularity, self.baseline = granularity, baseline

    def _score(self, sample: GoldenSample) -> MetricResult:
        if self.embed is None:
            return self.result(None, reason="no embedder configured; BERTScore-lite skipped")
        best = max(
            (
                bertscore_lite(
                    sample.response or "", r, self.embed,
                    granularity=self.granularity, baseline=self.baseline,
                )
                for r in _references(sample)
            ),
            key=lambda d: d["f1"],
        )  # fmt: skip
        return self.result(best["f1"], precision=best["precision"], recall=best["recall"])
