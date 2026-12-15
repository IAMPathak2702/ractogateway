"""Pure-Python text analysis used by the ingestion checks.

Script detection, a stop-word language guesser, script-aware gibberish
heuristics, mojibake detection with repair, token counting, and MinHash /
SimHash near-duplicate detection.  Optional backends (``tiktoken``,
``langdetect``, ``fasttext``, ``ftfy``) are imported lazily and never required.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

from ractogateway.ractosearch._text import iter_token_spans

# ── scripts ──────────────────────────────────────────────────────────────

_SCRIPT_RANGES: tuple[tuple[int, int, str], ...] = (
    (0x0041, 0x024F, "Latin"),
    (0x1E00, 0x1EFF, "Latin"),
    (0x0370, 0x03FF, "Greek"),
    (0x1F00, 0x1FFF, "Greek"),
    (0x0400, 0x052F, "Cyrillic"),
    (0x0530, 0x058F, "Armenian"),
    (0x0590, 0x05FF, "Hebrew"),
    (0x0600, 0x06FF, "Arabic"),
    (0x0750, 0x077F, "Arabic"),
    (0x08A0, 0x08FF, "Arabic"),
    (0xFB50, 0xFDFF, "Arabic"),
    (0xFE70, 0xFEFF, "Arabic"),
    (0x0900, 0x097F, "Devanagari"),
    (0x0980, 0x09FF, "Bengali"),
    (0x0A00, 0x0A7F, "Gurmukhi"),
    (0x0A80, 0x0AFF, "Gujarati"),
    (0x0B00, 0x0B7F, "Oriya"),
    (0x0B80, 0x0BFF, "Tamil"),
    (0x0C00, 0x0C7F, "Telugu"),
    (0x0C80, 0x0CFF, "Kannada"),
    (0x0D00, 0x0D7F, "Malayalam"),
    (0x0D80, 0x0DFF, "Sinhala"),
    (0x0E00, 0x0E7F, "Thai"),
    (0x0E80, 0x0EFF, "Lao"),
    (0x0F00, 0x0FFF, "Tibetan"),
    (0x1000, 0x109F, "Myanmar"),
    (0x10A0, 0x10FF, "Georgian"),
    (0x1100, 0x11FF, "Hangul"),
    (0x1200, 0x139F, "Ethiopic"),
    (0x1780, 0x17FF, "Khmer"),
    (0x3040, 0x309F, "Hiragana"),
    (0x30A0, 0x30FF, "Katakana"),
    (0x31F0, 0x31FF, "Katakana"),
    (0x3130, 0x318F, "Hangul"),
    (0x3400, 0x4DBF, "Han"),
    (0x4E00, 0x9FFF, "Han"),
    (0xAC00, 0xD7AF, "Hangul"),
    (0xF900, 0xFAFF, "Han"),
    (0xFF66, 0xFF9F, "Katakana"),
    (0x20000, 0x2FA1F, "Han"),
)

#: Scripts written without spaces between words (word-level heuristics skip them).
UNSEGMENTED_SCRIPTS = frozenset(
    {"Han", "Hiragana", "Katakana", "Thai", "Lao", "Khmer", "Myanmar", "Tibetan"}
)
#: Scripts whose words the vowel / consonant gibberish heuristic understands.
_ALPHABETIC = frozenset({"Latin", "Cyrillic", "Greek"})

_SCRIPT_LANG: dict[str, str] = {
    "Hiragana": "ja",
    "Katakana": "ja",
    "Hangul": "ko",
    "Han": "zh",
    "Arabic": "ar",
    "Hebrew": "he",
    "Devanagari": "hi",
    "Bengali": "bn",
    "Gurmukhi": "pa",
    "Gujarati": "gu",
    "Oriya": "or",
    "Tamil": "ta",
    "Telugu": "te",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Sinhala": "si",
    "Thai": "th",
    "Lao": "lo",
    "Tibetan": "bo",
    "Myanmar": "my",
    "Georgian": "ka",
    "Armenian": "hy",
    "Ethiopic": "am",
    "Khmer": "km",
    "Greek": "el",
}

#: Languages that share a script — a detected language matches a declared one
#: when both map to the same script family here.
_LANG_SCRIPT: dict[str, str] = {
    "ja": "Japanese",
    "zh": "Han",
    "ko": "Hangul",
    "ar": "Arabic",
    "fa": "Arabic",
    "ur": "Arabic",
    "ps": "Arabic",
    "he": "Hebrew",
    "yi": "Hebrew",
    "hi": "Devanagari",
    "mr": "Devanagari",
    "ne": "Devanagari",
    "sa": "Devanagari",
    "ru": "Cyrillic",
    "uk": "Cyrillic",
    "bg": "Cyrillic",
    "sr": "Cyrillic",
    "el": "Greek",
    "th": "Thai",
}


@lru_cache(maxsize=4096)
def _langdetect_error() -> type[Exception]:
    """``LangDetectException`` when langdetect is installed (else a never-raised type)."""
    try:
        module: Any = importlib.import_module("langdetect.lang_detect_exception")
    except ImportError:
        return _NeverRaisedError
    error: type[Exception] = module.LangDetectException
    return error


class _NeverRaisedError(Exception):
    """Placeholder exception type that nothing raises."""


def char_script(ch: str) -> str | None:
    """Script name of a letter (``None`` for digits, punctuation, marks, spaces)."""
    cp = ord(ch)
    if cp < 0x41:
        return None
    for lo, hi, name in _SCRIPT_RANGES:
        if lo <= cp <= hi:
            return name if unicodedata.category(ch).startswith("L") else None
    return "Other" if unicodedata.category(ch).startswith("L") else None


def script_profile(text: str) -> Counter[str]:
    """Count letters per script."""
    counts: Counter[str] = Counter()
    for ch in text:
        name = char_script(ch)
        if name is not None:
            counts[name] += 1
    return counts


def dominant_script(text: str) -> str | None:
    prof = script_profile(text)
    if not prof:
        return None
    # Japanese mixes Han with kana: any meaningful kana share means Japanese.
    kana = prof["Hiragana"] + prof["Katakana"]
    if kana and kana >= 0.1 * sum(prof.values()):
        return "Japanese"
    return prof.most_common(1)[0][0]


def is_unsegmented(text: str) -> bool:
    script = dominant_script(text)
    return script in UNSEGMENTED_SCRIPTS or script == "Japanese"


# ── language detection ───────────────────────────────────────────────────

_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        (
            "the",
            "of",
            "and",
            "to",
            "in",
            "is",
            "that",
            "for",
            "it",
            "was",
            "on",
            "with",
            "as",
            "are",
            "be",
            "by",
            "this",
            "have",
            "from",
            "or",
            "an",
            "not",
            "which",
            "at",
            "but",
            "were",
            "they",
            "has",
            "their",
        )
    ),
    "es": frozenset(
        (
            "de",
            "la",
            "que",
            "el",
            "en",
            "los",
            "del",
            "se",
            "las",
            "por",
            "un",
            "para",
            "con",
            "una",
            "su",
            "al",
            "lo",
            "como",
            "más",
            "pero",
            "sus",
            "es",
            "está",
            "muy",
        )
    ),
    "fr": frozenset(
        (
            "le",
            "la",
            "les",
            "des",
            "et",
            "est",
            "un",
            "une",
            "du",
            "que",
            "dans",
            "pour",
            "qui",
            "pas",
            "sur",
            "au",
            "avec",
            "ce",
            "il",
            "sont",
            "plus",
            "par",
            "nous",
        )
    ),
    "de": frozenset(
        (
            "der",
            "die",
            "und",
            "in",
            "den",
            "von",
            "zu",
            "das",
            "mit",
            "sich",
            "des",
            "auf",
            "für",
            "ist",
            "im",
            "dem",
            "nicht",
            "ein",
            "eine",
            "als",
            "auch",
            "es",
            "an",
            "werden",
        )
    ),
    "it": frozenset(
        (
            "di",
            "che",
            "il",
            "la",
            "per",
            "un",
            "in",
            "del",
            "della",
            "non",
            "sono",
            "una",
            "le",
            "gli",
            "con",
            "si",
            "da",
            "al",
            "dei",
            "nel",
            "anche",
            "come",
            "più",
        )
    ),
    "pt": frozenset(
        (
            "de",
            "que",
            "o",
            "a",
            "do",
            "da",
            "em",
            "os",
            "um",
            "para",
            "com",
            "não",
            "uma",
            "no",
            "na",
            "por",
            "as",
            "dos",
            "mais",
            "se",
            "como",
            "foi",
            "ao",
            "das",
        )
    ),
    "nl": frozenset(
        (
            "de",
            "het",
            "een",
            "en",
            "van",
            "in",
            "is",
            "dat",
            "op",
            "te",
            "zijn",
            "voor",
            "met",
            "niet",
            "aan",
            "er",
            "die",
            "ook",
            "als",
            "bij",
            "worden",
            "door",
        )
    ),
    "id": frozenset(
        (
            "yang",
            "dan",
            "di",
            "ini",
            "itu",
            "dengan",
            "untuk",
            "dari",
            "dalam",
            "tidak",
            "akan",
            "pada",
            "adalah",
            "ke",
            "juga",
            "atau",
            "oleh",
        )
    ),
    "tr": frozenset(
        (
            "ve",
            "bir",
            "bu",
            "da",
            "de",
            "için",
            "ile",
            "çok",
            "olarak",
            "daha",
            "gibi",
            "olan",
            "ama",
            "en",
            "kadar",
            "sonra",
        )
    ),
}

LanguageDetector = Callable[[str], Any]


def _builtin_language(text: str) -> tuple[str | None, float]:
    script = dominant_script(text)
    if script is None:
        return None, 0.0
    if script == "Japanese":
        return "ja", 0.95
    if script == "Cyrillic":
        # Ukrainian letters distinguish uk from ru; default ru
        return ("uk", 0.85) if re.search(r"[іїєґІЇЄҐ]", text) else ("ru", 0.8)
    if script == "Arabic":
        if re.search(r"[پچژگ]", text):
            return "fa", 0.7
        return "ar", 0.85
    if script != "Latin":
        lang = _SCRIPT_LANG.get(script)
        return (lang, 0.95) if lang else (None, 0.0)
    words = [w.lower() for w in re.findall(r"[^\W\d_]+", text)]
    if len(words) < 5:
        return None, 0.0
    hits = {lang: sum(1 for w in words if w in sw) for lang, sw in _STOPWORDS.items()}
    ranked = sorted(hits.items(), key=lambda kv: kv[1], reverse=True)
    best, n_best = ranked[0]
    if n_best == 0:
        return None, 0.0
    second = ranked[1][1]
    # confidence: margin over the runner-up, damped when stop words are sparse
    margin = 1.0 - second / (2.0 * n_best)
    density = min(1.0, n_best / max(3.0, 0.15 * len(words)))
    return best, round(margin * (0.5 + 0.5 * density), 4)


def detect_language(
    text: str, backend: str | LanguageDetector = "auto", *, fasttext_model: Any = None
) -> tuple[str | None, float]:
    """Return ``(iso639-1 code | None, confidence)``.

    ``backend``: ``"builtin"`` (script + stop-word profiles, zero dependencies),
    ``"langdetect"``, ``"fasttext"`` (needs *fasttext_model*: a loaded model or a
    path to ``lid.176.bin``), ``"auto"`` (langdetect when installed, else builtin)
    or a callable returning a code, ``(code, confidence)`` or a langdetect-style list.
    """
    if not text.strip():
        return None, 0.0
    if callable(backend):
        return _normalise_detection(backend(text))
    if backend in ("auto", "langdetect"):
        try:
            module: Any = importlib.import_module("langdetect")
            module.DetectorFactory.seed = 0
            res = module.detect_langs(text)
            if res:
                return _normalise_detection(res)
        except ImportError:
            if backend == "langdetect":
                raise ImportError(
                    "langdetect is not installed. Install it with: pip install langdetect"
                ) from None
        except (ValueError, _langdetect_error()):  # no features in the text
            return _builtin_language(text)
    if backend == "fasttext":
        model = _fasttext_model(fasttext_model)
        labels, probs = model.predict(text.replace("\n", " "), k=1)
        code = str(labels[0]).replace("__label__", "") if labels else None
        return code, float(probs[0]) if len(probs) else 0.0
    return _builtin_language(text)


def _fasttext_model(model: Any) -> Any:
    if model is not None and not isinstance(model, str):
        return model
    if model is None:
        raise ValueError("backend='fasttext' needs fasttext_model= (model object or lid.176 path)")
    try:
        fasttext: Any = importlib.import_module("fasttext")
    except ImportError:
        raise ImportError(
            "fasttext is not installed. Install it with: pip install fasttext"
        ) from None
    return fasttext.load_model(model)


def _normalise_detection(res: Any) -> tuple[str | None, float]:
    if res is None:
        return None, 0.0
    if isinstance(res, str):
        return res, 1.0
    if isinstance(res, tuple) and len(res) == 2:
        return (None if res[0] is None else str(res[0])), float(res[1])
    if isinstance(res, list) and res:
        top = res[0]
        lang, prob = getattr(top, "lang", None), getattr(top, "prob", None)
        if lang is not None:
            return str(lang), float(prob or 0.0)
        return _normalise_detection(top)
    return None, 0.0


def language_matches(a: str, b: str) -> bool:
    """Do two language codes denote the same language (``en-US`` == ``en``)?"""
    pa = a.lower().replace("_", "-").split("-")[0]
    pb = b.lower().replace("_", "-").split("-")[0]
    if pa == pb:
        return True
    # zh vs ja is a real mismatch; cmn / zh aliases
    aliases = {"cmn": "zh", "iw": "he", "in": "id", "jw": "jv"}
    return aliases.get(pa, pa) == aliases.get(pb, pb)


# ── tokens ───────────────────────────────────────────────────────────────


def tokens(text: str) -> list[str]:
    """Multilingual normalised tokens (CJK / Thai as character bigrams)."""
    return [tok for _, _, tok in iter_token_spans(text)]


def token_spans(text: str) -> list[tuple[int, int, str]]:
    return iter_token_spans(text)


@lru_cache(maxsize=1)
def _tiktoken_encoder() -> Any:
    module: Any = importlib.import_module("tiktoken")
    return module.get_encoding("cl100k_base")


TokenCounter = Callable[[str], int]


def approx_tokens(text: str) -> int:
    """``len // 4`` for alphabetic text; one token per CJK / kana character."""
    if not text:
        return 0
    wide = sum(1 for ch in text if char_script(ch) in UNSEGMENTED_SCRIPTS)
    return (len(text) - wide + 3) // 4 + wide


def make_token_counter(spec: str | TokenCounter = "auto") -> TokenCounter:
    """``"approx"``, ``"tiktoken"``, ``"auto"`` (tiktoken when usable) or a callable."""
    if callable(spec):
        return spec
    if spec == "approx":
        return approx_tokens
    try:
        enc = _tiktoken_encoder()
    except (ImportError, OSError, ValueError):  # missing, or BPE download failed
        if spec == "tiktoken":
            raise ImportError(
                "tiktoken is not installed or cannot load cl100k_base. "
                "Install it with: pip install tiktoken"
            ) from None
        return approx_tokens

    def count(text: str) -> int:
        return len(enc.encode(text, disallowed_special=()))

    return count


# ── encoding / mojibake ──────────────────────────────────────────────────


def _cp1252_byte(ch: str) -> int | None:
    try:
        b = ch.encode("cp1252")
    except UnicodeEncodeError:
        return ord(ch) if ord(ch) < 256 else None
    return b[0] if len(b) == 1 else None


_CONT_CHARS = "".join(
    ch
    for ch in (chr(i) for i in range(0x80, 0x2200))
    if (b := _cp1252_byte(ch)) is not None and 0x80 <= b <= 0xBF
)
_CONT = f"[{re.escape(_CONT_CHARS)}]"
_MOJIBAKE_RE = re.compile(f"(?:[Â-ß]{_CONT}|[à-ï]{_CONT}{{2}}|[ð-ô]{_CONT}{{3}})+")


def find_mojibake(text: str) -> list[tuple[int, int, str, str]]:
    """``(start, end, garbled, repaired)`` for every UTF-8-read-as-cp1252 run.

    A candidate run is only reported when re-encoding it as cp1252 bytes decodes
    as valid UTF-8, which removes false positives on legitimate accented text.
    """
    out: list[tuple[int, int, str, str]] = []
    for m in _MOJIBAKE_RE.finditer(text):
        raw = bytes(b for ch in m.group() if (b := _cp1252_byte(ch)) is not None)
        if len(raw) != len(m.group()):
            continue
        try:
            fixed = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        out.append((m.start(), m.end(), m.group(), fixed))
    return out


def ftfy_badness(text: str) -> float | None:
    """``ftfy.badness.badness`` when ftfy is installed, else ``None``."""
    try:
        badness: Any = importlib.import_module("ftfy.badness")
    except ImportError:
        return None
    fn = getattr(badness, "badness", None)
    return float(fn(text)) if callable(fn) else None


_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_ZERO_WIDTH_RE = re.compile("[\u200b⁠­﻿]")


def control_chars(text: str) -> list[int]:
    """Offsets of C0/C1 control characters except ``\\t \\n \\r`` and form feed."""
    return [m.start() for m in _CONTROL_RE.finditer(text) if text[m.start()] != "\f"]


def private_use_count(text: str) -> int:
    return sum(1 for ch in text if unicodedata.category(ch) == "Co")


def zero_width_count(text: str) -> int:
    return len(_ZERO_WIDTH_RE.findall(text))


# ── gibberish / OCR-noise heuristics ─────────────────────────────────────

_VOWELS = frozenset(
    "aeiouyàáâãäåæèéêëìíîïòóôõöøùúûüýÿœāēīōūăąęěėįıłńőűųаеёиоуыэюяіїєαεηιουωάέήίόύώ"
)
_JUNK_CHARS = frozenset("~^|¦§¤¬¨`¯¸©®°±¶·•■□▪▫◆◇○●◊¿¡«»‹›†‡")
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_URLISH_RE = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+")


def _plausible_alpha_word(word: str) -> bool:
    w = word.lower()
    if len(w) > 25:
        return False
    if len(w) <= 3:
        return True
    letters = [c for c in w if c.isalpha()]
    if not letters:
        return True
    if not any(c in _VOWELS for c in letters):
        return False
    vowel_ratio = sum(1 for c in letters if c in _VOWELS) / len(letters)
    if vowel_ratio < 0.12 or vowel_ratio > 0.9:
        return False
    if re.search(r"(.)\1\1\1", w):
        return False
    run = longest = 0
    for c in letters:
        run = 0 if c in _VOWELS else run + 1
        longest = max(longest, run)
    if longest >= 6:
        return False
    # aLtErNaTiNg case inside a word is an OCR artefact
    inner = word[1:]
    return not (sum(1 for c in inner if c.isupper()) >= 2 and any(c.islower() for c in inner))


def word_quality(text: str, vocabulary: frozenset[str] | None = None) -> dict[str, Any]:
    """Script-aware text-plausibility statistics.

    * alphabetic scripts (Latin, Cyrillic, Greek): share of *plausible* words
      (vowels present, no 6+ consonant runs, no 4x repeated letters, no mixed
      case), or the share of words in *vocabulary* when one is given;
    * other scripts (CJK, Thai, Devanagari, Arabic, ...): the word heuristic is
      not applied — only junk-symbol density and orphan combining marks count,
      so correct Hindi / Thai / Chinese text is never called gibberish.
    """
    clean = _URLISH_RE.sub(" ", text)
    words = _WORD_RE.findall(clean)
    alpha_words = [
        w for w in words if (_s := dominant_script(w)) in _ALPHABETIC and not w.isdigit()
    ]
    plausible = sum(1 for w in alpha_words if _plausible_alpha_word(w))
    in_vocab = (
        sum(1 for w in alpha_words if w.lower() in vocabulary) if vocabulary is not None else None
    )
    non_space = [ch for ch in text if not ch.isspace()]
    junk = sum(1 for ch in non_space if ch in _JUNK_CHARS)
    orphan_marks = 0
    prev = " "
    for ch in text:
        if unicodedata.category(ch).startswith("M") and not (
            unicodedata.category(prev)[0] in "LM" or prev == "‍"
        ):
            orphan_marks += 1
        prev = ch
    single_letters = sum(1 for w in alpha_words if len(w) == 1 and w.lower() not in "aio")
    return {
        "alpha_words": len(alpha_words),
        "plausible_ratio": plausible / len(alpha_words) if alpha_words else None,
        "vocabulary_ratio": (
            in_vocab / len(alpha_words) if in_vocab is not None and alpha_words else None
        ),
        "junk_ratio": junk / len(non_space) if non_space else 0.0,
        "orphan_marks": orphan_marks,
        "single_letter_ratio": single_letters / len(alpha_words) if alpha_words else 0.0,
        "script": dominant_script(text),
    }


# ── sentence boundaries ──────────────────────────────────────────────────

#: Sentence-final punctuation in many scripts (Latin, CJK, Devanagari danda,
#: Arabic / Urdu, Armenian, Ethiopic, Myanmar, Tibetan, Thai paiyannoi).
SENTENCE_ENDERS = frozenset(".!?…。！？．｡।॥؟۔؛።፧፨։။།;:")
_CLOSERS = frozenset("\"'”’»)]}）】」』〉》›")


def ends_sentence(text: str) -> bool:
    t = text.rstrip(" \t")
    if not t:
        return True
    if t.endswith("\n"):
        return True
    t = t.rstrip()
    while t and t[-1] in _CLOSERS:
        t = t[:-1]
    if not t:
        return True
    return t[-1] in SENTENCE_ENDERS


def starts_sentence(text: str) -> bool:
    t = text.lstrip(" \t")
    if not t or t[0] == "\n":
        return True
    ch = t.lstrip()[0] if t.strip() else ""
    if not ch:
        return True
    if ch.isdigit() or ch in "#-*•([{\"'“‘«>|":
        return True
    if ch.isalpha():
        if ch.lower() == ch.upper():  # caseless script (CJK, Arabic, Devanagari, ...)
            return True
        return ch.isupper()
    return True


def is_word_char(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat[0] in "LMN" or ch == "_"


def is_mark(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M") or ch in "‌‍"


# ── normalisation / hashing ──────────────────────────────────────────────


def normalise_for_hash(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())


def content_hash(text: str) -> str:
    return hashlib.sha256(normalise_for_hash(text).encode("utf-8")).hexdigest()


def _h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def shingles(text: str, k: int = 5) -> set[str]:
    """Word *k*-shingles (CJK/Thai bigram tokens count as words)."""
    toks = tokens(text)
    if not toks:
        return set()
    if len(toks) <= k:
        return {" ".join(toks)}
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


_MERSENNE = (1 << 61) - 1
_MAX64 = (1 << 64) - 1


class MinHasher:
    """MinHash signatures with *num_perm* universal hash permutations."""

    def __init__(self, num_perm: int = 64, seed: int = 1) -> None:
        rng = random.Random(seed)
        self.num_perm = num_perm
        self._params = [
            (rng.randrange(1, _MERSENNE), rng.randrange(0, _MERSENNE)) for _ in range(num_perm)
        ]

    def signature(self, items: set[str]) -> tuple[int, ...]:
        if not items:
            return tuple([_MAX64] * self.num_perm)
        hashes = [_h64(s) for s in items]
        return tuple(min((a * h + b) % _MERSENNE for h in hashes) for a, b in self._params)


def simhash(text: str, bits: int = 64) -> int:
    """Charikar SimHash over word tokens (weights = term frequency)."""
    weights = [0] * bits
    for tok, tf in Counter(tokens(text)).items():
        h = _h64(tok)
        for i in range(bits):
            weights[i] += tf if (h >> i) & 1 else -tf
    return sum(1 << i for i, w in enumerate(weights) if w > 0)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def near_duplicate_pairs(
    texts: Sequence[str],
    *,
    threshold: float = 0.8,
    method: str = "minhash",
    shingle_size: int = 5,
    num_perm: int = 64,
    bands: int = 16,
    max_hamming: int = 3,
) -> list[tuple[int, int, float]]:
    """Near-duplicate index pairs ``(i, j, similarity)`` with ``i < j``.

    ``method="minhash"``: LSH over MinHash signatures finds candidates, which
    are then verified with the *exact* shingle Jaccard (no false positives).
    ``method="simhash"``: 64-bit SimHash, Hamming distance <= *max_hamming*
    (pigeonhole bucketing on 4 x 16-bit blocks); similarity = 1 - d / 64.
    Exact duplicates are included (similarity 1.0).
    """
    n = len(texts)
    pairs: list[tuple[int, int, float]] = []
    if n < 2:
        return pairs
    if method == "simhash":
        sigs = [simhash(t) for t in texts]
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i, s in enumerate(sigs):
            for blk in range(4):
                buckets[(blk, (s >> (16 * blk)) & 0xFFFF)].append(i)
        seen: set[tuple[int, int]] = set()
        for members in buckets.values():
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    i, j = members[x], members[y]
                    if (i, j) in seen:
                        continue
                    seen.add((i, j))
                    d = hamming(sigs[i], sigs[j])
                    if d <= max_hamming and tokens(texts[i]) and tokens(texts[j]):
                        pairs.append((i, j, 1.0 - d / 64))
        return sorted(pairs)
    sets = [shingles(t, shingle_size) for t in texts]
    hasher = MinHasher(num_perm=num_perm)
    sigs_m = [hasher.signature(s) for s in sets]
    rows = max(1, num_perm // bands)
    cand: set[tuple[int, int]] = set()
    for b in range(bands):
        table: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for i, sig in enumerate(sigs_m):
            if not sets[i]:
                continue
            table[sig[b * rows : (b + 1) * rows]].append(i)
        for members in table.values():
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    cand.add((members[x], members[y]))
    for i, j in sorted(cand):
        sim = jaccard(sets[i], sets[j])
        if sim >= threshold:
            pairs.append((i, j, sim))
    return pairs


# ── misc ─────────────────────────────────────────────────────────────────


def percentile(sorted_values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile of an already-sorted sequence."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


def preview(text: str, limit: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def keyphrases(
    text: str, doc_freq: Counter[str] | None = None, n_docs: int = 1, top: int = 6
) -> list[str]:
    """Top TF-IDF tokens of *text* (stop words and 1-char Latin tokens removed)."""
    stop = frozenset().union(*_STOPWORDS.values())
    tf = Counter(
        t
        for t in tokens(text)
        if t not in stop and not t.isdigit() and (len(t) > 2 or is_unsegmented(t))
    )
    if not tf:
        tf = Counter(tokens(text))
    if doc_freq is None:
        return [t for t, _ in tf.most_common(top)]

    def weight(item: tuple[str, int]) -> float:
        tok, freq = item
        return freq * math.log((1 + n_docs) / (1 + doc_freq.get(tok, 0))) + 1e-9 * len(tok)

    return [t for t, _ in sorted(tf.items(), key=weight, reverse=True)[:top]]
