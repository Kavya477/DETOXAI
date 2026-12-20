import re
import time
from rapidfuzz import fuzz
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

# 5-language toxic lexicon (expand with your own dataset/CSV for evaluation)
TOXIC_LEXICON = {
    "en": {
        "stupid": "unhelpful",
        "idiot": "mistaken person",
        "dumb": "unclear",
        "hate": "strongly dislike",
        "trash": "poor quality",
        "useless": "ineffective",
        "shut up": "please pause for a moment",
        "loser": "struggling person",
        "terrible": "needs improvement",
        "worst": "least effective",
    },
    "hi": {
        "bakwas": "unconvincing",
        "bewakoof": "confused",
        "ghatiya": "subpar",
        "pagal": "overwhelmed",
        "nafrat": "disagreement",
    },
    "te": {
        "chetha": "low quality",
        "verri": "confused",
        "panikimalina": "ineffective",
        "donga": "untrustworthy",
        "asahyam": "frustrating",
    },
    "es": {
        "estupido": "equivocado",
        "idiota": "persona confundida",
        "basura": "de baja calidad",
        "odio": "desacuerdo",
        "inutil": "poco efectivo",
    },
    "fr": {
        "stupide": "mal avise",
        "idiot": "personne confuse",
        "nul": "a ameliorer",
        "haine": "fort desaccord",
        "inutile": "peu efficace",
    },
}

LANGUAGE_LABELS = {
    "en": "English",
    "hi": "Hindi (Romanized)",
    "te": "Telugu (Romanized)",
    "es": "Spanish",
    "fr": "French",
}

TONE_WRAPPERS = {
    "polite": ("Could we please reconsider this? ", " Thank you for understanding."),
    "neutral": ("", ""),
    "casual": ("Hey, just my take— ", " All good though!"),
    "professional": ("For constructive clarity, ", " Let us align on next steps."),
    "empathetic": ("I understand this feels frustrating, and ", " I appreciate your patience."),
}

LEET_MAP = str.maketrans({
    "@": "a", "4": "a",
    "8": "b",
    "3": "e",
    "1": "i", "!": "i",
    "0": "o",
    "$": "s", "5": "s",
    "7": "t",
    "2": "z",
})


def stage1_leetspeak(text: str) -> str:
    return text.lower().translate(LEET_MAP)


def stage2_punctuation_recovery(text: str) -> str:
    # Collapse obfuscated single-letter spacing or dot/dash splitting (e.g., "s.t.u.p.i.d" -> "stupid")
    cleaned = re.sub(r"(?<=\w)[\.\-\_\*]+(?=\w)", "", text)
    # Collapse excessive repeated characters (e.g., "stuuuupid" -> "stupid")
    cleaned = re.sub(r"(.)\1{2,}", r"\1\1", cleaned)
    # Keep alphanumeric and spaces
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def stage3_stemming(tokens: list[str]) -> list[str]:
    return [stemmer.stem(tok) for tok in tokens]


def stage4_fuzzy_detect(tokens: list[str], language: str, threshold: int = 80):
    lexicon = TOXIC_LEXICON.get(language, TOXIC_LEXICON["en"])
    flagged = []

    for tok in tokens:
        tok_stem = stemmer.stem(tok)
        best_match = None
        best_score = 0

        for bad_word, replacement in lexicon.items():
            bad_stem = stemmer.stem(bad_word)
            score = max(
                fuzz.ratio(tok, bad_word),
                fuzz.ratio(tok_stem, bad_stem),
            )
            if score >= threshold and score > best_score:
                best_score = score
                best_match = (bad_word, replacement, score)

        if best_match:
            flagged.append({
                "original_token": tok,
                "matched_term": best_match[0],
                "replacement": best_match[1],
                "similarity": round(best_match[2], 1),
            })

    return flagged


def estimate_semantic_preservation(original: str, detoxified: str, num_replaced: int) -> float:
    orig_words = set(re.findall(r"\w+", original.lower()))
    detox_words = set(re.findall(r"\w+", detoxified.lower()))
    if not orig_words:
        return 100.0
    overlap = len(orig_words & detox_words) / len(orig_words)
    # Blend token overlap with penalty for heavy rewrites
    score = max(0.0, min(1.0, 0.7 * overlap + 0.3 * (1 - min(num_replaced / max(len(orig_words), 1), 1.0))))
    return round(score * 100, 1)


def run_detoxiai_pipeline(text: str, language: str = "en", tone_style: str = "polite") -> dict:
    start_time = time.perf_counter()

    # Stage 1: Leetspeak normalization
    s1 = stage1_leetspeak(text)
    # Stage 2: Punctuation recovery
    s2 = stage2_punctuation_recovery(s1)
    tokens = s2.split()
    # Stage 3: Stemming
    stemmed_tokens = stage3_stemming(tokens)
    # Stage 4: Fuzzy matching
    flagged = stage4_fuzzy_detect(tokens, language)

    # Detoxification replacement
    replacement_map = {item["original_token"]: item["replacement"] for item in flagged}
    detox_tokens = [replacement_map.get(tok, tok) for tok in tokens]
    core_detox = " ".join(detox_tokens)

    prefix, suffix = TONE_WRAPPERS.get(tone_style, ("", ""))
    if flagged and core_detox:
        detoxified = f"{prefix}{core_detox.capitalize()}.{suffix}".strip()
    else:
        detoxified = text.strip()

    # Explainable AI metrics
    token_count = max(len(tokens), 1)
    toxicity_score = round(min(1.0, (len(flagged) / token_count) * 1.8), 2) if flagged else 0.0
    semantic_preservation = estimate_semantic_preservation(text, detoxified, len(flagged))
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return {
        "original_text": text,
        "language": language,
        "language_label": LANGUAGE_LABELS.get(language, "English"),
        "tone_style": tone_style,
        "stage1_leetspeak": s1,
        "stage2_punctuation": s2,
        "stage3_stemmed": " ".join(stemmed_tokens),
        "flagged": flagged,
        "detoxified_text": detoxified,
        "toxicity_score": toxicity_score,
        "semantic_preservation": semantic_preservation,
        "latency_ms": latency_ms,
    }