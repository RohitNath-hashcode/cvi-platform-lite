"""Negation-Preserving NLP Preprocessor for InsightRetail India CVI Platform (Lite).

Single source of truth for text normalization across Sentiment Analysis and Topic Modeling:
  - Preserves 27 English & Hinglish negation tokens (`not`, `no`, `never`, `nahi`, etc.).
  - Supports three task-specific modes:
      1. `sentiment`: contraction expansion, stopword removal WITH negation preservation,
         deterministic domain suffix normalization.
      2. `topic_standard`: standard English stopword removal keeping operational domain terms.
      3. `topic_deboilerplate`: removes recurring template scaffold words (`experience`,
         `used`, `channel`, `order`, `affected`, `overall`) to isolate core issue themes.
"""

from __future__ import annotations

import re
from typing import Literal

PreprocessMode = Literal["sentiment", "topic_standard", "topic_deboilerplate"]

NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "not", "no", "never", "neither", "nor", "without", "hardly", "barely",
        "cant", "cannot", "wont", "dont", "didnt", "isnt", "wasnt", "werent",
        "doesnt", "shouldnt", "couldnt", "wouldnt", "hasnt", "havent", "hadnt",
        "aint", "nahi", "nahin", "mat",
    }
)

BASE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
        "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
        "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
        "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
        "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
        "most", "my", "myself", "now", "of", "off", "on", "once", "only", "or", "other",
        "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should", "so",
        "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves",
        "then", "there", "these", "they", "this", "those", "through", "to", "too",
        "under", "until", "up", "very", "was", "we", "were", "what", "when", "where",
        "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your",
        "yours", "yourself", "yourselves", "also", "got", "get", "one", "two",
    }
) - NEGATION_WORDS

TEMPLATE_SCAFFOLD_STOPWORDS: frozenset[str] = frozenset(
    {"experience", "used", "channel", "order", "affected", "overall"}
)

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_ENT_RE = re.compile(r"&\w+;")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
MULTISPACE_RE = re.compile(r"\s+")

CONTRACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bcan['’]t\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bwon['’]t\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bdon['’]t\b", re.IGNORECASE), "do not"),
    (re.compile(r"\bdoesn['’]t\b", re.IGNORECASE), "does not"),
    (re.compile(r"\bdidn['’]t\b", re.IGNORECASE), "did not"),
    (re.compile(r"\bisn['’]t\b", re.IGNORECASE), "is not"),
    (re.compile(r"\bwasn['’]t\b", re.IGNORECASE), "was not"),
    (re.compile(r"\bweren['’]t\b", re.IGNORECASE), "were not"),
    (re.compile(r"\bhaven['’]t\b", re.IGNORECASE), "have not"),
    (re.compile(r"\bhasn['’]t\b", re.IGNORECASE), "has not"),
    (re.compile(r"\bhadn['’]t\b", re.IGNORECASE), "had not"),
    (re.compile(r"\bcouldn['’]t\b", re.IGNORECASE), "could not"),
    (re.compile(r"\bshouldn['’]t\b", re.IGNORECASE), "should not"),
    (re.compile(r"\bwouldn['’]t\b", re.IGNORECASE), "would not"),
    (re.compile(r"\bn['’]t\b", re.IGNORECASE), " not"),
]

LIGHT_LEMMA_MAP: dict[str, str] = {
    "delays": "delay", "delayed": "delay",
    "deliveries": "delivery", "delivered": "delivery",
    "refunds": "refund", "refunded": "refund", "refunding": "refund",
    "products": "product", "orders": "order", "ordered": "order", "ordering": "order",
    "prices": "price", "items": "item", "packages": "package", "damaged": "damage",
    "returned": "return", "returns": "return", "returning": "return",
    "cancelled": "cancel", "canceled": "cancel", "cancelling": "cancel",
    "working": "work", "worked": "work", "works": "work",
    "received": "receive", "receiving": "receive",
    "waiting": "wait", "waited": "wait", "charged": "charge", "charges": "charge",
}


def preprocess_text(text: str, mode: PreprocessMode = "sentiment") -> str:
    """Clean and normalize feedback text deterministically while preserving negations."""
    if not isinstance(text, str) or not text.strip():
        return ""

    s = text.lower()
    s = URL_RE.sub(" ", s)
    s = HTML_ENT_RE.sub(" ", s)
    for pat, repl in CONTRACTIONS:
        s = pat.sub(repl, s)
    s = NON_ALPHA_RE.sub(" ", s)
    s = MULTISPACE_RE.sub(" ", s).strip()

    tokens = s.split()
    if mode == "sentiment":
        stop = BASE_STOPWORDS
        out = [
            LIGHT_LEMMA_MAP.get(t, t)
            for t in tokens
            if (t in NEGATION_WORDS) or (len(t) >= 2 and t not in stop)
        ]
    elif mode == "topic_standard":
        stop = BASE_STOPWORDS | NEGATION_WORDS
        out = [LIGHT_LEMMA_MAP.get(t, t) for t in tokens if len(t) >= 3 and t not in stop]
    elif mode == "topic_deboilerplate":
        stop = BASE_STOPWORDS | NEGATION_WORDS | TEMPLATE_SCAFFOLD_STOPWORDS
        out = [LIGHT_LEMMA_MAP.get(t, t) for t in tokens if len(t) >= 3 and t not in stop]
    else:
        raise ValueError(f"Unsupported preprocessing mode: {mode}")

    return " ".join(out)
