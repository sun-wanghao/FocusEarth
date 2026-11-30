"""LRS-GRO answering prompt and WordNet-based short-answer evaluation."""
from __future__ import annotations

from .lrs_vqa import LRS_VQA_TEMPLATE

from functools import lru_cache

WORDNET_PROTOCOL = "lowercase-exact-or-wordnet-lemma-path>=0.8-v1"

@lru_cache(maxsize=1)
def _wordnet_resources():
    from nltk.corpus import wordnet
    from nltk.stem import WordNetLemmatizer
    try:
        wordnet.ensure_loaded()
    except LookupError as exc:
        raise RuntimeError("Install WordNet: python -m nltk.downloader wordnet") from exc
    return wordnet, WordNetLemmatizer()

@lru_cache(maxsize=65536)
def wordnet_match(pred: str, gt: str) -> tuple[bool, str]:
    p, g = str(pred).lower().strip(), str(gt).lower().strip()
    if not p or not g:
        return False, "empty"
    if p == g:
        return True, "exact"
    wn, lemmatizer = _wordnet_resources()
    left, right = lemmatizer.lemmatize(p), lemmatizer.lemmatize(g)
    for a in wn.synsets(left):
        for b in wn.synsets(right):
            if (a.path_similarity(b) or 0.0) >= 0.8:
                return True, "wordnet"
    return False, "mismatch"


LRS_GRO_TEMPLATE = LRS_VQA_TEMPLATE.replace("one source-aligned full-detail image", "one source-aligned image")
