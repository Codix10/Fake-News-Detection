"""
utils.py — Custom transformers and preprocessing helpers.

These classes MUST be defined here (matching the notebook exactly)
so that pickle can deserialize the saved pipeline without errors.
"""

import re
import spacy
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# spaCy model — loaded once at import time for performance
# ---------------------------------------------------------------------------
_nlp = None


def get_nlp():
    """Lazy-load the spaCy model (only once per process)."""
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return _nlp


# ---------------------------------------------------------------------------
# Custom sklearn transformer — must match the notebook definition exactly
# ---------------------------------------------------------------------------

class TextCombiner(BaseEstimator, TransformerMixin):
    """
    Combines the 'title' and 'text' columns of a DataFrame into a single
    string, which is then passed to TfidfVectorizer.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X["title"] + " " + X["text"]


# ---------------------------------------------------------------------------
# Preprocessing function — must match the notebook definition exactly
# ---------------------------------------------------------------------------

def custom_preprocessor(text: str) -> str:
    """
    Lowercases, removes non-alpha characters, strips stop-words,
    and lemmatizes using spaCy — mirrors the notebook's preprocessor.
    """
    nlp = get_nlp()

    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    doc = nlp(text)
    words = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and token.lemma_ != "-PRON-"
    ]
    return " ".join(words)
