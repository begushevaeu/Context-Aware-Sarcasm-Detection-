"""Reusable text preprocessing functions."""

from __future__ import annotations

from functools import lru_cache
import re
import string

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
WHITESPACE_PATTERN = re.compile(r"\s+")
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")
PUNCTUATION_TRANSLATION = str.maketrans({character: " " for character in string.punctuation})

_STOPWORDS: set[str] | None = None
_LEMMATIZER = None


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def remove_urls(text: str) -> str:
    return URL_PATTERN.sub("", text)


def remove_punctuation(text: str) -> str:
    return text.translate(PUNCTUATION_TRANSLATION)


def get_english_stopwords() -> set[str]:
    global _STOPWORDS
    if _STOPWORDS is None:
        try:
            from nltk.corpus import stopwords
        except ImportError as exc:
            raise RuntimeError("nltk is required for aggressive preprocessing.") from exc

        try:
            _STOPWORDS = set(stopwords.words("english"))
        except LookupError as exc:
            raise RuntimeError(
                "NLTK stopwords are missing. Run: python -m nltk.downloader stopwords"
            ) from exc
    return _STOPWORDS


def get_wordnet_lemmatizer():
    global _LEMMATIZER
    if _LEMMATIZER is None:
        try:
            from nltk.stem import WordNetLemmatizer
        except ImportError as exc:
            raise RuntimeError("nltk is required for aggressive preprocessing.") from exc

        _LEMMATIZER = WordNetLemmatizer()
    return _LEMMATIZER


@lru_cache(maxsize=250_000)
def lemmatize_token(token: str) -> str:
    lemmatizer = get_wordnet_lemmatizer()
    lemma = lemmatizer.lemmatize(token)
    lemma = lemmatizer.lemmatize(lemma, pos="v")
    return lemmatizer.lemmatize(lemma, pos="a")


def minimal_preprocess(text: str) -> str:
    text = remove_urls(str(text))
    return normalize_whitespace(text.lower())


def aggressive_preprocess(text: str, stopwords: set[str] | None = None) -> str:
    text = minimal_preprocess(text)
    text = remove_punctuation(text)
    active_stopwords = stopwords if stopwords is not None else get_english_stopwords()
    tokens = TOKEN_PATTERN.findall(text)
    return " ".join(
        lemmatize_token(token)
        for token in tokens
        if token not in active_stopwords and len(token) > 1
    )


def preprocess_text(text: str, pipeline: str) -> str:
    if pipeline == "minimal":
        return minimal_preprocess(text)
    if pipeline == "aggressive":
        return aggressive_preprocess(text)
    raise ValueError(f"Unknown preprocessing pipeline: {pipeline}")
