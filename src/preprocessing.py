"""Text cleaning shared by training and the app, so both see identical input."""

from __future__ import annotations

import re
import string

_URL = re.compile(r"http\S+|www\.\S+")
_MENTION_HASHTAG = re.compile(r"[@#]\S+")
_RT_CC = re.compile(r"\b(?:RT|cc)\b")
_PUNCT = re.compile("[%s]" % re.escape(string.punctuation))
_NON_ASCII = re.compile(r"[^\x00-\x7f]")
_SPACES = re.compile(r"\s+")


def clean_resume(text: str) -> str:
    """Remove URLs, mentions, hashtags, punctuation and non-ASCII characters; lower-case."""
    text = _URL.sub(" ", text)
    text = _MENTION_HASHTAG.sub(" ", text)
    text = _RT_CC.sub(" ", text)
    text = _PUNCT.sub(" ", text)
    text = _NON_ASCII.sub(" ", text)
    return _SPACES.sub(" ", text).strip().lower()
