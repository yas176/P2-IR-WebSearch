"""Shared constants and text processing (identical for crawled pages, queries and seeds)."""
import re

# NLTK RegexpTokenizer: https://www.nltk.org/api/nltk.tokenize.regexp.html
from nltk.tokenize import RegexpTokenizer
# NLTK Porter stemmer (needs no corpus download): https://www.nltk.org/api/nltk.stem.porter.html
from nltk.stem import PorterStemmer

AREAS = ["food", "waste", "climate", "procurement", "biodiversity"]
QUERIES = ["sustainability"] + AREAS

_tokenizer = RegexpTokenizer(r"[^\W_]+(?:['’][^\W_]+)*")
_stemmer = PorterStemmer()
_cache = {}


def raw_tokens(text):
    return _tokenizer.tokenize(text)


def is_number(token):
    return not re.search(r"[^\d.,]", token)


def fold(token):
    return token.lower().replace("’", "'")


def stem(term):
    if term not in _cache:
        _cache[term] = _stemmer.stem(term)
    return _cache[term]


def process(text, stopwords):
    """No numbers -> case folding -> stop words -> Porter stemming (Project 1 order)."""
    folded = (fold(t) for t in raw_tokens(text) if not is_number(t))
    return [stem(t) for t in folded if t not in stopwords]
