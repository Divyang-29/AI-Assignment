"""
CMP-6059B/7059B Advanced Artificial Intelligence
CW1 - NLP Preprocessing Utilities (shared across Task 1 and Task 2)

Techniques applied:
  - Lowercasing
  - URL / mention / hashtag / punctuation removal
  - Tokenisation
  - Stop word removal (NLTK)
  - Lemmatisation (WordNetLemmatizer)
  - POS-tag filtering (keep nouns, verbs, adjectives, adverbs)
"""

import re
import string
import pandas as pd
import numpy as np
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

# Download required NLTK data (run once)
for pkg in ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'omw-1.4', 'punkt_tab']:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
_STOP_WORDS = set(stopwords.words('english'))
_LEMMATIZER = WordNetLemmatizer()

_URL_RE     = re.compile(r'http\S+|www\.\S+')
_MENTION_RE = re.compile(r'@\w+')
_HASHTAG_RE = re.compile(r'#\w+')
_NUMBER_RE  = re.compile(r'\b\d+\b')
_PUNCT_RE   = re.compile(r'[^\w\s]')
_MULTI_SP   = re.compile(r'\s+')


def _get_wordnet_pos(treebank_tag: str) -> str:
    """Convert Penn Treebank POS tag to WordNet POS tag."""
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    return wordnet.NOUN   # default


def clean_text(text: str) -> str:
    """Basic cleaning: lowercase, remove URLs, mentions, hashtags, numbers, punctuation."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _URL_RE.sub(' ', text)
    text = _MENTION_RE.sub(' ', text)
    text = _HASHTAG_RE.sub(' ', text)
    text = _NUMBER_RE.sub(' ', text)
    text = _PUNCT_RE.sub(' ', text)
    text = _MULTI_SP.sub(' ', text).strip()
    return text


def tokenise_and_lemmatise(text: str,
                            remove_stopwords: bool = True,
                            pos_filter: bool = True,
                            min_token_len: int = 2) -> list:
    """
    Tokenise → POS-tag → lemmatise → (optionally) remove stopwords.

    Parameters
    ----------
    text             : cleaned text string
    remove_stopwords : whether to drop NLTK English stopwords
    pos_filter       : if True, keep only nouns/verbs/adjectives/adverbs
    min_token_len    : drop tokens shorter than this

    Returns
    -------
    List of lemmatised tokens.
    """
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)

    allowed_pos = {wordnet.NOUN, wordnet.VERB, wordnet.ADJ, wordnet.ADV}
    result = []
    for word, tag in tagged:
        wn_pos = _get_wordnet_pos(tag)
        if pos_filter and wn_pos not in allowed_pos:
            continue
        if remove_stopwords and word in _STOP_WORDS:
            continue
        if len(word) < min_token_len:
            continue
        lemma = _LEMMATIZER.lemmatize(word, pos=wn_pos)
        result.append(lemma)
    return result


def preprocess_series(series: pd.Series,
                       remove_stopwords: bool = True,
                       pos_filter: bool = True,
                       join: bool = False) -> pd.Series:
    """
    Apply full pipeline to a pandas Series of raw text strings.

    Parameters
    ----------
    series           : raw text column
    remove_stopwords : passed to tokenise_and_lemmatise
    pos_filter       : passed to tokenise_and_lemmatise
    join             : if True return cleaned string; else return list of tokens

    Returns
    -------
    pd.Series of token lists (join=False) or strings (join=True).
    """
    print(f"[NLP] Preprocessing {len(series):,} documents …")
    cleaned = series.apply(clean_text)
    tokens  = cleaned.apply(lambda t: tokenise_and_lemmatise(t,
                                                               remove_stopwords=remove_stopwords,
                                                               pos_filter=pos_filter))
    if join:
        return tokens.apply(lambda t: ' '.join(t))
    return tokens


# ─────────────────────────────────────────────
# CONVENIENCE: build combined text column
# ─────────────────────────────────────────────
def build_combined_text(df: pd.DataFrame, strategy: str = 'post_only') -> pd.Series:
    """
    strategy options:
      'post_only'    – use only the social media post (recommended baseline)
      'headline_only'– use only the news headline
      'combined'     – concatenate headline + post
    """
    if strategy == 'post_only':
        return df['post'].astype(str)
    elif strategy == 'headline_only':
        return df['news_headline'].astype(str)
    elif strategy == 'combined':
        return (df['news_headline'].astype(str) + ' ' + df['post'].astype(str))
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────
if __name__ == "__main__":
    sample = ("As many face backlogged rent payments, Americans can observe that "
              "the eviction moratorium was simply a bandaid #padp8670 http://t.co/xyz")
    cleaned = clean_text(sample)
    tokens  = tokenise_and_lemmatise(cleaned)
    print("Original :", sample)
    print("Cleaned  :", cleaned)
    print("Tokens   :", tokens)
