"""Сходство поискового запроса и заголовка объявления."""
import re
from functools import lru_cache

import numpy as np
from pymorphy3 import MorphAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer

from ranking import config as c

morph = MorphAnalyzer()


def clean(series):
    return series.fillna("").astype(str).str.lower().str.strip()


@lru_cache(maxsize=None)
def tokens(text):
    return frozenset(re.findall(r"[a-zа-яё0-9]+", text))


@lru_cache(maxsize=None)
def lemma(token):
    return morph.parse(token)[0].normal_form


@lru_cache(maxsize=None)
def lemmas(text):
    """Начальные формы слов: «куртки» и «куртка» считаются совпадением."""
    return frozenset(lemma(t) for t in tokens(text))


def overlap(queries, titles, split):
    """Доля слов запроса в заголовке и коэффициент Жаккара.

    split - функция, превращающая строку в множество слов (tokens или lemmas).
    Если одна из строк пустая, возвращается NaN.
    """
    share = np.full(len(queries), np.nan)
    jaccard = np.full(len(queries), np.nan)
    for i, (query, title) in enumerate(zip(queries, titles)):
        q, t = split(query), split(title)
        if q and t:
            common = len(q & t)
            share[i] = common / len(q)
            jaccard[i] = common / len(q | t)
    return share, jaccard


def fit_vectorizers(df):
    """Обучает словесный и символьный TF-IDF на уникальных текстах df."""
    texts = np.concatenate([clean(df["query"]).unique(), clean(df["title"]).unique()])
    texts = texts[texts != ""]

    word = TfidfVectorizer(**c.WORD_TFIDF, dtype=np.float32)
    word.fit(texts)

    sample = np.random.default_rng(42).choice(
        texts, min(c.CHAR_SAMPLE_SIZE, len(texts)), replace=False)
    params = dict(c.CHAR_TFIDF, min_df=min(c.CHAR_TFIDF["min_df"], len(sample)))
    char = TfidfVectorizer(**params, dtype=np.float32)
    char.fit(sample)
    return word, char


def cosine(vectorizer, queries, titles):
    """Косинусная близость пар строк, батчами ради экономии памяти."""
    result = np.zeros(len(queries), dtype=np.float32)
    for start in range(0, len(queries), c.BATCH_SIZE):
        part = slice(start, start + c.BATCH_SIZE)
        q = vectorizer.transform(queries[part])
        t = vectorizer.transform(titles[part])
        # векторы уже нормированы, поэтому скалярное произведение = косинус
        result[part] = np.asarray(q.multiply(t).sum(axis=1)).ravel()
    return result
