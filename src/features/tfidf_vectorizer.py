"""Sparse Vietnamese features fitted inside each classifier/calibration pipeline."""

from functools import lru_cache
from collections.abc import Mapping

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted

from src.features.discourse import DiscourseExtractor
from src.features.normalizer import TextNormalizer


@lru_cache(maxsize=50000)
def segment_vietnamese(text: str) -> str:
    # Caching a deterministic, pretrained transformation learns no split statistics.
    from pyvi import ViTokenizer

    return ViTokenizer.tokenize(text) if text else ""


class VietnameseTfidf(TransformerMixin, BaseEstimator):
    def __init__(self, policy="keep", discourse=True, tfidf_config=None, feature_config=None, segmenter=None):
        self.policy = policy
        self.discourse = discourse
        self.tfidf_config = tfidf_config
        self.feature_config = feature_config
        self.segmenter = segmenter

    def _texts(self, texts):
        if isinstance(texts, str):
            raise TypeError("Expected a sequence of sentences")
        texts = list(texts)
        if any(not isinstance(s, str) for s in texts):
            raise TypeError("Every sentence must be a string")
        return texts

    def _documents(self, texts):
        segment = self.segmenter or segment_vietnamese
        return [segment(self.normalizer_(s)) for s in texts]

    def fit(self, X, y=None):
        texts = self._texts(X)
        self.normalizer_ = TextNormalizer(self.feature_config, policy=self.policy)
        self.discourse_ = DiscourseExtractor(self.feature_config)
        settings = dict(self.tfidf_config or {})
        ngrams = tuple(settings.get("ngram_range", (1, 3)))
        min_df = settings.get("min_df", 2)
        if ngrams != (1, 3) or type(min_df) is not int or min_df < 2:
            raise ValueError("The baseline contract requires 1–3 grams and integer min_df >= 2")
        self.vectorizer_ = TfidfVectorizer(
            ngram_range=ngrams, min_df=min_df, sublinear_tf=settings.get("sublinear_tf", True),
            lowercase=False, token_pattern=r"(?u)\b\w+\b", dtype=np.float64,
        )
        self.vectorizer_.fit(self._documents(texts))
        return self

    def transform(self, X):
        check_is_fitted(self, "vectorizer_")
        texts = self._texts(X)
        tfidf = self.vectorizer_.transform(self._documents(texts))
        if not self.discourse:
            return tfidf.tocsr()
        return sparse.hstack((tfidf, sparse.csr_matrix(self.discourse_.transform(texts))), format="csr")

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "vectorizer_")
        names = ["tfidf::" + name for name in self.vectorizer_.get_feature_names_out()]
        if self.discourse:
            names.extend("discourse::" + name for name in self.discourse_.feature_names)
        return np.asarray(names, dtype=object)
