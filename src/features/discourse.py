"""Binary lexical heuristics, not syntactic scope or causal sentiment attribution."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
import re

import numpy as np

from src.features.normalizer import FEATURE_ORDER, canonical_text, config_digest, load_feature_config


def _phrase_pattern(phrases: list[str]) -> re.Pattern:
    # Longest alternatives win at each position; punctuation separates whole words.
    alternatives = [r"\s+".join(map(re.escape, p.split()))
                    for p in sorted(phrases, key=lambda p: (-len(p.split()), -len(p), p))]
    return re.compile(r"(?<!\w)(?:" + "|".join(alternatives) + r")(?!\w)")


class DiscourseExtractor:
    feature_names = FEATURE_ORDER

    def __init__(self, config: Mapping | str | Path | None = None):
        self.config = load_feature_config(config)
        self.config_sha256 = config_digest(self.config)
        self.patterns = {key: _phrase_pattern(phrases)
                         for key, phrases in self.config["discourse_markers"].items()}

    def extract(self, text: str) -> dict[str, int]:
        text = canonical_text(text)
        # Preserve offsets while masking exceptions. Later standalone negation survives.
        masked = self.patterns["negation_exceptions"].sub(lambda m: " " * len(m.group()), text)
        return {"has_negation": int(bool(self.patterns["negation"].search(masked))),
                "has_contrast": int(bool(self.patterns["contrast"].search(text))),
                "has_diminisher": int(bool(self.patterns["diminishers"].search(text)))}

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        if isinstance(texts, str):
            raise TypeError("texts must be an iterable of sentences, not one string")
        rows = [[features[name] for name in self.feature_names] for features in map(self.extract, texts)]
        return np.asarray(rows, dtype=np.float64).reshape(-1, len(self.feature_names))

    def get_feature_names_out(self) -> np.ndarray:
        return np.asarray(self.feature_names, dtype=object)

    def metadata(self) -> dict:
        return {"rule_version": self.config["rule_version"], "config_sha256": self.config_sha256,
                "feature_names": list(self.feature_names), "interpretation": "binary lexical heuristics"}
