"""Deterministic text views; source sentences and row identities stay with the caller."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata

POLICIES = ("keep", "drop", "normalize")
KINDS = ("score", "time", "placeholder", "emoticon", "number")
FEATURE_ORDER = ("has_negation", "has_contrast", "has_diminisher")
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/features.yaml"

# One left-to-right pass: a score or time consumes its digits before number matching.
_NUM = r"\d+(?:[.,]\d+)?"
_SPECIAL = re.compile(
    rf"(?P<score>(?<!\w){_NUM}\s*/\s*{_NUM}(?!\w)"
    rf"|(?<!\w){_NUM}\s+điểm(?!\w))"
    r"|(?P<time>(?<!\w)\d{1,2}(?:h(?:\d{1,2})?|:\d{2})(?!\w))"
    r"|(?P<placeholder>(?<!\w)(?:fraction|wzjwz\w*)(?!\w))"
    r"|(?P<emoticon>(?<!\w)colon\w*(?!\w)|[:;=](?:-)?[)(DPp]+)"
    rf"|(?P<number>(?<![\w.,]){_NUM}(?!\w|[.,]\d))",
    re.IGNORECASE,
)


def canonical_text(text: str, *, lowercase: bool = True) -> str:
    """NFC and whitespace only, with strict missing-value handling."""
    if not isinstance(text, str):
        raise TypeError("text must be a string; missing values are not accepted")
    text = unicodedata.normalize("NFC", text)
    return " ".join((text.lower() if lowercase else text).split())


def config_digest(config: Mapping) -> str:
    encoded = json.dumps(dict(config), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_feature_config(config: Mapping | str | Path | None = None) -> dict:
    """Load and validate the shared normalizer/discourse configuration."""
    if config is None or isinstance(config, (str, Path)):
        import yaml

        with Path(config or DEFAULT_CONFIG).open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    if not isinstance(config, Mapping):
        raise ValueError("feature configuration must be a mapping")
    config = deepcopy(dict(config))
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1 or not isinstance(config.get("rule_version"), str):
        raise ValueError("schema_version=1 and a nonempty rule_version are required")
    if not config["rule_version"].strip():
        raise ValueError("rule_version must not be empty")
    norm = config.get("normalization", {})
    if not isinstance(norm, Mapping) or norm.get("unicode_form") != "NFC":
        raise ValueError("normalization.unicode_form must be NFC")
    if not isinstance(norm.get("lowercase"), bool):
        raise ValueError("normalization.lowercase must be boolean")
    if norm.get("special_token_policy") not in POLICIES:
        raise ValueError(f"special_token_policy must be one of {POLICIES}")
    markers = norm.get("special_markers", {})
    if not isinstance(markers, Mapping) or set(markers) != set(KINDS):
        raise ValueError(f"special_markers must define exactly {KINDS}")
    if any(not isinstance(v, str) or not re.fullmatch(r"[a-z]+", v) for v in markers.values()):
        raise ValueError("special markers must be lowercase ASCII alphabetic words")
    if len(set(markers.values())) != len(KINDS) or any(_SPECIAL.search(v) for v in markers.values()):
        raise ValueError("special markers must be unique and must not match special-token rules")
    order = config.get("feature_order")
    if not isinstance(order, (tuple, list)) or tuple(order) != FEATURE_ORDER:
        raise ValueError(f"feature_order must be {FEATURE_ORDER}")
    discourse = config.get("discourse_markers", {})
    if not isinstance(discourse, Mapping) or set(discourse) != {"negation", "negation_exceptions", "contrast", "diminishers"}:
        raise ValueError("discourse_markers must define negation, negation_exceptions, contrast and diminishers")
    for key in ("negation", "negation_exceptions", "contrast", "diminishers"):
        phrases = discourse.get(key)
        if not isinstance(phrases, list) or not phrases:
            raise ValueError(f"discourse_markers.{key} must be a nonempty list")
        if any(not isinstance(p, str) or not re.fullmatch(r"\w+(?: \w+)*", p) for p in phrases):
            raise ValueError(f"discourse_markers.{key} must contain word phrases")
        normalized = [canonical_text(p) for p in phrases]
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"discourse_markers.{key} contains duplicate phrases")
        discourse[key] = normalized
    if set(markers.values()) & {word for phrases in discourse.values() for p in phrases for word in p.split()}:
        raise ValueError("special markers must not collide with discourse words")
    return config


@dataclass(frozen=True)
class SpecialSpan:
    """Offsets refer to the canonical NFC view, not the untouched source text."""

    kind: str
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class NormalizationResult:
    text: str
    spans: tuple[SpecialSpan, ...]
    policy: str
    rule_version: str
    config_sha256: str

    def as_dict(self) -> dict:
        return asdict(self)


class TextNormalizer:
    def __init__(self, config: Mapping | str | Path | None = None, *, policy: str | None = None):
        self.config = load_feature_config(config)
        self.policy = policy if policy is not None else self.config["normalization"]["special_token_policy"]
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        self.config["normalization"]["special_token_policy"] = self.policy
        self.config_sha256 = config_digest(self.config)

    def normalize(self, text: str) -> NormalizationResult:
        norm = self.config["normalization"]
        canonical = canonical_text(text, lowercase=norm["lowercase"])
        spans = tuple(SpecialSpan(m.lastgroup, m.group(), *m.span()) for m in _SPECIAL.finditer(canonical))
        if self.policy == "keep":
            output = canonical
        else:
            markers = norm["special_markers"]
            output = _SPECIAL.sub(
                lambda m: " " if self.policy == "drop" else f" {markers[m.lastgroup]} ", canonical
            )
            output = " ".join(output.split())
        return NormalizationResult(output, spans, self.policy, self.config["rule_version"], self.config_sha256)

    def __call__(self, text: str) -> str:
        return self.normalize(text).text

    def metadata(self) -> dict:
        return {"rule_version": self.config["rule_version"], "config_sha256": self.config_sha256,
                "policy": self.policy, "config": deepcopy(self.config)}
