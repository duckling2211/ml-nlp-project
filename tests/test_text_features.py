from copy import deepcopy
import unicodedata

import numpy as np
import pytest

from src.features.discourse import DiscourseExtractor
from src.features.normalizer import TextNormalizer, load_feature_config


@pytest.mark.parametrize("policy", ["keep", "drop", "normalize"])
def test_unicode_idempotence_identity_and_marker_retention(policy, train_rows):
    original = deepcopy(train_rows)
    normalizer = TextNormalizer(policy=policy)
    source = unicodedata.normalize("NFD", "  KHÔNG\t hay nhưng khá rõ  8/10  ")
    result = normalizer.normalize(source)
    assert result == normalizer.normalize(source)
    assert normalizer(result.text) == result.text
    assert unicodedata.normalize("NFC", result.text) == result.text
    assert "không hay nhưng khá rõ" in result.text
    assert train_rows == original
    assert result.spans[0].text == "8/10"


def test_special_token_precedence_and_opaque_placeholder_metadata():
    normalizer = TextNormalizer(policy="normalize")
    result = normalizer.normalize("8 / 10 9 điểm fraction wzjwz123 colonsmile 7h30 07:30 :) 1,5")
    assert result.text.split() == [
        "specialscore", "specialscore", "specialplaceholder", "specialplaceholder",
        "specialemoticon", "specialtime", "specialtime", "specialemoticon", "specialnumber",
    ]
    assert [s.text for s in result.spans if s.kind == "placeholder"] == ["fraction", "wzjwz123"]
    assert normalizer(result.text) == result.text


@pytest.mark.parametrize("policy,expected", [
    ("keep", "hơi 8/10 nhưng không 7h30"),
    ("drop", "hơi nhưng không"),
    ("normalize", "hơi specialscore nhưng không specialtime"),
])
def test_policies_are_distinct_without_losing_markers(policy, expected):
    assert TextNormalizer(policy=policy)("Hơi 8/10 nhưng không 7h30") == expected


@pytest.mark.parametrize("bad", [None, 1, float("nan"), [], {}])
def test_missing_or_non_string_is_not_coerced(bad):
    with pytest.raises(TypeError, match="string"):
        TextNormalizer()(bad)
    with pytest.raises(TypeError, match="string"):
        DiscourseExtractor().extract(bad)


def test_empty_case_and_token_boundaries():
    normalizer = TextNormalizer(policy="normalize")
    assert normalizer(" \n ") == ""
    assert normalizer("afraction colonizerx wzjwzabc") == "afraction specialemoticon specialplaceholder"
    assert normalizer("x8y không") == "x8y không"
    assert DiscourseExtractor().transform([]).shape == (0, 3)


def test_numbers_next_to_sentence_punctuation_do_not_match_partial_words():
    normalizer = TextNormalizer(policy="normalize")
    assert normalizer("8, 10. 3,5!") == "specialnumber , specialnumber . specialnumber !"
    assert normalizer("x8.5 1,5a") == "x8.5 1,5a"


@pytest.mark.parametrize("text,expected", [
    ("không gian tốt nhưng không rõ", [1, 1, 0]),
    ("không những hay mà khá rõ", [0, 0, 1]),
    ("không khí, không ngừng, không chỉ", [0, 0, 0]),
    ("không khí chưa tốt", [1, 0, 0]),
    ("kỹ thuật tủ kháo songhành", [0, 0, 0]),
    ("k rõ; tuy nhiên hơi chậm", [1, 1, 1]),
    ("không, gian", [1, 0, 0]),
    ("ĐÂU   CÓ; có vẻ không tốt", [1, 0, 1]),
])
def test_discourse_boundaries_and_exception_spans(text, expected):
    extractor = DiscourseExtractor()
    result = extractor.extract(unicodedata.normalize("NFD", text))
    assert list(result) == list(extractor.feature_names)
    assert list(result.values()) == expected
    np.testing.assert_array_equal(extractor.transform([text]), [expected])


def test_feature_names_batch_order_and_config_are_stable():
    config = load_feature_config()
    extractor = DiscourseExtractor(config)
    config["discourse_markers"]["negation"].clear()
    np.testing.assert_array_equal(extractor.transform(["hay", "không", "nhưng hơi"]),
                                  [[0, 0, 0], [1, 0, 0], [0, 1, 1]])
    assert extractor.get_feature_names_out().tolist() == ["has_negation", "has_contrast", "has_diminisher"]
    assert extractor.metadata()["rule_version"] == "vietnamese-features-v1"
    with pytest.raises(TypeError):
        extractor.transform("không")


@pytest.mark.parametrize("key,value", [
    ("unicode_form", "NFD"), ("lowercase", "false"), ("special_token_policy", "unknown"),
    ("special_markers", {"score": "specialscore"}),
])
def test_invalid_normalization_config_fails(key, value):
    config = load_feature_config()
    config["normalization"][key] = value
    with pytest.raises(ValueError):
        TextNormalizer(config)


def test_policy_marker_collisions_and_bad_phrases_fail():
    with pytest.raises(ValueError):
        TextNormalizer(policy="erase")
    for value in ("colonfake", "specialscore", "khong8", "không", "song"):
        config = load_feature_config()
        config["normalization"]["special_markers"]["time"] = value
        with pytest.raises(ValueError):
            TextNormalizer(config)
    config = load_feature_config()
    config["feature_order"].reverse()
    with pytest.raises(ValueError, match="feature_order"):
        DiscourseExtractor(config)
    config = load_feature_config()
    config["discourse_markers"]["negation"].append("!!!")
    with pytest.raises(ValueError, match="word phrases"):
        DiscourseExtractor(config)


def test_lowercase_can_be_disabled_and_metadata_tracks_effective_policy():
    config = load_feature_config()
    config["normalization"]["lowercase"] = False
    normalizer = TextNormalizer(config, policy="normalize")
    assert normalizer("KHÔNG 8/10") == "KHÔNG specialscore"
    assert config["normalization"]["special_token_policy"] == "keep"
    assert normalizer.metadata()["policy"] == "normalize"
    assert TextNormalizer(policy="keep").metadata()["config_sha256"] != TextNormalizer(policy="drop").metadata()["config_sha256"]
