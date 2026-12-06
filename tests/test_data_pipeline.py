import json
import unicodedata
from src.data.dataset import load_lecturer_splits
from src.utils.config import resolve_path


def test_load_lecturer_splits_integrity():
    dfs = load_lecturer_splits(write_manifest=True)

    assert set(dfs.keys()) == {"train", "dev", "test"}
    assert len(dfs["dev"]) == 1151
    assert len(dfs["test"]) == 2290
    assert 8100 <= len(dfs["train"]) <= 8166

    for split, df in dfs.items():
        assert (df["topic"] == 0).all(), f"Non-lecturer topic found in {split}"
        assert set(df["sentiment"].unique()).issubset({0, 1, 2})
        assert df["sent"].map(lambda s: s == unicodedata.normalize("NFC", s)).all()


def test_splits_manifest_written():
    manifest_path = resolve_path("data/processed/splits_manifest.json")
    assert manifest_path.is_file()

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["seed"] == 42
    assert set(manifest["raw_file_sha256"].keys()) == {"train", "dev", "test"}
    assert "train_vs_test" in manifest["cross_split_leakage_audit"]

def test_confirmed_duplicate_adjudication():
    dfs = load_lecturer_splits(write_manifest=False)
    train = dfs["train"].set_index("idx")
    assert train.loc[11293, "sent"] == train.loc[11417, "sent"]
    assert train.loc[11293, "sentiment"] == train.loc[11417, "sentiment"] == 2
