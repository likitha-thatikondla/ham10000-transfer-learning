
import pandas as pd
import pytest

from htl.data.metadata import load_metadata, REQUIRED_COLUMNS


def test_load_real_ham10000_metadata():
    """Verify the actual HAM10000 metadata file."""
    path = r"C:\Users\likit\HAM10000_Dataset\HAM10000_metadata.csv"

    metadata = load_metadata(path)

    assert len(metadata) == 10015
    assert tuple(metadata.columns) == REQUIRED_COLUMNS
    assert metadata["dx"].nunique() == 7
    assert metadata["age"].isna().sum() == 57


def test_missing_metadata_file():
    """A nonexistent CSV should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_metadata("nonexistent_metadata.csv")


def test_missing_required_column(tmp_path):
    """A CSV missing a required column should be rejected."""
    path = tmp_path / "invalid.csv"

    pd.DataFrame({
        "lesion_id": ["HAM_0000001"],
        "image_id": ["ISIC_0000001"],
        "dx": ["nv"],
    }).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_metadata(path)


def test_duplicate_image_id(tmp_path):
    """Duplicate image identifiers should be rejected."""
    path = tmp_path / "duplicates.csv"

    data = {
        "lesion_id": ["HAM_0000001", "HAM_0000002"],
        "image_id": ["ISIC_0000001", "ISIC_0000001"],
        "dx": ["nv", "mel"],
        "dx_type": ["histo", "histo"],
        "age": [50, 60],
        "sex": ["male", "female"],
        "localization": ["back", "arm"],
    }

    pd.DataFrame(data).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Duplicate image_id"):
        load_metadata(path)


def test_unknown_diagnosis_label(tmp_path):
    """Unknown diagnosis labels should be rejected."""
    path = tmp_path / "unknown_label.csv"

    data = {
        "lesion_id": ["HAM_0000001"],
        "image_id": ["ISIC_0000001"],
        "dx": ["unknown"],
        "dx_type": ["histo"],
        "age": [50],
        "sex": ["male"],
        "localization": ["back"],
    }

    pd.DataFrame(data).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Unknown diagnosis"):
        load_metadata(path)
