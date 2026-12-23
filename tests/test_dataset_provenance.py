import hashlib
from copy import deepcopy

import pytest

from htl.train.provenance import (
    ARCHIVE_BYTES, ARCHIVE_SHA256, CLASS_COUNTS, DOI, METADATA_NAME, validate_ham_provenance,
)
from htl.utils.constants import CLASS_TO_IDX


@pytest.fixture(scope="module")
def inventory():
    # Synthetic identities have the size and shape of the published inventory.
    # Only the archive's documented, pinned historical identity is reused.
    url = "https://example.org/synthetic-source"
    source = dict(source_url=url, source_doi=DOI, retrieval_date="2026-12-08", licence="PENDING_VERIFICATION")
    rows, files = [], []
    for dx, count in CLASS_COUNTS.items():
        for i in range(count):
            name = f"fixture-{dx}-{i}"
            lesion = f"{dx}-lesion-{i % (count - 2545 if dx == 'nv' else count)}"
            rows.append({"image_id": name, "lesion_id": lesion, "dx": dx})
            digest_name = f"duplicate-{i % 4160}" if dx == "nv" and i in {0, 1, 4160, 4161} else name
            files.append(dict(name=name + ".jpg", bytes=123, sha256=hashlib.sha256(digest_name.encode()).hexdigest(),
                              **source))
    files.extend([
        dict(name="archive (3).zip", bytes=ARCHIVE_BYTES, sha256=ARCHIVE_SHA256.upper(), **source),
        dict(name=METADATA_NAME, bytes=1000, sha256="a" * 64, **source),
    ])
    record = {
        "dataset": {
            "name": "HAM10000", "source": "synthetic provenance fixture", "original_source": "fixture",
            "source_url": url, "original_doi": DOI, "retrieval_date": source["retrieval_date"],
            "licence_status": "PENDING_VERIFICATION",
        },
        "label_order": CLASS_TO_IDX.copy(),
        "counts": {"metadata_records": 10015, "images": 10015, "unique_lesions": 7470, "classes": 7,
                   "class_distribution": CLASS_COUNTS.copy(), "unique_content_hashes": 10013,
                   "exact_duplicate_groups": 2, "inconsistent_lesions": 0},
        "validation": {
            "readable_images": 10015, "corrupt_images": 0, "image_dimensions": "600x450",
            "color_mode": "RGB", "missing_images": 0, "unreferenced_images": 0,
            "cross_lesion_duplicate_groups": 0, "image_validation_report": "images.json",
            "lesion_validation_report": "lesions.json",
        },
        "files": files,
    }
    return record, rows


def test_historical_provenance_schema_preserves_pending_licence(inventory):
    archive, metadata, licence = validate_ham_provenance(*inventory)
    assert archive["sha256"] == ARCHIVE_SHA256
    assert metadata["name"] == METADATA_NAME
    assert licence == "PENDING_VERIFICATION"


@pytest.mark.parametrize("case,match", [
    ("missing", "provenance object"), ("digest", "SHA-256"), ("dates", "provenance contradicts"),
    ("size", "byte count"), ("counts", "counts contradict"), ("identity", "JPEG inventory"),
    ("archive", "archive or metadata"), ("labels", "label mapping"), ("licence", "licence"),
    ("source", "source URL"),
])
def test_dataset_provenance_rejects_malformed_or_contradictory_records(inventory, case, match):
    original, rows = inventory
    record = deepcopy(original)
    if case == "missing":
        del record["validation"]
    elif case == "digest":
        record["files"][0]["sha256"] = "not-a-hash"
    elif case == "dates":
        record["files"][0]["retrieval_date"] = "2026-12-09"
    elif case == "size":
        record["files"][0]["bytes"] = -1
    elif case == "counts":
        record["counts"]["unique_lesions"] -= 1
    elif case == "identity":
        record["files"][0]["name"] = "incorrect.jpg"
    elif case == "archive":
        record["files"][-2]["sha256"] = "f" * 64
    elif case == "labels":
        record["label_order"]["mel"] = 5
    elif case == "source":
        record["dataset"]["source_url"] = "file:///missing"
    else:
        record["dataset"]["licence_status"] = "unknown"
    with pytest.raises(ValueError, match=match):
        validate_ham_provenance(record, rows)
