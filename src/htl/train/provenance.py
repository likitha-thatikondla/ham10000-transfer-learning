"""Validation for the recorded HAM10000 source inventory."""

from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from htl.eval.artifacts import require_digest
from htl.utils.constants import CLASS_TO_IDX


CLASS_COUNTS = dict(zip(CLASS_TO_IDX, (327, 514, 1099, 115, 1113, 6705, 142), strict=True))
DOI = "10.7910/DVN/DBW86T"
ARCHIVE_SHA256 = "9c3fffba9a8522470472d13216cf2d4df7f3634880e5ff4ba6f0ba52daf5ebad"
ARCHIVE_BYTES = 5_582_914_511
METADATA_NAME = "HAM10000_metadata.csv"


def _mapping(record, field):
    value = record.get(field)
    if not isinstance(value, dict):
        raise ValueError(f"Missing dataset provenance object: {field}.")
    return value


def _source(record, *, url_key, doi_key):
    url, doi = record.get(url_key), record.get(doi_key)
    if (not isinstance(url, str) or urlsplit(url).scheme != "https" or not urlsplit(url).netloc
            or not isinstance(doi, str) or doi.casefold() != DOI.casefold()):
        raise ValueError("Invalid HAM10000 source URL or DOI.")
    return url, doi.casefold()


def _retrieval(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("Dataset retrieval date must be recorded as YYYY-MM-DD.")
    return value


def validate_ham_provenance(record, rows):
    """Cross-check the original inventory against the frozen derived split's rows."""
    dataset = _mapping(record, "dataset")
    counts = _mapping(record, "counts")
    validation = _mapping(record, "validation")
    source = _source(dataset, url_key="source_url", doi_key="original_doi")
    retrieval = _retrieval(dataset.get("retrieval_date"))
    licence = dataset.get("licence_status")
    if (dataset.get("name") != "HAM10000" or not dataset.get("source") or not dataset.get("original_source")
            or licence not in {"PENDING_VERIFICATION", "CC BY-NC 4.0"}):
        raise ValueError("Missing or unsupported HAM10000 provenance or licence status.")
    if record.get("label_order") != CLASS_TO_IDX or any(type(i) is not int for i in record["label_order"].values()):
        raise ValueError("Dataset provenance label mapping differs from the fixed class order.")
    agreed = {
        "metadata_records": 10015, "images": 10015, "unique_lesions": 7470, "classes": 7,
        "unique_content_hashes": 10013, "exact_duplicate_groups": 2, "inconsistent_lesions": 0,
    }
    if (any(type(counts.get(key)) is not int or counts[key] != expected for key, expected in agreed.items())
            or counts.get("class_distribution") != CLASS_COUNTS
            or Counter(row["dx"] for row in rows) != CLASS_COUNTS
            or len({row["lesion_id"] for row in rows}) != agreed["unique_lesions"]):
        raise ValueError("Dataset or lesion counts contradict the recorded HAM10000 inventory.")
    expected_validation = {
        "readable_images": 10015, "corrupt_images": 0, "image_dimensions": "600x450",
        "color_mode": "RGB", "missing_images": 0, "unreferenced_images": 0,
        "cross_lesion_duplicate_groups": 0,
    }
    if (any(type(validation.get(key)) is not type(expected) or validation[key] != expected
            for key, expected in expected_validation.items())
            or any(not isinstance(validation.get(key), str) or not validation[key].strip()
                   for key in ("image_validation_report", "lesion_validation_report"))):
        raise ValueError("Dataset provenance validation evidence is incomplete or contradictory.")

    files = record.get("files")
    if not isinstance(files, list) or len(files) != len(rows) + 2:
        raise ValueError("Incomplete original archive, metadata and JPEG inventory.")
    indexed = {}
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("Invalid dataset file record.")
        name, size = item.get("name"), item.get("bytes")
        if (not isinstance(name, str) or not name.strip() or "/" in name or "\\" in name
                or name in indexed or type(size) is not int or size <= 0):
            raise ValueError("Invalid dataset file identity or byte count.")
        digest = item.get("sha256")
        require_digest(digest.lower() if isinstance(digest, str) else digest, name)
        if (_source(item, url_key="source_url", doi_key="source_doi") != source
                or _retrieval(item.get("retrieval_date")) != retrieval or item.get("licence") != licence):
            raise ValueError("Dataset file provenance contradicts its dataset record.")
        indexed[name] = item | {"sha256": digest.lower()}
    originals = [item for name, item in indexed.items() if Path(name).suffix.lower() == ".zip"]
    if (len(originals) != 1 or originals[0]["sha256"] != ARCHIVE_SHA256
            or originals[0]["bytes"] != ARCHIVE_BYTES or METADATA_NAME not in indexed):
        raise ValueError("Original archive or metadata provenance differs from the Phase 0 record.")
    jpegs = {name: item for name, item in indexed.items() if name.lower().endswith(".jpg")}
    if {Path(name).stem for name in jpegs} != {row["image_id"] for row in rows}:
        raise ValueError("Original JPEG inventory differs from the frozen split image identities.")
    hashes = Counter(item["sha256"] for item in jpegs.values())
    if (len(hashes) != agreed["unique_content_hashes"]
            or sum(value > 1 for value in hashes.values()) != agreed["exact_duplicate_groups"]):
        raise ValueError("Original image hashes contradict the duplicate summary.")
    lesions = {row["image_id"]: row["lesion_id"] for row in rows}
    owners = {}
    for name, item in jpegs.items():
        lesion = lesions[Path(name).stem]
        if owners.setdefault(item["sha256"], lesion) != lesion:
            raise ValueError("Original image hashes contradict the cross-lesion duplicate audit.")
    return originals[0], indexed[METADATA_NAME], licence
