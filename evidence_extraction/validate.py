"""Validate extracted records against retrieved source passages.

This is a source-grounding check, not a scientific review. A passing record
has the required structure and quotes text that appears in the cited passage.
It does not prove that the quote supports every extracted field, that the
outcome interpretation is correct, or that the study is reliable.
"""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

try:
    from evidence_extraction.bridge import OUTCOME_DIRECTIONS, get_records, load_json
except ModuleNotFoundError:  # Allows direct execution: python3 evidence_extraction/validate.py
    from bridge import OUTCOME_DIRECTIONS, get_records, load_json


PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_STRING_FIELDS = ["record_id", "pmid", "passage_id", "experiment", "outcome_label", "supporting_text"]
OPTIONAL_SCIENTIFIC_FIELDS = ["endpoint", "biological_model", "finding", "conditions", "publication_date"]


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def normalize_whitespace(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def error(code, message):
    return {"code": code, "message": message}


def warning(code, message):
    return {"code": code, "message": message}


def load_corpus(corpus_dir):
    papers_dir = Path(corpus_dir) / "papers"
    papers_by_pmid = {}
    passage_index = {}

    if not papers_dir.exists():
        return papers_by_pmid, passage_index

    for paper_path in sorted(papers_dir.glob("PMID*.json")):
        paper = load_json(paper_path)
        pmid = paper.get("pmid")

        if not isinstance(pmid, str) or not pmid.strip():
            continue

        passages = {}
        for passage in paper.get("passages", []):
            passage_id = passage.get("passage_id") if isinstance(passage, dict) else None

            if not isinstance(passage_id, str) or not passage_id.strip():
                continue

            passages[passage_id] = passage
            passage_index.setdefault(passage_id, set()).add(pmid)

        papers_by_pmid[pmid] = {"paper": paper, "passages": passages}

    return papers_by_pmid, passage_index


def validate_record(record, duplicate_record_ids, papers_by_pmid, passage_index):
    record_id = record.get("record_id") if isinstance(record, dict) else None
    pmid = record.get("pmid") if isinstance(record, dict) else None
    passage_id = record.get("passage_id") if isinstance(record, dict) else None
    supporting_text = record.get("supporting_text") if isinstance(record, dict) else None
    errors = []
    warnings = []
    source_passage = None

    if not isinstance(record, dict):
        return {
            "record_id": None,
            "pmid": None,
            "passage_id": None,
            "source_grounding_passed": False,
            "errors": [error("RECORD_NOT_OBJECT", "record must be a JSON object")],
            "warnings": [],
            "supporting_text": None,
            "source_passage": None,
        }

    for field in REQUIRED_STRING_FIELDS:
        value = record.get(field)

        if not isinstance(value, str):
            errors.append(error("INVALID_FIELD_TYPE", f"{field} must be a string"))
        elif not value.strip():
            errors.append(error("MISSING_REQUIRED_FIELD", f"{field} is required and cannot be empty"))

    if isinstance(record_id, str) and record_id in duplicate_record_ids:
        errors.append(error("DUPLICATE_RECORD_ID", "record_id appears more than once in the records file"))

    outcome_label = record.get("outcome_label")
    if isinstance(outcome_label, str) and outcome_label not in OUTCOME_DIRECTIONS:
        allowed = ", ".join(OUTCOME_DIRECTIONS)
        errors.append(error("INVALID_OUTCOME_LABEL", f"outcome_label must be one of {allowed}"))

    for field in OPTIONAL_SCIENTIFIC_FIELDS:
        if field not in record:
            warnings.append(warning("MISSING_OPTIONAL_FIELD", f"{field} is not reported"))

    paper_entry = papers_by_pmid.get(pmid) if isinstance(pmid, str) else None
    if isinstance(pmid, str) and pmid.strip() and paper_entry is None:
        errors.append(error("MISSING_PAPER", f"PMID {pmid} is not present in the supplied corpus"))

    if paper_entry and isinstance(passage_id, str) and passage_id.strip():
        passage = paper_entry["passages"].get(passage_id)

        if passage is None:
            other_pmids = sorted(passage_index.get(passage_id, []))

            if other_pmids:
                errors.append(error(
                    "PASSAGE_PAPER_MISMATCH",
                    f"passage_id {passage_id} belongs to PMID(s) {', '.join(other_pmids)}, not PMID {pmid}",
                ))
            else:
                errors.append(error("MISSING_PASSAGE", f"passage_id {passage_id} was not found for PMID {pmid}"))
        else:
            source_passage = passage.get("text")

            if not isinstance(source_passage, str) or not source_passage.strip():
                errors.append(error("EMPTY_SOURCE_PASSAGE", f"passage_id {passage_id} has no text"))
            elif isinstance(supporting_text, str) and supporting_text.strip():
                normalized_quote = normalize_whitespace(supporting_text)
                normalized_passage = normalize_whitespace(source_passage)

                if normalized_quote not in normalized_passage:
                    errors.append(error(
                        "QUOTE_NOT_FOUND",
                        "supporting_text was not found in the cited passage after whitespace normalization",
                    ))

    result = {
        "record_id": record_id,
        "pmid": pmid,
        "passage_id": passage_id,
        "source_grounding_passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "supporting_text": supporting_text,
        "source_passage": source_passage,
    }

    if "intervention" in record:
        result["intervention"] = record.get("intervention")

    return result


def duplicate_ids(records):
    seen = set()
    duplicates = set()

    for record in records:
        if not isinstance(record, dict):
            continue

        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id.strip():
            continue

        if record_id in seen:
            duplicates.add(record_id)
        else:
            seen.add(record_id)

    return duplicates


def validate_records(records_document, corpus_dir, generated_at=None):
    records = get_records(records_document)
    papers_by_pmid, passage_index = load_corpus(corpus_dir)
    duplicates = duplicate_ids(records)
    record_results = [validate_record(record, duplicates, papers_by_pmid, passage_index) for record in records]
    passed = [result for result in record_results if result["source_grounding_passed"]]
    failed = [result for result in record_results if not result["source_grounding_passed"]]

    return {
        "generated_at": generated_at,
        "validator": "source_grounding_v1",
        "note": (
            "A passing record has valid structure and a supporting_text quote located in the cited passage. "
            "It is not scientifically_verified and still requires human review."
        ),
        "counts": {
            "records": len(record_results),
            "source_grounding_passed": len(passed),
            "source_grounding_failed": len(failed),
            "errors": sum(len(result["errors"]) for result in record_results),
            "warnings": sum(len(result["warnings"]) for result in record_results),
        },
        "records": record_results,
    }


def main():
    parser = argparse.ArgumentParser(description="Validate extracted records against retrieved source passages.")
    parser.add_argument("--records", required=True, help="Extracted records JSON: a list, or an object with 'records'.")
    parser.add_argument("--corpus", required=True, help="Retrieved corpus directory containing papers/PMID*.json.")
    parser.add_argument("--out", required=True, help="Where to write the validation report JSON.")
    args = parser.parse_args()

    records_path = resolve_path(args.records)
    corpus_dir = resolve_path(args.corpus)
    out_path = resolve_path(args.out)
    report = validate_records(
        load_json(records_path),
        corpus_dir,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    report["records_path"] = str(records_path)
    report["corpus_path"] = str(corpus_dir)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")

    counts = report["counts"]
    print(
        f"{counts['records']} records: {counts['source_grounding_passed']} source-grounded, "
        f"{counts['source_grounding_failed']} failed, {counts['warnings']} warning(s)"
    )
    print("wrote", out_path)


if __name__ == "__main__":
    main()
