"""Evaluate extracted records against human-reviewed passage annotations.

This module does not judge scientific equivalence automatically. It prepares a
worksheet for human one-to-one matching, then scores only completed human review
decisions. Quote grounding remains separate from extraction correctness.
"""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIELD_NAMES = ["intervention", "biological_model", "endpoint", "outcome_label", "finding"]
FIELD_JUDGMENTS = {"correct", "incorrect", "not_assessable"}


class EvaluationError(Exception):
    pass


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path, payload, overwrite=False):
    if path.exists() and not overwrite:
        raise EvaluationError(f"output already exists: {path}; pass --overwrite to replace it")

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")


def get_records(records_document):
    if isinstance(records_document, list):
        return records_document

    return records_document.get("records", [])


def safe_id(value):
    return re.sub(r"[^A-Za-z0-9]+", "-", str(value)).strip("-").lower() or "item"


def reference_finding_id(annotation, finding, index):
    if finding.get("finding_id"):
        return finding["finding_id"]

    return f"ref-{annotation.get('pmid')}-{safe_id(annotation.get('passage_id'))}-{index:02d}"


def normalize_references(reference_document):
    references = []
    seen_ids = set()

    for annotation in reference_document.get("passage_annotations", []):
        pmid = annotation.get("pmid")
        passage_id = annotation.get("passage_id")
        findings = annotation.get("findings", []) or []

        for index, finding in enumerate(findings, start=1):
            if not any(finding.get(field) for field in FIELD_NAMES + ["experiment", "supporting_text"]):
                continue

            finding_id = reference_finding_id(annotation, finding, index)
            if finding_id in seen_ids:
                raise EvaluationError(f"duplicate reference finding ID: {finding_id}")

            seen_ids.add(finding_id)
            references.append({
                "finding_id": finding_id,
                "pmid": pmid,
                "passage_id": passage_id,
                "intervention": finding.get("intervention"),
                "biological_model": finding.get("biological_model"),
                "experiment": finding.get("experiment"),
                "endpoint": finding.get("endpoint"),
                "finding": finding.get("finding"),
                "outcome_label": finding.get("outcome_label"),
                "supporting_text": finding.get("supporting_text"),
                "reviewer_notes": finding.get("reviewer_notes"),
            })

    return references


def normalize_predictions(records_document):
    predictions = []
    seen_ids = set()

    for record in get_records(records_document):
        record_id = record.get("record_id")
        if not record_id:
            raise EvaluationError("prediction is missing record_id")
        if record_id in seen_ids:
            raise EvaluationError(f"duplicate prediction record_id: {record_id}")

        seen_ids.add(record_id)
        predictions.append({
            "record_id": record_id,
            "pmid": record.get("pmid"),
            "pmcid": record.get("pmcid"),
            "passage_id": record.get("passage_id"),
            "intervention": record.get("intervention"),
            "biological_model": record.get("biological_model"),
            "experiment": record.get("experiment"),
            "endpoint": record.get("endpoint"),
            "finding": record.get("finding"),
            "outcome_label": record.get("outcome_label"),
            "supporting_text": record.get("supporting_text"),
        })

    return predictions


def group_key(item):
    return item.get("pmid"), item.get("passage_id")


def prepare_review(predictions_document, references_document, generated_at=None):
    predictions = normalize_predictions(predictions_document)
    references = normalize_references(references_document)
    groups = {}

    for prediction in predictions:
        groups.setdefault(group_key(prediction), {"predictions": [], "reference_findings": []})["predictions"].append(prediction)

    for reference in references:
        groups.setdefault(group_key(reference), {"predictions": [], "reference_findings": []})["reference_findings"].append(reference)

    passages = []
    for (pmid, passage_id), group in sorted(groups.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
        passages.append({
            "pmid": pmid,
            "passage_id": passage_id,
            "predictions": sorted(group["predictions"], key=lambda item: item["record_id"]),
            "reference_findings": sorted(group["reference_findings"], key=lambda item: item["finding_id"]),
            "review": {
                "review_complete": False,
                "matches": [
                    {
                        "prediction_record_id": "",
                        "reference_finding_id": "",
                        "field_judgments": {field: "" for field in FIELD_NAMES},
                        "reviewer_notes": "",
                    }
                ],
                "unmatched_prediction_record_ids": [],
                "unmatched_reference_finding_ids": [],
                "reviewer_notes": "",
            },
        })

    return {
        "generated_at": generated_at,
        "worksheet_type": "extraction_matching_review_v1",
        "note": (
            "Human reviewers must decide one-to-one matches. A match means the same underlying experimental "
            "finding, even if wording differs or fields are wrong. Field correctness is judged separately."
        ),
        "reference_id_convention": (
            "If an annotation finding has finding_id, that ID is used. Otherwise the evaluator derives "
            "ref-<pmid>-<passage_id-slug>-<1-based-index> from the annotation order."
        ),
        "field_judgment_labels": sorted(FIELD_JUDGMENTS),
        "passages": passages,
    }


def index_by_id(items, id_field, label):
    indexed = {}
    for item in items:
        item_id = item.get(id_field)
        if not item_id:
            raise EvaluationError(f"{label} item is missing {id_field}")
        if item_id in indexed:
            raise EvaluationError(f"duplicate {label} ID: {item_id}")
        indexed[item_id] = item
    return indexed


def metric(numerator, denominator):
    if denominator == 0:
        return None
    return numerator / denominator


def summarize_validation_report(validation_document, prediction_ids):
    records = validation_document.get("records", [])
    validation_ids = {record.get("record_id") for record in records if record.get("record_id")}
    unknown_ids = sorted(validation_ids - prediction_ids)

    if unknown_ids:
        raise EvaluationError("validation report contains unknown record_id(s): " + ", ".join(unknown_ids))

    return {
        "records": len(records),
        "source_grounding_passed": validation_document.get("counts", {}).get("source_grounding_passed"),
        "source_grounding_failed": validation_document.get("counts", {}).get("source_grounding_failed"),
        "missing_prediction_record_ids": sorted(prediction_ids - validation_ids),
    }


def score_review(predictions_document, references_document, worksheet, validation_document=None, generated_at=None):
    predictions = normalize_predictions(predictions_document)
    references = normalize_references(references_document)
    prediction_by_id = index_by_id(predictions, "record_id", "prediction")
    reference_by_id = index_by_id(references, "finding_id", "reference")
    all_prediction_ids = set(prediction_by_id)
    all_reference_ids = set(reference_by_id)
    matched_prediction_ids = set()
    matched_reference_ids = set()
    unmatched_prediction_ids = set()
    unmatched_reference_ids = set()
    field_counts = {field: {"correct": 0, "incorrect": 0, "not_assessable": 0} for field in FIELD_NAMES}

    for passage in worksheet.get("passages", []):
        review = passage.get("review", {})
        if not review.get("review_complete"):
            raise EvaluationError(f"incomplete review for passage {passage.get('pmid')} / {passage.get('passage_id')}")

        passage_key = (passage.get("pmid"), passage.get("passage_id"))
        passage_prediction_ids = {item.get("record_id") for item in passage.get("predictions", []) if item.get("record_id")}
        passage_reference_ids = {item.get("finding_id") for item in passage.get("reference_findings", []) if item.get("finding_id")}

        if not passage_prediction_ids.issubset(all_prediction_ids):
            raise EvaluationError("worksheet contains unknown prediction ID(s)")
        if not passage_reference_ids.issubset(all_reference_ids):
            raise EvaluationError("worksheet contains unknown reference ID(s)")

        for match in review.get("matches", []):
            prediction_id = match.get("prediction_record_id")
            reference_id = match.get("reference_finding_id")
            if not prediction_id and not reference_id:
                continue
            if prediction_id not in prediction_by_id:
                raise EvaluationError(f"unknown prediction_record_id in match: {prediction_id}")
            if reference_id not in reference_by_id:
                raise EvaluationError(f"unknown reference_finding_id in match: {reference_id}")
            if prediction_id in matched_prediction_ids:
                raise EvaluationError(f"prediction matched more than once: {prediction_id}")
            if reference_id in matched_reference_ids:
                raise EvaluationError(f"reference finding matched more than once: {reference_id}")
            if group_key(prediction_by_id[prediction_id]) != passage_key or group_key(reference_by_id[reference_id]) != passage_key:
                raise EvaluationError(f"cross-passage match is not allowed: {prediction_id} -> {reference_id}")

            matched_prediction_ids.add(prediction_id)
            matched_reference_ids.add(reference_id)
            judgments = match.get("field_judgments", {})
            for field in FIELD_NAMES:
                judgment = judgments.get(field)
                if judgment not in FIELD_JUDGMENTS:
                    raise EvaluationError(f"invalid or missing field judgment for {field} in match {prediction_id} -> {reference_id}")
                field_counts[field][judgment] += 1

        for prediction_id in review.get("unmatched_prediction_record_ids", []):
            if prediction_id not in prediction_by_id:
                raise EvaluationError(f"unknown prediction_record_id in unmatched list: {prediction_id}")
            if group_key(prediction_by_id[prediction_id]) != passage_key:
                raise EvaluationError(f"unmatched prediction listed under wrong passage: {prediction_id}")
            if prediction_id in unmatched_prediction_ids:
                raise EvaluationError(f"duplicate unmatched prediction ID: {prediction_id}")
            unmatched_prediction_ids.add(prediction_id)

        for reference_id in review.get("unmatched_reference_finding_ids", []):
            if reference_id not in reference_by_id:
                raise EvaluationError(f"unknown unmatched reference_finding_id: {reference_id}")
            if group_key(reference_by_id[reference_id]) != passage_key:
                raise EvaluationError(f"unmatched reference listed under wrong passage: {reference_id}")
            if reference_id in unmatched_reference_ids:
                raise EvaluationError(f"duplicate unmatched reference ID: {reference_id}")
            unmatched_reference_ids.add(reference_id)

        covered_prediction_ids = matched_prediction_ids.union(unmatched_prediction_ids)
        covered_reference_ids = matched_reference_ids.union(unmatched_reference_ids)
        missing_predictions = passage_prediction_ids - covered_prediction_ids
        missing_references = passage_reference_ids - covered_reference_ids
        if missing_predictions:
            raise EvaluationError("unreviewed prediction(s): " + ", ".join(sorted(missing_predictions)))
        if missing_references:
            raise EvaluationError("unreviewed reference finding(s): " + ", ".join(sorted(missing_references)))

    if matched_prediction_ids.intersection(unmatched_prediction_ids):
        raise EvaluationError("prediction cannot be both matched and unmatched")
    if matched_reference_ids.intersection(unmatched_reference_ids):
        raise EvaluationError("reference cannot be both matched and unmatched")
    if all_prediction_ids - matched_prediction_ids - unmatched_prediction_ids:
        raise EvaluationError("prediction(s) absent from completed review: " + ", ".join(sorted(all_prediction_ids - matched_prediction_ids - unmatched_prediction_ids)))
    if all_reference_ids - matched_reference_ids - unmatched_reference_ids:
        raise EvaluationError("reference finding(s) absent from completed review: " + ", ".join(sorted(all_reference_ids - matched_reference_ids - unmatched_reference_ids)))

    tp = len(matched_prediction_ids)
    fp = len(unmatched_prediction_ids)
    fn = len(unmatched_reference_ids)
    precision = metric(tp, tp + fp)
    recall = metric(tp, tp + fn)
    f1 = metric(2 * tp, (2 * tp) + fp + fn)
    field_metrics = {}
    for field, counts in field_counts.items():
        denominator = counts["correct"] + counts["incorrect"]
        field_metrics[field] = {
            **counts,
            "assessable_denominator": denominator,
            "accuracy": metric(counts["correct"], denominator),
            "accuracy_note": None if denominator else "undefined: no assessable judgments",
        }

    report = {
        "generated_at": generated_at,
        "evaluation_type": "human_reviewed_extraction_pilot_v1",
        "note": (
            "Metrics evaluate extraction on supplied passages after explicit human matching. They do not evaluate "
            "PubMed coverage, passage retrieval quality, source-grounding as scientific verification, or generalization."
        ),
        "finding_metrics": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "precision_note": None if precision is not None else "undefined: TP + FP is zero",
            "recall_note": None if recall is not None else "undefined: TP + FN is zero",
            "f1_note": None if f1 is not None else "undefined: 2TP + FP + FN is zero",
        },
        "field_metrics": field_metrics,
        "matched_prediction_record_ids": sorted(matched_prediction_ids),
        "unmatched_prediction_record_ids": sorted(unmatched_prediction_ids),
        "matched_reference_finding_ids": sorted(matched_reference_ids),
        "unmatched_reference_finding_ids": sorted(unmatched_reference_ids),
    }

    if validation_document is not None:
        report["source_grounding_summary"] = summarize_validation_report(validation_document, all_prediction_ids)

    return report


def main():
    parser = argparse.ArgumentParser(description="Prepare and score human-reviewed extraction evaluation worksheets.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-review", help="Create a blank matching worksheet for human review.")
    prepare.add_argument("--predictions", required=True, help="Model prediction records JSON.")
    prepare.add_argument("--references", required=True, help="Completed human reference annotations JSON.")
    prepare.add_argument("--out", required=True, help="Where to write the matching worksheet.")
    prepare.add_argument("--overwrite", action="store_true", help="Allow replacing an existing worksheet.")

    score = subparsers.add_parser("score-review", help="Score a completed human matching worksheet.")
    score.add_argument("--predictions", required=True, help="Model prediction records JSON.")
    score.add_argument("--references", required=True, help="Completed human reference annotations JSON.")
    score.add_argument("--review", required=True, help="Completed matching worksheet JSON.")
    score.add_argument("--out", required=True, help="Where to write the evaluation report.")
    score.add_argument("--validation-report", help="Optional validate.py report for separate source-grounding summary.")
    score.add_argument("--overwrite", action="store_true", help="Allow replacing an existing report.")
    args = parser.parse_args()

    try:
        if args.command == "prepare-review":
            worksheet = prepare_review(
                load_json(resolve_path(args.predictions)),
                load_json(resolve_path(args.references)),
                generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            write_json(resolve_path(args.out), worksheet, overwrite=args.overwrite)
            print("wrote", resolve_path(args.out))
        elif args.command == "score-review":
            validation_document = load_json(resolve_path(args.validation_report)) if args.validation_report else None
            report = score_review(
                load_json(resolve_path(args.predictions)),
                load_json(resolve_path(args.references)),
                load_json(resolve_path(args.review)),
                validation_document=validation_document,
                generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            write_json(resolve_path(args.out), report, overwrite=args.overwrite)
            metrics = report["finding_metrics"]
            print(f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']}")
            print("wrote", resolve_path(args.out))
    except EvaluationError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
