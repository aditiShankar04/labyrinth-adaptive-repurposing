"""Generate a cited Markdown evidence report for scientist review.

The report combines candidate extraction records, source-grounding validation,
and optional automated judge output. It never approves evidence, modifies
records, updates scenarios, or creates planner inputs.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

try:
    from evidence_extraction.bridge import get_records, load_json
except ModuleNotFoundError:  # Allows direct execution: python3 evidence_extraction/report.py
    from bridge import get_records, load_json


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DISCLAIMER = (
    "Draft evidence report for scientist review. Quote grounding and automated review do not establish "
    "scientific correctness, study quality, or support for clinical use."
)
CONCERN_JUDGMENTS = {"unsupported_by_passage", "contradicted_by_passage", "insufficient_context"}


class ReportError(Exception):
    pass


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)


def index_by_record_id(items, label):
    index = {}
    for item in items:
        record_id = item.get("record_id")
        if not record_id:
            raise ReportError(f"{label} entry missing record_id")
        if record_id in index:
            raise ReportError(f"duplicate record_id in {label}: {record_id}")
        index[record_id] = item
    return index


def format_value(value):
    if value is None or value == "":
        return "not reported"
    if isinstance(value, (dict, list)):
        return "`" + json.dumps(value, ensure_ascii=False, sort_keys=True) + "`"
    return str(value)


def format_errors(errors):
    if not errors:
        return "none"
    return "; ".join(f"{item.get('code', 'error')}: {item.get('message', '')}" for item in errors)


def validation_status(validation):
    if validation is None:
        return "not evaluated"
    if validation.get("source_grounding_passed"):
        return "passed quote-grounding checks"
    return "failed quote-grounding checks"


def judge_status(judge):
    if judge is None:
        return "not evaluated"
    if judge.get("status") == "error":
        return f"error: {judge.get('error_code', 'unknown')} - {judge.get('message', '')}"
    return judge.get("status") or "not evaluated"


def judge_lines(judge):
    if judge is None:
        return ["- Automated interpretation review: not evaluated"]

    lines = [f"- Automated interpretation review: {judge_status(judge)}"]
    field_judgments = judge.get("field_judgments") or {}
    if field_judgments:
        lines.append("- Field-level review:")
        for field, result in sorted(field_judgments.items()):
            judgment = result.get("judgment", "not evaluated")
            explanation = result.get("explanation") or ""
            if judgment in CONCERN_JUDGMENTS:
                lines.append(f"  - {field}: {judgment} — {explanation}")
            else:
                lines.append(f"  - {field}: {judgment}")

    if judge.get("status") == "error":
        lines.append("- Judge error shown for review; this is not acceptance or rejection of the record.")

    return lines


def build_report(records_document, validation_document, judge_document=None, generated_at=None):
    records = get_records(records_document)
    record_index = index_by_record_id(records, "candidate records")
    validation_index = index_by_record_id(validation_document.get("records", []), "validation report")
    judge_index = index_by_record_id(judge_document.get("records", []), "judge report") if judge_document else {}
    unknown_validation_ids = sorted(set(validation_index) - set(record_index))
    unknown_judge_ids = sorted(set(judge_index) - set(record_index))
    if unknown_validation_ids:
        raise ReportError("validation report contains unknown record_id(s): " + ", ".join(unknown_validation_ids))
    if unknown_judge_ids:
        raise ReportError("judge report contains unknown record_id(s): " + ", ".join(unknown_judge_ids))

    lines = [
        "# Draft Evidence Report",
        "",
        f"Generated: {generated_at}",
        "",
        f"> {DISCLAIMER}",
        "",
        "This report preserves all candidate records, including failed or unreviewed records. It does not approve evidence, infer costs, assign confidence, recommend planner actions, or modify scientific state.",
        "",
        "## Review Status Definitions",
        "",
        "- Source grounding: exact quote/provenance checks from `validate.py`.",
        "- Automated interpretation review: optional field-support review from `judge.py`.",
        "- Human scientific approval: not performed in this report.",
        "",
        "## Candidate Records",
        "",
    ]

    for index, record in enumerate(records, start=1):
        record_id = record.get("record_id")
        validation = validation_index.get(record_id)
        judge = judge_index.get(record_id)
        lines.extend([
            f"### {index}. {record_id}",
            "",
            f"- PMID: {format_value(record.get('pmid'))}",
            f"- PMCID: {format_value(record.get('pmcid'))}",
            f"- Passage ID: {format_value(record.get('passage_id'))}",
            f"- Intervention: {format_value(record.get('intervention'))}",
            f"- Biological model: {format_value(record.get('biological_model'))}",
            f"- Experiment: {format_value(record.get('experiment'))}",
            f"- Endpoint: {format_value(record.get('endpoint'))}",
        ])
        if "conditions" in record:
            lines.append(f"- Conditions: {format_value(record.get('conditions'))}")
        lines.extend([
            f"- Extracted finding: {format_value(record.get('finding'))}",
            f"- Outcome label (extracted label, not approval): {format_value(record.get('outcome_label'))}",
            f"- Source grounding status: {validation_status(validation)}",
            f"- Validation errors: {format_errors(validation.get('errors', [])) if validation else 'not evaluated'}",
            *judge_lines(judge),
            "",
            "Supporting quote:",
            "",
            "```text",
            format_value(record.get("supporting_text")),
            "```",
            "",
        ])

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate a Markdown evidence report for scientist review.")
    parser.add_argument("--records", required=True, help="Candidate records JSON.")
    parser.add_argument("--validation-report", required=True, help="validate.py report JSON.")
    parser.add_argument("--judge-report", help="Optional judge.py report JSON.")
    parser.add_argument("--out", required=True, help="Where to write evidence_report.md.")
    args = parser.parse_args()

    try:
        report = build_report(
            load_json(resolve_path(args.records)),
            load_json(resolve_path(args.validation_report)),
            load_json(resolve_path(args.judge_report)) if args.judge_report else None,
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
    except ReportError as error:
        raise SystemExit(str(error)) from error

    out_path = resolve_path(args.out)
    write_text(out_path, report)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
