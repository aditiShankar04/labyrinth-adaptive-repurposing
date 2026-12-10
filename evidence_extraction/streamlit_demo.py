"""Small Streamlit-demo orchestration helpers for the evidence pipeline.

The helpers keep the UI thin and make the pipeline testable without live API
calls. They reuse the existing retrieval, passage-ranking, extraction,
validation, judge, and report modules rather than changing their prompts or
schemas.
"""

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from evidence_extraction import extract, judge, passage_retrieve, report, retrieve, validate


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_RUNS_DIR = PROJECT_ROOT / "evidence_extraction" / "demo_runs"
DEFAULT_MODEL = "qwen/qwen3.8-27b"
SAVED_DEVELOPMENT_RUN_DIR = DEMO_RUNS_DIR / "20261210T163550Z_propranolol_infantile-hemangioma_f11c9876_combined_after_recovery"
RECOVERY_BACKOFF_SECONDS = [30, 60, 120, 180]
RECOVERY_MAX_RETRIES = 4
RECOVERY_MAX_RETRY_AFTER_SECONDS = 300


@dataclass(frozen=True)
class DemoConfig:
    drug: str
    disease: str
    question: str
    topic_keywords: str = ""
    max_papers: int = 5
    max_passages: int = 8
    include_judge: bool = False
    model: str = DEFAULT_MODEL
    normalization: str = "biomedical"
    require_full_text: bool = False
    include_reviews: bool = False


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_slug(value):
    return "-".join("".join(ch.lower() if ch.isalnum() else " " for ch in str(value)).split())[:60] or "run"


def create_run_dir(config, base_dir=DEMO_RUNS_DIR):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}_{safe_slug(config.drug)}_{safe_slug(config.disease)}_{uuid.uuid4().hex[:8]}"
    run_dir = Path(base_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def build_pubmed_query(drug, disease, topic_keywords="", require_full_text=False):
    parts = [part.strip() for part in (drug, disease) if part and part.strip()]
    if topic_keywords and topic_keywords.strip():
        parts.append(topic_keywords.strip())
    if require_full_text:
        parts.append('"pubmed pmc"[sb]')

    return " AND ".join(f"({part})" for part in parts)


def build_passage_query(drug, disease, question):
    return " ".join(part.strip() for part in (drug, disease, question) if part and part.strip())


def retry_after_seconds(headers, now=None):
    value = headers.get("Retry-After") if headers else None
    if not value:
        return None

    value = value.strip()
    if value.isdigit():
        return min(int(value), RECOVERY_MAX_RETRY_AFTER_SECONDS)

    try:
        retry_at = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None

    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)

    now = now or datetime.now(timezone.utc)
    return min(max(0, int((retry_at - now).total_seconds())), RECOVERY_MAX_RETRY_AFTER_SECONDS)


class RetryAfterGroqClient(extract.GroqClient):
    """Demo recovery client that preserves extraction prompt/settings but improves 429 pacing."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, max_retries=RECOVERY_MAX_RETRIES, **kwargs)
        self.attempt_log = []

    def _retry_delay(self, err, attempt):
        if isinstance(err, urllib.error.HTTPError) and err.code == 429:
            retry_after = retry_after_seconds(err.headers)
            if retry_after is not None:
                return retry_after, "retry_after"

        index = min(attempt, len(RECOVERY_BACKOFF_SECONDS) - 1)
        return RECOVERY_BACKOFF_SECONDS[index], "bounded_backoff"

    def extract_passage(self, passage_context):
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": extract.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "SOURCE PASSAGE JSON:\n"
                        + json.dumps(passage_context, ensure_ascii=False, indent=2)
                        + "\n\nExtract candidate records from this passage only."
                    ),
                },
            ],
            "temperature": extract.LLM_TEMPERATURE,
            "max_tokens": extract.LLM_MAX_TOKENS,
            "response_format": extract.LLM_RESPONSE_FORMAT,
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": extract.TOOL_NAME,
            },
            method="POST",
        )
        passage_key = {"pmid": passage_context.get("pmid"), "passage_id": passage_context.get("passage_id")}
        last_error = None

        for attempt in range(self.max_retries + 1):
            try:
                response_text = self.fetch_fn(request, self.timeout)
                response = json.loads(response_text)
                choice = response["choices"][0]

                if choice.get("finish_reason") == "length":
                    raise extract.ExtractionError("TRUNCATED_OUTPUT", "model output was truncated")

                self.attempt_log.append({**passage_key, "attempt": attempt + 1, "status": "ok"})
                return choice["message"]["content"]
            except urllib.error.HTTPError as err:
                last_error = err
                self.attempt_log.append({
                    **passage_key,
                    "attempt": attempt + 1,
                    "status": "http_error",
                    "http_status": err.code,
                    "retry_after": err.headers.get("Retry-After") if err.headers else None,
                })
                if err.code not in (429, 500, 502, 503, 504):
                    raise extract.ExtractionError("HTTP_ERROR", f"Groq HTTP error {err.code}")
            except (urllib.error.URLError, TimeoutError) as err:
                last_error = err
                self.attempt_log.append({**passage_key, "attempt": attempt + 1, "status": "transport_error", "message": str(err)})
            except (KeyError, IndexError, json.JSONDecodeError) as err:
                raise extract.ExtractionError("MALFORMED_API_RESPONSE", "Groq response did not match expected chat format") from err
            except extract.ExtractionError:
                raise

            if attempt < self.max_retries:
                delay, delay_source = self._retry_delay(last_error, attempt)
                self.attempt_log[-1]["retry_delay_seconds"] = delay
                self.attempt_log[-1]["retry_delay_source"] = delay_source
                self.sleep_fn(delay)

        raise extract.ExtractionError("API_ERROR", f"Groq request failed after {self.max_retries + 1} attempts: {last_error}")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_candidate_records(records_document):
    if not records_document:
        return []
    if isinstance(records_document, list):
        return records_document
    return records_document.get("records", []) or []


def index_by_record_id(document):
    return {
        item.get("record_id"): item
        for item in (document or {}).get("records", [])
        if item.get("record_id")
    }


def summarize_judge_entry(judge_entry):
    if not judge_entry:
        return {"status": "Not evaluated", "issues": []}
    if judge_entry.get("status") == "error":
        return {
            "status": f"Error: {judge_entry.get('error_code', 'unknown')}",
            "issues": [judge_entry.get("message") or "Judge review error"],
        }
    status = judge_entry.get("status") or "Not evaluated"
    issues = []
    for field, result in sorted((judge_entry.get("field_judgments") or {}).items()):
        judgment = result.get("judgment")
        explanation = result.get("explanation") or ""
        if judgment in {"unsupported_by_passage", "contradicted_by_passage", "insufficient_context"}:
            issues.append(f"{field}: {judgment}" + (f" — {explanation}" if explanation else ""))
    return {"status": status, "issues": issues}


def summarize_validation_entry(validation_entry):
    if not validation_entry:
        return {"status": "Not evaluated", "errors": [], "warnings": []}
    errors = validation_entry.get("errors") or []
    warnings = validation_entry.get("warnings") or []
    if validation_entry.get("source_grounding_passed"):
        status = "Passed"
    else:
        status = "Failed"
    return {"status": status, "errors": errors, "warnings": warnings}


def readable_validation_messages(items, empty_message):
    if not items:
        return [empty_message]
    messages = []
    for item in items:
        code = item.get("code") or "NOTICE"
        message = item.get("message") or "No message provided"
        messages.append(f"{code}: {message}")
    return messages


def readable_warning_summary(validation_document):
    if not validation_document:
        return []
    counts = {}
    for record in validation_document.get("records", []):
        for warning in record.get("warnings", []) or []:
            key = (warning.get("code") or "WARNING", warning.get("message") or "No message provided")
            counts[key] = counts.get(key, 0) + 1
    summaries = []
    for (code, message), count in sorted(counts.items()):
        if code == "MISSING_OPTIONAL_FIELD" and message.endswith(" is not reported"):
            field = message.removesuffix(" is not reported").replace("_", " ")
            summaries.append(f"{field.capitalize()} is missing from {count} extracted record{'s' if count != 1 else ''}.")
        else:
            summaries.append(f"{code}: {message} ({count} record{'s' if count != 1 else ''}).")
    return summaries


def readable_conditions(conditions):
    if not conditions:
        return []
    if isinstance(conditions, dict):
        return [(str(key).replace("_", " "), value) for key, value in conditions.items()]
    return [("conditions", conditions)]


def presentation_overview(records_document, validation_document=None, judge_document=None, coverage=None):
    records = get_candidate_records(records_document)
    validation_index = index_by_record_id(validation_document)
    if validation_document is None:
        quote_checks = {"passed": None, "failed": None, "not_evaluated": len(records)}
    else:
        passed = 0
        failed = 0
        for record in records:
            validation_entry = validation_index.get(record.get("record_id"))
            if not validation_entry:
                continue
            if validation_entry.get("source_grounding_passed"):
                passed += 1
            else:
                failed += 1
        quote_checks = {
            "passed": passed,
            "failed": failed,
            "not_evaluated": len(records) - passed - failed,
        }

    return {
        "candidate_findings": len(records),
        "source_papers_represented": len({record.get("pmid") for record in records if record.get("pmid")}),
        "quote_checks": quote_checks,
        "coverage": coverage,
    }


def presentation_cards(records_document, validation_document=None, judge_document=None):
    records = get_candidate_records(records_document)
    validation_index = index_by_record_id(validation_document)
    judge_index = index_by_record_id(judge_document)
    cards = []
    for index, record in enumerate(records, start=1):
        record_id = record.get("record_id")
        validation_summary = summarize_validation_entry(validation_index.get(record_id))
        judge_summary = summarize_judge_entry(judge_index.get(record_id))
        cards.append({
            "index": index,
            "record": record,
            "validation": validation_summary,
            "judge": judge_summary,
        })
    return cards


def _single_existing_file(run_dir, patterns, label):
    matches = []
    for pattern in patterns:
        matches.extend(sorted(Path(run_dir).glob(pattern)))
    unique = []
    seen = set()
    for match in matches:
        if match not in seen and match.exists():
            unique.append(match)
            seen.add(match)

    if not unique:
        raise FileNotFoundError(f"missing {label} in saved development run: {run_dir}")
    if len(unique) > 1:
        names = ", ".join(path.name for path in unique)
        raise FileExistsError(f"multiple {label} files found in saved development run: {names}")
    return unique[0]


def load_saved_development_run(run_dir=SAVED_DEVELOPMENT_RUN_DIR):
    """Load an existing combined demo run without invoking any pipeline steps."""

    run_dir = Path(run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"saved development run directory does not exist: {run_dir}")

    report_path = _single_existing_file(run_dir, ["*evidence_report*.md"], "Markdown evidence report")
    provenance_path = _single_existing_file(run_dir, ["*passage_provenance*.json", "*provenance*.json"], "provenance metadata")
    candidate_paths = sorted(run_dir.glob("*candidate_records*.json"))
    validation_paths = sorted(run_dir.glob("*validation_report*.json"))
    provenance = load_json(provenance_path)
    run_config = None

    original_run = provenance.get("inputs", {}).get("original_run")
    if original_run:
        config_path = PROJECT_ROOT / original_run / "run_config.json"
        if config_path.exists():
            run_config = load_json(config_path)

    validation = load_json(validation_paths[0]) if validation_paths else None
    candidates = load_json(candidate_paths[0]) if candidate_paths else None
    return {
        "run_dir": run_dir,
        "report_path": report_path,
        "report_text": report_path.read_text(encoding="utf-8"),
        "provenance_path": provenance_path,
        "provenance": provenance,
        "run_config": run_config,
        "candidate_path": candidate_paths[0] if candidate_paths else None,
        "candidate_text": candidate_paths[0].read_text(encoding="utf-8") if candidate_paths else None,
        "candidate_count": len(candidates.get("records", [])) if candidates else None,
        "validation_path": validation_paths[0] if validation_paths else None,
        "validation": validation,
    }


def extraction_coverage(extraction_report):
    passages = extraction_report.get("passages", [])
    failed = [passage for passage in passages if passage.get("status") != "ok"]
    successful = [passage for passage in passages if passage.get("status") == "ok"]
    empty = [passage for passage in successful if passage.get("candidate_count") == 0]
    return {
        "selected_passages": len(passages),
        "successfully_processed_passages": len(successful),
        "successful_empty_extractions": len(empty),
        "failed_passages": len(failed),
        "partial": bool(failed),
        "failures": [
            {
                "pmid": passage.get("pmid"),
                "passage_id": passage.get("passage_id"),
                "error_code": passage.get("error_code"),
                "message": passage.get("message"),
            }
            for passage in failed
        ],
    }


def coverage_markdown(coverage):
    title = "Partial — extraction failures: Draft evidence report for scientist review" if coverage["partial"] else "Draft evidence report for scientist review"
    lines = [
        f"# {title}",
        "",
        "## Extraction Coverage",
        "",
        f"- Selected passages: {coverage['selected_passages']}",
        f"- Successfully processed passages: {coverage['successfully_processed_passages']}",
        f"- Successful empty extractions: {coverage['successful_empty_extractions']}",
        f"- Failed passages: {coverage['failed_passages']}",
    ]
    if coverage["failures"]:
        lines.extend(["", "Failed passages are operational failures, not evidence of absence:"])
        for failure in coverage["failures"]:
            lines.append(f"- PMID {failure['pmid']} / {failure['passage_id']}: {failure['error_code']} — {failure['message']}")
    lines.extend(["", "---", ""])
    return "\n".join(lines)


def build_demo_report(candidates, validation_report, extraction_report, judge_report=None, generated_at=None):
    markdown = report.build_report(candidates, validation_report, judge_report, generated_at=generated_at)
    return coverage_markdown(extraction_coverage(extraction_report)) + markdown


def make_selected_corpus(retrieved_corpus_dir, selected_passage_results, out_dir):
    """Create a source-only corpus containing only selected passages."""

    out_dir = Path(out_dir)
    papers_dir = out_dir / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)
    grouped = {}
    seen = set()

    for passage in selected_passage_results:
        key = (passage["pmid"], passage["passage_id"])
        if key in seen:
            continue

        seen.add(key)
        grouped.setdefault(passage["pmid"], []).append(passage)

    source_mappings = []
    for pmid, selected in grouped.items():
        source_path = Path(retrieved_corpus_dir) / "papers" / f"PMID{pmid}.json"
        paper = load_json(source_path)
        selected_ids = {item["passage_id"] for item in selected}
        original_passages = [passage for passage in paper.get("passages", []) if passage.get("passage_id") in selected_ids]

        if len(original_passages) != len(selected_ids):
            found = {passage.get("passage_id") for passage in original_passages}
            missing = sorted(selected_ids - found)
            raise ValueError(f"selected passage(s) missing from source paper PMID {pmid}: {missing}")

        by_id = {item["passage_id"]: item for item in selected}
        for passage in original_passages:
            selected_text = by_id[passage["passage_id"]]["text"]
            if passage.get("text") != selected_text:
                raise ValueError(f"selected passage text mismatch for PMID {pmid} / {passage['passage_id']}")

        paper_subset = dict(paper)
        paper_subset["passages"] = original_passages
        write_json(papers_dir / f"PMID{pmid}.json", paper_subset)

        for passage in original_passages:
            source_mappings.append({
                "pmid": pmid,
                "pmcid": paper.get("pmcid"),
                "passage_id": passage.get("passage_id"),
                "source_paper": str(source_path),
            })

    manifest = {
        "created_at": utc_timestamp(),
        "description": "Source-only selected-passage corpus for the Streamlit evidence demo.",
        "passage_count": len(seen),
        "paper_count": len(grouped),
        "source_mappings": source_mappings,
        "note": "Contains only paper metadata and selected source passages. It does not include human reference annotations, expected labels, planner inputs, or scenario state.",
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def failed_passages_from_report(extraction_report):
    return [passage for passage in extraction_report.get("passages", []) if passage.get("status") != "ok"]


def make_failed_passage_corpus(original_run_dir, failed_passages, out_dir):
    original_run_dir = Path(original_run_dir)
    selected_corpus_dir = original_run_dir / "selected_corpus"
    out_dir = Path(out_dir)
    papers_dir = out_dir / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)
    grouped = {}
    for passage in failed_passages:
        grouped.setdefault(passage["pmid"], set()).add(passage["passage_id"])

    source_mappings = []
    for pmid, passage_ids in grouped.items():
        source_path = selected_corpus_dir / "papers" / f"PMID{pmid}.json"
        paper = load_json(source_path)
        selected = [passage for passage in paper.get("passages", []) if passage.get("passage_id") in passage_ids]
        if len(selected) != len(passage_ids):
            found = {passage.get("passage_id") for passage in selected}
            raise ValueError(f"failed passage(s) missing from selected corpus PMID {pmid}: {sorted(passage_ids - found)}")
        paper_subset = dict(paper)
        paper_subset["passages"] = selected
        write_json(papers_dir / f"PMID{pmid}.json", paper_subset)
        for passage in selected:
            source_mappings.append({"pmid": pmid, "passage_id": passage["passage_id"], "source_paper": str(source_path)})

    manifest = {
        "created_at": utc_timestamp(),
        "description": "Source-only recovery corpus for failed Streamlit demo extraction passages.",
        "passage_count": sum(len(ids) for ids in grouped.values()),
        "paper_count": len(grouped),
        "source_mappings": source_mappings,
        "note": "Contains only source passages from operationally failed selected passages. Original successful passages are not rerun.",
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def prepare_recovery_run(original_run_dir, base_dir=None):
    original_run_dir = Path(original_run_dir)
    extraction_report = load_json(original_run_dir / "extraction_report.json")
    failed = failed_passages_from_report(extraction_report)
    if not failed:
        return {"status": "no_failed_passages", "original_run_dir": original_run_dir}

    base_dir = Path(base_dir) if base_dir else original_run_dir.parent
    recovery_dir = base_dir / f"{original_run_dir.name}_recovery_{uuid.uuid4().hex[:8]}"
    recovery_dir.mkdir(parents=True, exist_ok=False)
    recovery_corpus = recovery_dir / "selected_corpus_failed"
    corpus_manifest = make_failed_passage_corpus(original_run_dir, failed, recovery_corpus)
    metadata = {
        "created_at": utc_timestamp(),
        "status": "prepared_not_run",
        "original_run_dir": str(original_run_dir),
        "failed_passages": failed,
        "prompt_version": extract.PROMPT_VERSION,
        "prompt_sha256": extract.prompt_sha256(),
        "model": load_json(original_run_dir / "run_config.json").get("model", DEFAULT_MODEL),
        "retry_policy": {
            "honor_retry_after": True,
            "fallback_backoff_seconds": RECOVERY_BACKOFF_SECONDS,
            "max_retries_per_passage": RECOVERY_MAX_RETRIES,
            "max_retry_after_seconds": RECOVERY_MAX_RETRY_AFTER_SECONDS,
        },
        "corpus_manifest": corpus_manifest,
    }
    write_json(recovery_dir / "recovery_metadata.json", metadata)
    script = f'''#!/usr/bin/env python3
import json
import os
from pathlib import Path
from evidence_extraction import extract, report, validate
from evidence_extraction.streamlit_demo import RetryAfterGroqClient, build_demo_report, load_json, utc_timestamp, write_json

run_dir = Path(__file__).resolve().parent
corpus_dir = run_dir / "selected_corpus_failed"
model = {metadata['model']!r}
api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    raise SystemExit("GROQ_API_KEY is not set; no recovery extraction was run.")
for name in ["recovery_candidate_records.json", "recovery_extraction_report.json", "recovery_validation_report.json", "recovery_draft_evidence_report.md"]:
    if (run_dir / name).exists():
        raise SystemExit(f"Refusing to overwrite existing recovery output: {{run_dir / name}}")
client = RetryAfterGroqClient(api_key, model)
candidates, extraction_report = extract.extract_records(corpus_dir, model, client, max_passages={len(failed)}, generated_at=utc_timestamp())
extraction_report["recovery_operation"] = {{"original_run_dir": {str(original_run_dir)!r}, "attempt_log": client.attempt_log}}
validation_report = validate.validate_records(candidates, corpus_dir, generated_at=utc_timestamp())
validation_report["records_path"] = str(run_dir / "recovery_candidate_records.json")
validation_report["corpus_path"] = str(corpus_dir)
write_json(run_dir / "recovery_candidate_records.json", candidates)
write_json(run_dir / "recovery_extraction_report.json", extraction_report)
write_json(run_dir / "recovery_validation_report.json", validation_report)
(run_dir / "recovery_draft_evidence_report.md").write_text(build_demo_report(candidates, validation_report, extraction_report, generated_at=utc_timestamp()), encoding="utf-8")
print(f"{{extraction_report['counts']['passages_processed']}} recovery passages processed")
'''
    script_path = recovery_dir / "run_recovery.py"
    script_path.write_text(script, encoding="utf-8")
    script_path.chmod(0o755)
    return {"status": "prepared", "recovery_dir": recovery_dir, "failed_passages": failed, "command": f"python3 {script_path}"}


def combine_run_outputs(original_run_dir, recovery_run_dir, out_dir):
    original_run_dir = Path(original_run_dir)
    recovery_run_dir = Path(recovery_run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    original_report = load_json(original_run_dir / "extraction_report.json")
    original_predictions = load_json(original_run_dir / "candidate_records.json")
    recovery_report = load_json(recovery_run_dir / "recovery_extraction_report.json")
    recovery_predictions = load_json(recovery_run_dir / "recovery_candidate_records.json")

    selected = {}
    for passage in original_report.get("passages", []):
        key = (passage["pmid"], passage["passage_id"])
        if passage.get("status") == "ok":
            selected[key] = {"source_run": "original", **passage}
    original_failed = {(p["pmid"], p["passage_id"]) for p in original_report.get("passages", []) if p.get("status") != "ok"}
    for passage in recovery_report.get("passages", []):
        key = (passage["pmid"], passage["passage_id"])
        if key in original_failed and passage.get("status") == "ok":
            selected[key] = {"source_run": "recovery", **passage}

    records = []
    provenance = []
    for key, passage in selected.items():
        source_doc = original_predictions if passage["source_run"] == "original" else recovery_predictions
        passage_records = [record for record in source_doc.get("records", []) if (record.get("pmid"), record.get("passage_id")) == key]
        records.extend(passage_records)
        provenance.append({"pmid": key[0], "passage_id": key[1], "source_run": passage["source_run"], "candidate_count": len(passage_records), "successful_empty_extraction": len(passage_records) == 0})

    ids = [record.get("record_id") for record in records]
    duplicates = sorted({record_id for record_id in ids if ids.count(record_id) > 1})
    if duplicates:
        raise ValueError(f"duplicate record IDs in combined outputs: {duplicates}")

    combined = {
        "is_mock": False,
        "description": "Combined Streamlit demo records from original successful passages and successful recovery passages.",
        "model": original_predictions.get("model"),
        "prompt_version": original_predictions.get("prompt_version"),
        "prompt_sha256": original_predictions.get("prompt_sha256"),
        "records": records,
    }
    write_json(out_dir / "combined_candidate_records.json", combined)
    write_json(out_dir / "combined_passage_provenance.json", {"created_at": utc_timestamp(), "passages": provenance, "duplicate_record_ids": duplicates})
    validation_report = validate.validate_records(combined, original_run_dir / "selected_corpus", generated_at=utc_timestamp())
    validation_report["records_path"] = str(out_dir / "combined_candidate_records.json")
    validation_report["corpus_path"] = str(original_run_dir / "selected_corpus")
    write_json(out_dir / "combined_validation_report.json", validation_report)
    combined_report = {"passages": [{"pmid": p["pmid"], "passage_id": p["passage_id"], "status": "ok", "candidate_count": p["candidate_count"]} for p in provenance]}
    (out_dir / "combined_draft_evidence_report.md").write_text(build_demo_report(combined, validation_report, combined_report, generated_at=utc_timestamp()), encoding="utf-8")
    return {"combined_dir": out_dir, "records": len(records), "passages": len(provenance)}


def _status(progress, message):
    if progress:
        progress(message)


def run_demo_pipeline(config, run_dir, ncbi_client=None, groq_client_factory=None, judge_client_factory=None,
                      progress=None):
    """Run the demo pipeline once and return paths/counts.

    This function performs live network/API work unless callers inject mocked
    clients. The Streamlit UI calls it only inside a submitted form handler.
    """

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "run_config.json", {
        "created_at": utc_timestamp(),
        "drug": config.drug,
        "disease": config.disease,
        "research_question": config.question,
        "pubmed_topic_keywords": config.topic_keywords,
        "max_papers": config.max_papers,
        "max_passages": config.max_passages,
        "include_judge": config.include_judge,
        "model": config.model,
        "normalization": config.normalization,
        "require_full_text": config.require_full_text,
        "include_reviews": config.include_reviews,
        "boundaries": [
            "Draft evidence report for scientist review.",
            "Quote grounding and LLM review are not scientific approval.",
            "Retrieval is not comprehensive PubMed coverage.",
            "No planner-ready scenario is generated and no scientific state is updated.",
        ],
    })

    pubmed_query = build_pubmed_query(
        config.drug,
        config.disease,
        topic_keywords=config.topic_keywords,
        require_full_text=config.require_full_text,
    )
    passage_query = build_passage_query(config.drug, config.disease, config.question)
    retrieved_corpus_dir = run_dir / "retrieved_corpus"
    selected_corpus_dir = run_dir / "selected_corpus"

    _status(progress, "Retrieving papers from PubMed/PMC")
    ncbi_client = ncbi_client or retrieve.NcbiClient(
        api_key=os.environ.get("NCBI_API_KEY"),
        email=os.environ.get("NCBI_EMAIL"),
    )
    retrieval_result = retrieve.retrieve_corpus(
        ncbi_client,
        query=pubmed_query,
        max_results=config.max_papers,
        require_full_text=config.require_full_text,
        exclude_reviews=not config.include_reviews,
    )
    corpus_manifest = retrieve.write_corpus(
        retrieval_result,
        retrieved_corpus_dir,
        pubmed_query,
        None,
        {
            "require_full_text": config.require_full_text,
            "exclude_reviews": not config.include_reviews,
            "max_results": config.max_papers,
        },
    )

    if not corpus_manifest["included"]:
        status = "no_search_results" if corpus_manifest.get("search_result_count") == 0 else "no_included_papers"
        return {"status": status, "run_dir": run_dir, "corpus_manifest": retrieved_corpus_dir / "manifest.json"}

    _status(progress, "Ranking local passages")
    passage_results = passage_retrieve.retrieve_passages(
        retrieved_corpus_dir,
        passage_query,
        top_k=config.max_passages,
        normalization=config.normalization,
        generated_at=utc_timestamp(),
    )
    selected_passages_path = run_dir / "selected_passages.json"
    write_json(selected_passages_path, passage_results)

    if not passage_results["results"]:
        return {"status": "no_passages", "run_dir": run_dir, "selected_passages": selected_passages_path}

    make_selected_corpus(retrieved_corpus_dir, passage_results["results"], selected_corpus_dir)

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return {"status": "missing_groq_api_key", "run_dir": run_dir, "selected_passages": selected_passages_path}

    _status(progress, "Extracting candidate records")
    groq_client = groq_client_factory(api_key, config.model) if groq_client_factory else extract.GroqClient(api_key, config.model)
    generated_at = utc_timestamp()
    candidates, extraction_report = extract.extract_records(
        selected_corpus_dir,
        config.model,
        groq_client,
        max_passages=len(passage_results["results"]),
        generated_at=generated_at,
    )
    predictions_path = run_dir / "candidate_records.json"
    extraction_report_path = run_dir / "extraction_report.json"
    write_json(predictions_path, candidates)
    write_json(extraction_report_path, extraction_report)

    _status(progress, "Validating source grounding")
    validation_report = validate.validate_records(candidates, selected_corpus_dir, generated_at=utc_timestamp())
    validation_report["records_path"] = str(predictions_path)
    validation_report["corpus_path"] = str(selected_corpus_dir)
    validation_report_path = run_dir / "validation_report.json"
    write_json(validation_report_path, validation_report)

    judge_report = None
    judge_report_path = None
    if config.include_judge:
        _status(progress, "Running optional LLM field-support review")
        judge_client = judge_client_factory(api_key, config.model) if judge_client_factory else judge.GroqJudgeClient(api_key, config.model)
        judge_report = judge.review_records(
            candidates,
            selected_corpus_dir,
            config.model,
            judge_client,
            generated_at=utc_timestamp(),
        )
        judge_report_path = run_dir / "judge_report.json"
        write_json(judge_report_path, judge_report)

    _status(progress, "Building draft evidence report")
    markdown = report.build_report(candidates, validation_report, judge_report, generated_at=utc_timestamp())
    report_path = run_dir / "draft_evidence_report.md"
    report_path.write_text(markdown, encoding="utf-8")

    return {
        "status": "complete",
        "run_dir": run_dir,
        "retrieved_corpus": retrieved_corpus_dir,
        "selected_corpus": selected_corpus_dir,
        "selected_passages": selected_passages_path,
        "predictions": predictions_path,
        "extraction_report": extraction_report_path,
        "validation_report": validation_report_path,
        "judge_report": judge_report_path,
        "markdown_report": report_path,
        "counts": {
            "papers_screened": len(corpus_manifest["decisions"]),
            "papers_included": len(corpus_manifest["included"]),
            "passages_selected": len(passage_results["results"]),
            "candidate_records": len(candidates["records"]),
            "source_grounding_passed": validation_report["counts"]["source_grounding_passed"],
            "source_grounding_failed": validation_report["counts"]["source_grounding_failed"],
            "validation_warnings": validation_report["counts"]["warnings"],
        },
    }
