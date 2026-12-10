"""Resume failed LLM judge records without changing judge semantics.

This utility is operational glue around ``judge.py``. It reuses the existing
judge prompt, context builder, parser, validation skip behavior, and status
summarization. It only changes request pacing/retry handling and checkpointing.
"""

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

try:
    from evidence_extraction import judge
    from evidence_extraction.bridge import get_records, load_json
    from evidence_extraction.validate import duplicate_ids, load_corpus, validate_record
except ModuleNotFoundError:  # Allows direct execution: python3 evidence_extraction/judge_recovery.py
    import judge
    from bridge import get_records, load_json
    from validate import duplicate_ids, load_corpus, validate_record


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BACKOFF_SECONDS = [30, 60, 120, 180]
DEFAULT_MAX_RETRIES = 4
DEFAULT_MAX_WAIT_SECONDS = 900


class RecoveryError(Exception):
    pass


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")


def parse_retry_after(headers, now=None):
    value = headers.get("Retry-After") if headers else None
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return int(value)
    try:
        retry_at = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max(0, int((retry_at - now).total_seconds()))


def parse_rate_limit_reset(headers):
    """Return reset seconds from common rate-limit reset headers when present."""

    if not headers:
        return None
    values = []
    for name in (
        "X-RateLimit-Reset",
        "X-RateLimit-Reset-Requests",
        "X-RateLimit-Reset-Tokens",
        "x-ratelimit-reset",
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-tokens",
    ):
        value = headers.get(name)
        if value is None:
            continue
        value = str(value).strip()
        if value.isdigit():
            values.append(int(value))
    return max(values) if values else None


class RecoveryJudgeClient(judge.GroqJudgeClient):
    def __init__(self, *args, backoff_seconds=None, max_wait_seconds=DEFAULT_MAX_WAIT_SECONDS,
                 max_retries=DEFAULT_MAX_RETRIES, inter_record_delay=0, **kwargs):
        super().__init__(*args, max_retries=max_retries, **kwargs)
        self.backoff_seconds = list(backoff_seconds or DEFAULT_BACKOFF_SECONDS)
        self.max_wait_seconds = max_wait_seconds
        self.inter_record_delay = inter_record_delay
        self.attempt_log = []
        self._total_wait = 0
        self._last_record_finished_at = None

    def wait_between_records(self):
        if self._last_record_finished_at is None or self.inter_record_delay <= 0:
            return
        elapsed = time.monotonic() - self._last_record_finished_at
        wait = max(0, self.inter_record_delay - elapsed)
        if wait:
            self.sleep_fn(wait)

    def mark_record_finished(self):
        self._last_record_finished_at = time.monotonic()

    def retry_delay(self, error, attempt):
        if isinstance(error, urllib.error.HTTPError) and error.code == 429:
            retry_after = parse_retry_after(error.headers)
            if retry_after is not None:
                return retry_after, "retry_after"
            reset_after = parse_rate_limit_reset(error.headers)
            if reset_after is not None:
                return reset_after, "rate_limit_reset"
        index = min(attempt, len(self.backoff_seconds) - 1)
        return self.backoff_seconds[index], "bounded_backoff"

    def judge_record(self, context):
        self.wait_between_records()
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": judge.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "REVIEW CONTEXT JSON:\n"
                        + json.dumps(context, ensure_ascii=False, indent=2)
                        + "\n\nReview only the requested fields against the cited passage."
                    ),
                },
            ],
            "temperature": 0,
            "max_tokens": 900,
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": judge.TOOL_NAME,
            },
            method="POST",
        )
        record_id = context.get("candidate_record", {}).get("record_id") or context.get("record_id")
        last_error = None
        try:
            for attempt in range(self.max_retries + 1):
                try:
                    response_text = self.fetch_fn(request, self.timeout)
                    response = json.loads(response_text)
                    choice = response["choices"][0]
                    if choice.get("finish_reason") == "length":
                        raise judge.JudgeError("TRUNCATED_OUTPUT", "model output was truncated")
                    self.attempt_log.append({"record_id": record_id, "attempt": attempt + 1, "status": "ok"})
                    return choice["message"]["content"]
                except urllib.error.HTTPError as error:
                    last_error = error
                    self.attempt_log.append({
                        "record_id": record_id,
                        "attempt": attempt + 1,
                        "status": "http_error",
                        "http_status": error.code,
                        "retry_after": error.headers.get("Retry-After") if error.headers else None,
                    })
                    if error.code not in (429, 500, 502, 503, 504):
                        raise judge.JudgeError("HTTP_ERROR", f"Groq HTTP error {error.code}") from error
                except (urllib.error.URLError, TimeoutError) as error:
                    last_error = error
                    self.attempt_log.append({
                        "record_id": record_id,
                        "attempt": attempt + 1,
                        "status": "transport_error",
                        "message": str(error),
                    })
                except (KeyError, IndexError, json.JSONDecodeError) as error:
                    raise judge.JudgeError("MALFORMED_API_RESPONSE", "Groq response did not match expected chat format") from error
                except judge.JudgeError:
                    raise

                if attempt < self.max_retries:
                    delay, source = self.retry_delay(last_error, attempt)
                    if self._total_wait + delay > self.max_wait_seconds:
                        raise judge.JudgeError(
                            "RATE_LIMIT_WAIT_BUDGET_EXCEEDED",
                            f"rate-limit wait budget exceeded before retry; needed {delay}s with {self.max_wait_seconds - self._total_wait}s remaining",
                        )
                    self.attempt_log[-1]["retry_delay_seconds"] = delay
                    self.attempt_log[-1]["retry_delay_source"] = source
                    self._total_wait += delay
                    self.sleep_fn(delay)
            raise judge.JudgeError("API_ERROR", f"Groq request failed after {self.max_retries + 1} attempts: {last_error}")
        finally:
            self.mark_record_finished()


def failed_records_from_report(original_report):
    return [record for record in original_report.get("records", []) if record.get("status") == "error"]


def selected_prediction_records(records_document, failed_ids):
    records = get_records(records_document)
    by_id = {record.get("record_id"): record for record in records if record.get("record_id")}
    missing = sorted(set(failed_ids) - set(by_id))
    if missing:
        raise RecoveryError("failed judge report contains record_id(s) absent from predictions: " + ", ".join(missing))
    return [by_id[record_id] for record_id in failed_ids]


def load_checkpoint(path):
    if not path.exists():
        return []
    return load_json(path).get("records", [])


def checkpoint_document(records, original_report_path, records_path, corpus_path, model, attempt_log):
    counts = {
        "records": len(records),
        "no_issue_flagged": 0,
        "issues_flagged": 0,
        "insufficient_context": 0,
        "skipped_source_grounding_failed": 0,
        "error": 0,
    }
    for record in records:
        status = record.get("status")
        if status in counts:
            counts[status] += 1
    return {
        "generated_at": utc_timestamp(),
        "reviewer": "source_grounded_llm_judge_recovery",
        "model": model,
        "prompt_version": judge.PROMPT_VERSION,
        "original_judge_report": str(original_report_path),
        "records_path": str(records_path),
        "corpus_path": str(corpus_path),
        "note": "Recovery report for records that were error entries in the original judge report. It reuses the existing judge prompt and rubric.",
        "counts": counts,
        "attempt_log": attempt_log,
        "records": records,
    }


def recover_failed_judgments(records_path, corpus_path, original_report_path, out_dir, model,
                             inter_record_delay=0, max_wait_seconds=DEFAULT_MAX_WAIT_SECONDS):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "judge_recovery_report.json"
    checkpoint_path = out_dir / "judge_recovery_checkpoint.json"
    metadata_path = out_dir / "judge_recovery_metadata.json"
    if final_path.exists():
        raise RecoveryError(f"refusing to overwrite existing recovery report: {final_path}")

    records_document = load_json(records_path)
    original_report = load_json(original_report_path)
    failed = failed_records_from_report(original_report)
    failed_ids = [record["record_id"] for record in failed]
    predictions = selected_prediction_records(records_document, failed_ids)
    completed_records = load_checkpoint(checkpoint_path)
    completed_ids = {record.get("record_id") for record in completed_records}
    pending = [record for record in predictions if record.get("record_id") not in completed_ids]

    write_json(metadata_path, {
        "created_at": utc_timestamp(),
        "status": "prepared_or_in_progress",
        "original_judge_report": str(original_report_path),
        "records_path": str(records_path),
        "corpus_path": str(corpus_path),
        "model": model,
        "prompt_version": judge.PROMPT_VERSION,
        "prompt": judge.SYSTEM_PROMPT,
        "failed_record_ids": failed_ids,
        "completed_record_ids_at_start": sorted(completed_ids),
        "retry_policy": {
            "honor_retry_after": True,
            "honor_rate_limit_reset_headers": True,
            "backoff_seconds": DEFAULT_BACKOFF_SECONDS,
            "max_retries": DEFAULT_MAX_RETRIES,
            "max_wait_seconds": max_wait_seconds,
            "inter_record_delay": inter_record_delay,
        },
    })

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("GROQ_API_KEY is not set; no judge recovery was run.")
    client = RecoveryJudgeClient(api_key, model, inter_record_delay=inter_record_delay, max_wait_seconds=max_wait_seconds)
    papers_by_pmid, passage_index = load_corpus(corpus_path)
    duplicate_record_ids = duplicate_ids(predictions)
    all_recovered = list(completed_records)

    for record in pending:
        base = {
            "record_id": record.get("record_id"),
            "pmid": record.get("pmid"),
            "passage_id": record.get("passage_id"),
            "model": model,
            "prompt_version": judge.PROMPT_VERSION,
        }
        validation = validate_record(record, duplicate_record_ids, papers_by_pmid, passage_index)
        if validation["errors"]:
            item = {**base, "status": "skipped_source_grounding_failed", "source_grounding_errors": validation["errors"], "field_judgments": {}}
        else:
            passage = papers_by_pmid[record["pmid"]]["passages"][record["passage_id"]]
            context = judge.build_context(record, passage["text"])
            context["candidate_record"]["record_id"] = record.get("record_id")
            try:
                content = client.judge_record(context)
                field_judgments = judge.parse_judgment_json(content, context["fields_to_review"])
                item = {**base, "status": judge.summarize_status(field_judgments), "source_grounding_passed": True, "field_judgments": field_judgments}
            except judge.JudgeError as error:
                item = {**base, "status": "error", "error_code": error.code, "message": error.message, "field_judgments": {}}
        all_recovered.append(item)
        write_json(checkpoint_path, checkpoint_document(all_recovered, original_report_path, records_path, corpus_path, model, client.attempt_log))

    write_json(final_path, checkpoint_document(all_recovered, original_report_path, records_path, corpus_path, model, client.attempt_log))
    return final_path


def combine_judge_reports(original_report_path, recovery_report_path, out_path):
    if Path(out_path).exists():
        raise RecoveryError(f"refusing to overwrite existing combined judge report: {out_path}")
    original = load_json(original_report_path)
    recovery = load_json(recovery_report_path)
    original_records = original.get("records", [])
    recovery_records = recovery.get("records", [])
    recovery_by_id = {record.get("record_id"): record for record in recovery_records if record.get("record_id")}
    if len(recovery_by_id) != len(recovery_records):
        raise RecoveryError("recovery report contains missing or duplicate record_id values")

    combined_records = []
    provenance = []
    for record in original_records:
        record_id = record.get("record_id")
        if record_id in recovery_by_id:
            recovered = recovery_by_id[record_id]
            if (record.get("pmid"), record.get("passage_id")) != (recovered.get("pmid"), recovered.get("passage_id")):
                raise RecoveryError(f"recovery record provenance mismatch for {record_id}")
            combined_records.append(recovered)
            provenance.append({"record_id": record_id, "source": "recovery", "original_status": record.get("status"), "combined_status": recovered.get("status")})
        else:
            combined_records.append(record)
            provenance.append({"record_id": record_id, "source": "original", "original_status": record.get("status"), "combined_status": record.get("status")})
    extra = sorted(set(recovery_by_id) - {record.get("record_id") for record in original_records})
    if extra:
        raise RecoveryError("recovery report contains record_id(s) absent from original judge report: " + ", ".join(extra))

    counts = {
        "records": len(combined_records),
        "no_issue_flagged": 0,
        "issues_flagged": 0,
        "insufficient_context": 0,
        "skipped_source_grounding_failed": 0,
        "error": 0,
    }
    for record in combined_records:
        status = record.get("status")
        if status in counts:
            counts[status] += 1
    combined = {
        "generated_at": utc_timestamp(),
        "reviewer": original.get("reviewer"),
        "model": original.get("model"),
        "prompt_version": original.get("prompt_version"),
        "note": "Combined judge report: original completed verdicts preserved; original error records replaced only when recovery produced a record with the same record_id and provenance.",
        "counts": counts,
        "provenance": provenance,
        "records": combined_records,
    }
    write_json(out_path, combined)
    return combined


def main():
    parser = argparse.ArgumentParser(description="Recover and combine failed LLM judge records.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    recover = subparsers.add_parser("recover", help="Recover only error records from an existing judge report.")
    recover.add_argument("--records", required=True, help="Frozen candidate records JSON.")
    recover.add_argument("--corpus", required=True, help="Cited source corpus directory.")
    recover.add_argument("--original-judge-report", required=True, help="Existing judge report containing error records.")
    recover.add_argument("--out-dir", required=True, help="Directory for checkpoint and recovery outputs.")
    recover.add_argument("--model", required=True, help="Groq/OpenAI-compatible model ID.")
    recover.add_argument("--inter-record-delay", type=float, default=0, help="Seconds to wait between records.")
    recover.add_argument("--max-wait-seconds", type=int, default=DEFAULT_MAX_WAIT_SECONDS,
                         help="Maximum cumulative retry wait before stopping a record.")

    combine = subparsers.add_parser("combine", help="Combine original and recovery judge reports by record_id.")
    combine.add_argument("--original-judge-report", required=True)
    combine.add_argument("--recovery-judge-report", required=True)
    combine.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        if args.command == "recover":
            path = recover_failed_judgments(
                resolve_path(args.records),
                resolve_path(args.corpus),
                resolve_path(args.original_judge_report),
                resolve_path(args.out_dir),
                args.model,
                inter_record_delay=args.inter_record_delay,
                max_wait_seconds=args.max_wait_seconds,
            )
            print("wrote", path)
        elif args.command == "combine":
            combine_judge_reports(resolve_path(args.original_judge_report), resolve_path(args.recovery_judge_report), resolve_path(args.out))
            print("wrote", resolve_path(args.out))
    except RecoveryError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
