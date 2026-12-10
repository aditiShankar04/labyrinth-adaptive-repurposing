import json
import tempfile
import unittest
from pathlib import Path

from evidence_extraction import judge_recovery


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file)


class JudgeRecoveryTests(unittest.TestCase):
    def test_failed_records_from_report_selects_only_errors(self):
        report = {"records": [
            {"record_id": "ok", "status": "no_issue_flagged"},
            {"record_id": "ctx", "status": "insufficient_context"},
            {"record_id": "err", "status": "error", "error_code": "API_ERROR"},
        ]}

        self.assertEqual([r["record_id"] for r in judge_recovery.failed_records_from_report(report)], ["err"])

    def test_checkpoint_resume_skips_completed_records(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            records_path = root / "records.json"
            original_report_path = root / "judge.json"
            out_dir = root / "out"
            write_json(records_path, {"records": [
                {"record_id": "r1", "pmid": "111", "passage_id": "p1"},
                {"record_id": "r2", "pmid": "111", "passage_id": "p2"},
            ]})
            write_json(original_report_path, {"records": [
                {"record_id": "r1", "status": "error"},
                {"record_id": "r2", "status": "error"},
            ]})
            write_json(out_dir / "judge_recovery_checkpoint.json", {"records": [
                {"record_id": "r1", "status": "no_issue_flagged"},
            ]})
            failed = judge_recovery.failed_records_from_report(json.loads(original_report_path.read_text()))
            predictions = judge_recovery.selected_prediction_records(json.loads(records_path.read_text()), [r["record_id"] for r in failed])
            completed = judge_recovery.load_checkpoint(out_dir / "judge_recovery_checkpoint.json")
            pending = [r for r in predictions if r["record_id"] not in {c["record_id"] for c in completed}]

            self.assertEqual([r["record_id"] for r in pending], ["r2"])

    def test_combine_preserves_completed_and_replaces_errors_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            original = root / "original.json"
            recovery = root / "recovery.json"
            out = root / "combined.json"
            write_json(original, {
                "reviewer": "source_grounded_llm_judge_mvp",
                "model": "m",
                "prompt_version": "p",
                "records": [
                    {"record_id": "done", "pmid": "111", "passage_id": "p1", "status": "insufficient_context"},
                    {"record_id": "err", "pmid": "111", "passage_id": "p2", "status": "error", "error_code": "API_ERROR"},
                ],
            })
            write_json(recovery, {"records": [
                {"record_id": "err", "pmid": "111", "passage_id": "p2", "status": "no_issue_flagged"},
            ]})

            combined = judge_recovery.combine_judge_reports(original, recovery, out)

            self.assertEqual([r["status"] for r in combined["records"]], ["insufficient_context", "no_issue_flagged"])
            self.assertEqual(combined["provenance"][0]["source"], "original")
            self.assertEqual(combined["provenance"][1]["source"], "recovery")

    def test_combine_rejects_mismatched_recovery_record(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            original = root / "original.json"
            recovery = root / "recovery.json"
            out = root / "combined.json"
            write_json(original, {"records": [
                {"record_id": "err", "pmid": "111", "passage_id": "p2", "status": "error"},
            ]})
            write_json(recovery, {"records": [
                {"record_id": "err", "pmid": "999", "passage_id": "p2", "status": "no_issue_flagged"},
            ]})

            with self.assertRaisesRegex(judge_recovery.RecoveryError, "provenance mismatch"):
                judge_recovery.combine_judge_reports(original, recovery, out)


if __name__ == "__main__":
    unittest.main()
