import copy
import json
import tempfile
import unittest
from pathlib import Path

from evidence_extraction.evaluate import EvaluationError, prepare_review, score_review


def prediction(record_id, pmid="111", passage_id="PMC111:p1", **overrides):
    item = {
        "record_id": record_id,
        "pmid": pmid,
        "pmcid": "PMC" + pmid,
        "passage_id": passage_id,
        "intervention": "propranolol",
        "biological_model": "HemSCs",
        "experiment": "cAMP assay",
        "endpoint": "cAMP levels",
        "finding": "Propranolol decreased cAMP.",
        "outcome_label": "supportive",
        "supporting_text": "Propranolol decreased cAMP in HemSCs.",
    }
    item.update(overrides)
    return item


def reference(finding_id, pmid="111", passage_id="PMC111:p1", **overrides):
    item = {
        "finding_id": finding_id,
        "intervention": "propranolol",
        "biological_model": "HemSCs",
        "experiment": "cAMP assay",
        "endpoint": "cAMP levels",
        "finding": "Propranolol decreased cAMP.",
        "outcome_label": "supportive",
        "supporting_text": "Propranolol decreased cAMP in HemSCs.",
        "reviewer_notes": "",
    }
    item.update(overrides)
    return {"pmid": pmid, "pmcid": "PMC" + pmid, "passage_id": passage_id, "findings": [item]}


def references_doc(*annotations):
    return {"passage_annotations": list(annotations)}


def predictions_doc(*records):
    return {"records": list(records)}


def complete_review(matches=None, unmatched_predictions=None, unmatched_references=None, pmid="111", passage_id="PMC111:p1",
                    predictions=None, references=None, complete=True):
    return {
        "passages": [
            {
                "pmid": pmid,
                "passage_id": passage_id,
                "predictions": [{"record_id": item} for item in (predictions or [])],
                "reference_findings": [{"finding_id": item} for item in (references or [])],
                "review": {
                    "review_complete": complete,
                    "matches": matches or [],
                    "unmatched_prediction_record_ids": unmatched_predictions or [],
                    "unmatched_reference_finding_ids": unmatched_references or [],
                },
            }
        ]
    }


def match(pred_id="pred-1", ref_id="ref-1", intervention="correct"):
    return {
        "prediction_record_id": pred_id,
        "reference_finding_id": ref_id,
        "field_judgments": {
            "intervention": intervention,
            "biological_model": "correct",
            "endpoint": "correct",
            "outcome_label": "correct",
            "finding": "correct",
        },
    }


class EvaluateTests(unittest.TestCase):
    def test_one_correct_matched_finding(self):
        report = score_review(
            predictions_doc(prediction("pred-1")),
            references_doc(reference("ref-1")),
            complete_review(matches=[match()], predictions=["pred-1"], references=["ref-1"]),
        )

        self.assertEqual(report["finding_metrics"]["tp"], 1)
        self.assertEqual(report["finding_metrics"]["fp"], 0)
        self.assertEqual(report["finding_metrics"]["fn"], 0)
        self.assertEqual(report["finding_metrics"]["precision"], 1.0)
        self.assertEqual(report["finding_metrics"]["recall"], 1.0)
        self.assertEqual(report["field_metrics"]["intervention"]["accuracy"], 1.0)

    def test_missed_reference_finding(self):
        report = score_review(
            predictions_doc(),
            references_doc(reference("ref-1")),
            complete_review(unmatched_references=["ref-1"], references=["ref-1"]),
        )

        self.assertEqual(report["finding_metrics"]["tp"], 0)
        self.assertEqual(report["finding_metrics"]["fp"], 0)
        self.assertEqual(report["finding_metrics"]["fn"], 1)
        self.assertIsNone(report["finding_metrics"]["precision"])
        self.assertEqual(report["finding_metrics"]["recall"], 0.0)

    def test_unsupported_extra_prediction(self):
        report = score_review(
            predictions_doc(prediction("pred-1")),
            references_doc(),
            complete_review(unmatched_predictions=["pred-1"], predictions=["pred-1"]),
        )

        self.assertEqual(report["finding_metrics"]["tp"], 0)
        self.assertEqual(report["finding_metrics"]["fp"], 1)
        self.assertEqual(report["finding_metrics"]["fn"], 0)
        self.assertEqual(report["finding_metrics"]["precision"], 0.0)
        self.assertIsNone(report["finding_metrics"]["recall"])

    def test_matched_finding_with_wrong_intervention(self):
        report = score_review(
            predictions_doc(prediction("pred-1", intervention="atenolol")),
            references_doc(reference("ref-1")),
            complete_review(matches=[match(intervention="incorrect")], predictions=["pred-1"], references=["ref-1"]),
        )

        self.assertEqual(report["field_metrics"]["intervention"]["incorrect"], 1)
        self.assertEqual(report["field_metrics"]["intervention"]["accuracy"], 0.0)

    def test_multiple_findings_within_one_passage(self):
        refs = references_doc({
            "pmid": "111",
            "pmcid": "PMC111",
            "passage_id": "PMC111:p1",
            "findings": [reference("ref-1")["findings"][0], reference("ref-2")["findings"][0]],
        })
        review = complete_review(
            matches=[match("pred-1", "ref-1"), match("pred-2", "ref-2")],
            predictions=["pred-1", "pred-2"],
            references=["ref-1", "ref-2"],
        )
        report = score_review(predictions_doc(prediction("pred-1"), prediction("pred-2")), refs, review)

        self.assertEqual(report["finding_metrics"]["tp"], 2)

    def test_duplicate_prediction_for_single_reference_finding_is_rejected(self):
        review = complete_review(
            matches=[match("pred-1", "ref-1"), match("pred-2", "ref-1")],
            predictions=["pred-1", "pred-2"],
            references=["ref-1"],
        )

        with self.assertRaisesRegex(EvaluationError, "reference finding matched more than once"):
            score_review(predictions_doc(prediction("pred-1"), prediction("pred-2")), references_doc(reference("ref-1")), review)

    def test_no_finding_passage_with_no_predictions(self):
        review = complete_review(predictions=[], references=[])
        report = score_review(predictions_doc(), references_doc({"pmid": "111", "passage_id": "PMC111:p1", "findings": []}), review)

        self.assertEqual(report["finding_metrics"]["tp"], 0)
        self.assertIsNone(report["finding_metrics"]["precision"])
        self.assertIsNone(report["finding_metrics"]["recall"])
        self.assertIsNone(report["finding_metrics"]["f1"])

    def test_no_finding_passage_with_extra_prediction(self):
        report = score_review(
            predictions_doc(prediction("pred-1")),
            references_doc({"pmid": "111", "passage_id": "PMC111:p1", "findings": []}),
            complete_review(unmatched_predictions=["pred-1"], predictions=["pred-1"], references=[]),
        )

        self.assertEqual(report["finding_metrics"]["fp"], 1)

    def test_incomplete_review_errors(self):
        with self.assertRaisesRegex(EvaluationError, "incomplete review"):
            score_review(predictions_doc(prediction("pred-1")), references_doc(reference("ref-1")),
                         complete_review(predictions=["pred-1"], references=["ref-1"], complete=False))

    def test_invalid_or_duplicate_ids(self):
        with self.assertRaisesRegex(EvaluationError, "duplicate prediction"):
            score_review(predictions_doc(prediction("pred-1"), prediction("pred-1")), references_doc(),
                         complete_review())

        with self.assertRaisesRegex(EvaluationError, "duplicate reference"):
            score_review(predictions_doc(), references_doc(reference("ref-1"), reference("ref-1")), complete_review())

        with self.assertRaisesRegex(EvaluationError, "unknown prediction"):
            score_review(predictions_doc(prediction("pred-1")), references_doc(),
                         complete_review(unmatched_predictions=["missing"], predictions=["pred-1"]))

    def test_cross_passage_match_rejection(self):
        review = complete_review(matches=[match()], predictions=["pred-1"], references=["ref-1"])

        with self.assertRaisesRegex(EvaluationError, "cross-passage"):
            score_review(
                predictions_doc(prediction("pred-1", pmid="111", passage_id="PMC111:p1")),
                references_doc(reference("ref-1", pmid="111", passage_id="PMC111:p2")),
                review,
            )

    def test_one_to_one_matching_enforcement(self):
        review = complete_review(
            matches=[match("pred-1", "ref-1"), match("pred-1", "ref-2")],
            predictions=["pred-1"],
            references=["ref-1", "ref-2"],
        )
        refs = references_doc({
            "pmid": "111",
            "passage_id": "PMC111:p1",
            "findings": [reference("ref-1")["findings"][0], reference("ref-2")["findings"][0]],
        })

        with self.assertRaisesRegex(EvaluationError, "prediction matched more than once"):
            score_review(predictions_doc(prediction("pred-1")), refs, review)

    def test_undefined_metric_denominators(self):
        report = score_review(predictions_doc(), references_doc(), complete_review(predictions=[], references=[]))

        self.assertIsNone(report["finding_metrics"]["precision"])
        self.assertIsNone(report["finding_metrics"]["recall"])
        self.assertIsNone(report["finding_metrics"]["f1"])
        self.assertIn("undefined", report["finding_metrics"]["precision_note"])

    def test_no_mutation_of_input_documents(self):
        preds = predictions_doc(prediction("pred-1"))
        refs = references_doc(reference("ref-1"))
        review = complete_review(matches=[match()], predictions=["pred-1"], references=["ref-1"])
        before = copy.deepcopy((preds, refs, review))

        score_review(preds, refs, review)
        prepare_review(preds, refs)

        self.assertEqual((preds, refs, review), before)

    def test_prepare_review_derives_reference_ids_and_groups(self):
        refs = references_doc({
            "pmid": "111",
            "passage_id": "PMC111:p1",
            "findings": [{"intervention": "propranolol", "supporting_text": "quote"}],
        })
        worksheet = prepare_review(predictions_doc(prediction("pred-1")), refs)

        self.assertEqual(len(worksheet["passages"]), 1)
        self.assertEqual(worksheet["passages"][0]["reference_findings"][0]["finding_id"], "ref-111-pmc111-p1-01")
        self.assertFalse(worksheet["passages"][0]["review"]["review_complete"])

    def test_validation_report_summary_is_separate(self):
        validation = {
            "counts": {"source_grounding_passed": 1, "source_grounding_failed": 0},
            "records": [{"record_id": "pred-1", "source_grounding_passed": True}],
        }
        report = score_review(
            predictions_doc(prediction("pred-1")),
            references_doc(reference("ref-1")),
            complete_review(matches=[match()], predictions=["pred-1"], references=["ref-1"]),
            validation_document=validation,
        )

        self.assertEqual(report["source_grounding_summary"]["source_grounding_passed"], 1)


if __name__ == "__main__":
    unittest.main()
