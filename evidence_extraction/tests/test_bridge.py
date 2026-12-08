import copy
import unittest

from evidence_extraction.bridge import (
    PROJECT_ROOT,
    bridge_records,
    get_records,
    load_json,
    validate_record,
)

SCENARIO = load_json(PROJECT_ROOT / "data" / "propranolol-scenario-v2.json")
NODE_MAP = load_json(PROJECT_ROOT / "evidence_extraction" / "node_maps" / "propranolol.json")
MOCK_RECORDS = get_records(load_json(PROJECT_ROOT / "evidence_extraction" / "examples" / "mock_records.json"))


def make_record(**overrides):
    record = {
        "record_id": "test-01",
        "pmid": "TEST-1",
        "experiment": "Caspase assay for apoptosis",
        "outcome_label": "contradictory",
        "supporting_text": "Test passage.",
    }
    record.update(overrides)
    return record


class BridgeTests(unittest.TestCase):
    def run_bridge(self, records):
        return bridge_records(records, SCENARIO, NODE_MAP)

    def test_keyword_match_maps_to_node(self):
        result = self.run_bridge([make_record()])
        candidate = result["candidates"][0]

        self.assertEqual(candidate["node_id"], "apoptosis_mechanism")
        self.assertEqual(candidate["proposed_direction"], "contradicts")
        self.assertEqual(candidate["mapping"]["method"], "keyword")
        self.assertEqual(candidate["bridge_review_status"], "needs_review")

    def test_passage_id_and_intervention_survive_bridge(self):
        result = self.run_bridge([make_record(
            passage_id="PMC123:p4",
            intervention="isoprenaline",
        )])
        candidate = result["candidates"][0]

        self.assertEqual(candidate["passage_id"], "PMC123:p4")
        self.assertEqual(candidate["intervention"], "isoprenaline")

    def test_older_record_without_intervention_still_maps(self):
        result = self.run_bridge([make_record()])
        candidate = result["candidates"][0]

        self.assertIn("intervention", candidate)
        self.assertIsNone(candidate["intervention"])
        self.assertEqual(candidate["bridge_review_status"], "needs_review")

    def test_keyword_mapping_remains_pending_review_not_approval(self):
        result = self.run_bridge([make_record(experiment="cAMP signaling assay")])
        candidate = result["candidates"][0]

        self.assertEqual(candidate["mapping"]["method"], "keyword")
        self.assertEqual(candidate["bridge_review_status"], "needs_review")
        self.assertIn("both the node mapping and proposed direction require review", result["note"])

    def test_manual_node_id_overrides_keywords(self):
        result = self.run_bridge([make_record(node_id="sox18")])

        self.assertEqual(result["candidates"][0]["node_id"], "sox18")
        self.assertEqual(result["candidates"][0]["mapping"]["method"], "manual")

    def test_tie_is_left_for_a_reviewer(self):
        record = make_record(experiment="VEGF and caspase assay")
        result = self.run_bridge([record])

        self.assertEqual(result["candidates"], [])
        self.assertIn("ambiguous", result["unmapped"][0]["reason"])
        self.assertCountEqual(result["unmapped"][0]["possible_nodes"], ["apoptosis_mechanism", "vegf_mechanism"])

    def test_no_match_is_unmapped(self):
        result = self.run_bridge([make_record(experiment="Pharmacokinetic sampling")])

        self.assertEqual(result["unmapped"][0]["reason"], "no node keywords matched")

    def test_invalid_records_are_excluded_with_reasons(self):
        problems = validate_record(make_record(supporting_text="", outcome_label="positive"))

        self.assertIn("missing supporting_text", problems)
        self.assertTrue(any("outcome_label" in problem for problem in problems))

        result = self.run_bridge([make_record(review_status="rejected")])
        self.assertEqual(result["excluded"][0]["reasons"], ["rejected during extraction review"])

    def test_final_decision_node_is_never_a_target(self):
        result = self.run_bridge([make_record(node_id="viability")])

        self.assertEqual(result["candidates"], [])
        self.assertIn("not an eligible node", result["unmapped"][0]["reason"])

    def test_word_boundaries_prevent_partial_matches(self):
        result = self.run_bridge([make_record(experiment="Internal perk assay")])

        self.assertEqual(result["unmapped"][0]["reason"], "no node keywords matched")

    def test_scenario_is_not_modified(self):
        scenario_before = copy.deepcopy(SCENARIO)
        self.run_bridge(MOCK_RECORDS)

        self.assertEqual(SCENARIO, scenario_before)

    def test_mock_records_end_to_end(self):
        result = self.run_bridge(MOCK_RECORDS)
        mapped = {candidate["record_id"]: candidate["node_id"] for candidate in result["candidates"]}

        self.assertEqual(mapped, {
            "mock-01": "beta_mechanism",
            "mock-02": "vegf_mechanism",
            "mock-03": "in_vivo_effect",
            "mock-04": "safety",
            "mock-07": "sox18",
        })
        self.assertEqual([item["record_id"] for item in result["unmapped"]], ["mock-05"])
        self.assertEqual([item["record_id"] for item in result["excluded"]], ["mock-06"])
        self.assertEqual(result["node_summary"]["beta_mechanism"]["first_reported_year"], 2011)
        self.assertEqual(result["counts"], {"records": 7, "candidates": 5, "unmapped": 1, "excluded": 1})


if __name__ == "__main__":
    unittest.main()
