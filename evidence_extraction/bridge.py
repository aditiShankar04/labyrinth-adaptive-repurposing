"""Bridge extracted literature records into labyrinth's evidence map.

Reads structured experiment records produced by the extraction pipeline and
proposes which scenario node each record bears on. The output is a separate
candidate-evidence file for scientist review. It never edits the scenario,
never changes node status or confidence, and never reaches the planner.
"""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTCOME_DIRECTIONS = {
    "supportive": "supports",
    "contradictory": "contradicts",
    "mixed_inconclusive": "inconclusive",
    "not_determinable": "not_determinable",
}

MATCH_FIELDS = ["experiment", "endpoint", "biological_model"]


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_records(records_document):
    if isinstance(records_document, list):
        return records_document

    return records_document.get("records", [])


def validate_record(record):
    problems = []

    if not record.get("record_id"):
        problems.append("missing record_id")

    if not record.get("pmid") and not record.get("pmcid"):
        problems.append("missing pmid and pmcid")

    if not record.get("experiment"):
        problems.append("missing experiment")

    if record.get("outcome_label") not in OUTCOME_DIRECTIONS:
        problems.append("outcome_label must be one of " + ", ".join(OUTCOME_DIRECTIONS))

    if not record.get("supporting_text"):
        problems.append("missing supporting_text")

    if record.get("review_status") == "rejected":
        problems.append("rejected during extraction review")

    return problems


def term_pattern(term):
    # Word boundaries only where the term starts or ends with a word character,
    # so "erk" does not match inside other words but "r(+)" still matches.
    prefix = r"\b" if re.match(r"\w", term) else ""
    suffix = r"\b" if re.search(r"\w$", term) else ""
    return re.compile(prefix + re.escape(term) + suffix, re.IGNORECASE)


def record_match_text(record):
    return " ".join(str(record.get(field) or "") for field in MATCH_FIELDS)


def match_nodes(record, node_map, eligible_node_ids):
    text = record_match_text(record)
    matches = []

    for node_id, terms in node_map.get("nodes", {}).items():
        if node_id not in eligible_node_ids:
            continue

        matched_terms = [term for term in terms if term_pattern(term).search(text)]

        if matched_terms:
            matches.append({"node_id": node_id, "matched_terms": matched_terms})

    return sorted(matches, key=lambda match: len(match["matched_terms"]), reverse=True)


def get_eligible_node_ids(scenario, node_map):
    excluded_types = set(node_map.get("never_map_node_types", []))
    return {
        node["id"]
        for node in scenario.get("nodes", [])
        if node.get("node_type") not in excluded_types
    }


def publication_year(record):
    match = re.match(r"(\d{4})", str(record.get("publication_date") or ""))
    return int(match.group(1)) if match else None


def build_candidate(record, node, how, matched_terms):
    return {
        "node_id": node["id"],
        "node_name": node["name"],
        "node_question": node.get("question", ""),
        "record_id": record["record_id"],
        "pmid": record.get("pmid"),
        "pmcid": record.get("pmcid"),
        "passage_id": record.get("passage_id"),
        "publication_year": publication_year(record),
        "experiment": record["experiment"],
        "intervention": record.get("intervention"),
        "biological_model": record.get("biological_model") or "not reported",
        "endpoint": record.get("endpoint") or "not reported",
        "finding": record.get("finding") or "not reported",
        "proposed_direction": OUTCOME_DIRECTIONS[record["outcome_label"]],
        "supporting_text": record["supporting_text"],
        "evidence_class": "extracted_literature",
        "mapping": {"method": how, "matched_terms": matched_terms},
        "extraction_review_status": record.get("review_status", "unreviewed"),
        "bridge_review_status": "needs_review",
    }


def map_record(record, scenario, node_map, eligible_node_ids):
    node_by_id = {node["id"]: node for node in scenario.get("nodes", [])}
    manual_node_id = record.get("node_id")

    if manual_node_id:
        if manual_node_id in eligible_node_ids:
            return build_candidate(record, node_by_id[manual_node_id], "manual", []), None

        return None, "manual node_id is not an eligible node: " + manual_node_id

    matches = match_nodes(record, node_map, eligible_node_ids)

    if not matches:
        return None, "no node keywords matched"

    if len(matches) > 1 and len(matches[0]["matched_terms"]) == len(matches[1]["matched_terms"]):
        tied = [match["node_id"] for match in matches if len(match["matched_terms"]) == len(matches[0]["matched_terms"])]
        return None, "ambiguous: equally matches " + ", ".join(tied)

    best = matches[0]
    return build_candidate(record, node_by_id[best["node_id"]], "keyword", best["matched_terms"]), None


def summarize_by_node(candidates, scenario):
    summary = {}

    for node in scenario.get("nodes", []):
        node_candidates = [candidate for candidate in candidates if candidate["node_id"] == node["id"]]

        if not node_candidates:
            continue

        years = [candidate["publication_year"] for candidate in node_candidates if candidate["publication_year"]]
        directions = {}

        for candidate in node_candidates:
            directions[candidate["proposed_direction"]] = directions.get(candidate["proposed_direction"], 0) + 1

        summary[node["id"]] = {
            "node_name": node["name"],
            "record_count": len(node_candidates),
            "directions": directions,
            "first_reported_year": min(years) if years else None,
            "record_ids": [candidate["record_id"] for candidate in node_candidates],
        }

    return summary


def bridge_records(records, scenario, node_map, generated_at=None):
    eligible_node_ids = get_eligible_node_ids(scenario, node_map)
    candidates = []
    unmapped = []
    excluded = []

    for record in records:
        problems = validate_record(record)

        if problems:
            excluded.append({"record_id": record.get("record_id"), "reasons": problems})
            continue

        candidate, reason = map_record(record, scenario, node_map, eligible_node_ids)

        if candidate:
            candidates.append(candidate)
        else:
            unmapped.append({
                "record_id": record["record_id"],
                "experiment": record["experiment"],
                "reason": reason,
                "possible_nodes": [match["node_id"] for match in match_nodes(record, node_map, eligible_node_ids)],
            })

    return {
        "scenario_id": scenario.get("scenario_id"),
        "drug": scenario.get("drug"),
        "disease": scenario.get("disease"),
        "generated_at": generated_at,
        "note": (
            "Candidate evidence for scientist review. Not applied to the scenario "
            "and not visible to the planner. Absence of a finding is not a negative result. "
            "Keyword mapping proposes a relevant node only; both the node mapping and "
            "proposed direction require review and are not scientific approval."
        ),
        "counts": {
            "records": len(records),
            "candidates": len(candidates),
            "unmapped": len(unmapped),
            "excluded": len(excluded),
        },
        "node_summary": summarize_by_node(candidates, scenario),
        "candidates": candidates,
        "unmapped": unmapped,
        "excluded": excluded,
    }


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main():
    parser = argparse.ArgumentParser(description="Map extracted literature records onto a labyrinth scenario.")
    parser.add_argument("--records", required=True, help="Extracted records JSON (a list, or an object with 'records').")
    parser.add_argument("--scenario", default="data/propranolol-scenario-v2.json")
    parser.add_argument("--node-map", default="evidence_extraction/node_maps/propranolol.json")
    parser.add_argument("--out", help="Where to write the candidate-evidence JSON. Prints a summary only if omitted.")
    args = parser.parse_args()

    records_document = load_json(resolve_path(args.records))
    result = bridge_records(
        get_records(records_document),
        load_json(resolve_path(args.scenario)),
        load_json(resolve_path(args.node_map)),
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )

    if isinstance(records_document, dict) and records_document.get("is_mock"):
        result["is_mock"] = True

    counts = result["counts"]
    print(
        f"{counts['records']} records: {counts['candidates']} mapped, "
        f"{counts['unmapped']} need a reviewer, {counts['excluded']} excluded"
    )

    for node_id, node_summary in result["node_summary"].items():
        print(f"  {node_id}: {node_summary['record_count']} record(s) {node_summary['directions']}")

    for item in result["unmapped"]:
        print(f"  unmapped {item['record_id']}: {item['reason']}")

    for item in result["excluded"]:
        print(f"  excluded {item['record_id']}: {'; '.join(item['reasons'])}")

    if args.out:
        out_path = resolve_path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with open(out_path, "w", encoding="utf-8") as file:
            json.dump(result, file, indent=2, ensure_ascii=False)
            file.write("\n")

        print("wrote", out_path)


if __name__ == "__main__":
    main()
