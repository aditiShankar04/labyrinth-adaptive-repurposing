# evidence extraction → labyrinth

Labyrinth's evidence maps are written by hand today. This folder turns published literature into traceable evidence for them.

```
retrieve.py → [extract.py: to do] → [validate.py: to do] → bridge.py → candidate evidence for review
PubMed / PMC     LLM records          quote + schema checks     node mapping
```

| Step | Status |
|---|---|
| `retrieve.py`: PubMed search, PMC full text, section-labeled passages | done |
| `extract.py`: basic and grounded LLM extraction into records | to do |
| `validate.py`: schema checks, quotes must appear in the cited passage | to do |
| `evaluate.py`: basic vs grounded against hand annotations | to do |
| `bridge.py`: records → scenario nodes, for review | done |

## Retrieval

`retrieve.py` uses NCBI E-utilities (ESearch, EFetch). It does not scrape PubMed. Standard library only.

```bash
# hand-picked papers (recommended for the evaluation corpus)
python3 evidence_extraction/retrieve.py --pmids 26574555,29767244,31358114 --out evidence_extraction/corpus/propranolol-ih

# or a search; adding NOT review[pt] keeps relevance ranking from returning mostly reviews
python3 evidence_extraction/retrieve.py --query "propranolol AND infantile hemangioma NOT review[pt]" --max 20 --out evidence_extraction/corpus/propranolol-ih
```

Options: `--require-full-text` drops papers without a PMC article body, `--include-reviews` keeps reviews, editorials and letters, and `--no-cache` skips the cache.

It writes:

- `manifest.json`: the query or PMIDs, filters, retrieval time, and an include/exclude decision with reasons for **every** paper. Commit this.
- `papers/PMID<id>.json`: metadata, license info, and passages. Each passage has a stable `passage_id` (`PMID…:abstract1`, `PMC…:p12`), a normalized `section` (abstract, introduction, methods, results, discussion, other), the original `section_title` path, a `kind` (abstract, paragraph, figure_caption), and the `text`. These files are git-ignored by default, because free-to-read does not always mean free to redistribute. Check each article's license before committing text.

Behavior worth knowing:

- Requests are rate limited to 3/second, or 10/second if `NCBI_API_KEY` is set. Set `NCBI_EMAIL` too, if you have one to share with NCBI. Keys stay out of the cache.
- Responses are cached in `evidence_extraction/.ncbi_cache/` (git-ignored), so reruns don't hit NCBI.
- Transient errors (429, 5xx, timeouts) are retried with backoff. Client errors are raised.
- If PMC returns no article body (the paper isn't in the open-access subset), the paper keeps its abstract passages and the manifest says "abstract only" and why. It never fills in text that wasn't returned.

## Bridge

The bridge only **proposes**. It writes a separate candidate-evidence file and:

- never edits the scenario JSON
- never changes a node's status or confidence
- never sends anything to the planner, so extracted literature cannot leak outcomes into a historical replay
- marks every candidate `bridge_review_status: needs_review` for a scientist to accept or reject

### Run the bridge

Standard library only, Python 3.10+. From the repository root:

```bash
python3 evidence_extraction/bridge.py --records evidence_extraction/examples/mock_records.json --out evidence_extraction/examples/mock_candidate_evidence.json
```

Relative paths in the arguments resolve against the repository root, so the script also works when called from another folder by its full path. `--scenario` defaults to `data/propranolol-scenario-v2.json` and `--node-map` to `evidence_extraction/node_maps/propranolol.json`.

Run the tests:

```bash
python3 -m unittest discover -s evidence_extraction/tests -t .
```

`examples/mock_records.json` is **invented test data** (`MOCK-` identifiers, made-up passages), not real papers. Replace it with real extraction output.

## Input: extracted records

A JSON list of records, or an object with a `records` list. One record per reported experiment, following the extraction schema in the project plan.

| Field | Required | Notes |
|---|---|---|
| `record_id` | yes | Unique per record |
| `pmid` or `pmcid` | yes | Provenance |
| `experiment` | yes | Reported assay or intervention |
| `outcome_label` | yes | `supportive`, `contradictory`, `mixed_inconclusive`, or `not_determinable`, relative to the stated endpoint |
| `supporting_text` | yes | Exact source passage |
| `endpoint`, `biological_model`, `finding`, `conditions`, `publication_date` | no | Missing values become `not reported` |
| `review_status` | no | `rejected` records are excluded |
| `node_id` | no | Manual mapping that overrides keyword matching |

## How a record is mapped

1. **Validate.** Records missing provenance, the experiment, an allowed outcome label, or a supporting passage are excluded, with reasons.
2. **Manual override.** If the record has a `node_id`, use it (final-decision nodes are never valid targets).
3. **Keyword match.** Match the node map's terms against the record's experiment, endpoint, and biological model, with word boundaries. The node with the most matched terms wins.
4. **Ties and misses go to a reviewer.** If two nodes match equally, or nothing matches, the record is listed under `unmapped` with the possible nodes.

Keyword matching is deliberately simple and transparent. An LLM classifier could replace step 3 later, as long as its suggestions stay in the same review queue.

## Output: candidate evidence

```json
{
  "counts": {"records": 7, "candidates": 5, "unmapped": 1, "excluded": 1},
  "node_summary": {"beta_mechanism": {"record_count": 1, "directions": {"supports": 1}, "first_reported_year": 2011}},
  "candidates": [{"node_id": "beta_mechanism", "record_id": "mock-01", "proposed_direction": "supports", "supporting_text": "...", "evidence_class": "extracted_literature", "bridge_review_status": "needs_review"}],
  "unmapped": [{"record_id": "mock-05", "reason": "ambiguous: equally matches beta_mechanism, cellular_effect"}],
  "excluded": [{"record_id": "mock-06", "reasons": ["missing supporting_text"]}]
}
```

`first_reported_year` per node supports a later comparison between the order evidence appeared in the literature and the order labyrinth recommends.

## Limits

- Absence of a finding is not a negative result, and a negative assay is not a failed program.
- Published literature misses unpublished failures, so node directions here are biased toward positive findings.
- A matched keyword shows a record is *about* a node, not that it *settles* it. A reviewer decides.

## Adding a scenario

Copy `node_maps/propranolol.json`, list keywords for each node ID in the new scenario, and pass it with `--scenario` and `--node-map`.
