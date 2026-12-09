# evidence extraction → labyrinth

Labyrinth's evidence maps are written by hand today. This folder turns published literature into traceable evidence for them.

```
retrieve.py → passage_retrieve.py → extract.py → validate.py → judge.py → report.py → bridge.py → candidate evidence for review
PubMed / PMC     local passage ranker  LLM records  quote checks  field review  draft report  node mapping
```

| Step | Status |
|---|---|
| `retrieve.py`: PubMed search, PMC full text, section-labeled passages | done |
| `passage_retrieve.py`: lexical query ranking over saved local passages | MVP |
| `extract.py`: one-passage-at-a-time grounded LLM candidate records | MVP |
| `validate.py`: schema checks, quotes must appear in the cited passage | source-grounding done |
| `judge.py`: LLM review aid for field support against cited passages | MVP |
| `report.py`: Markdown evidence report for scientist review | MVP |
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

## Local Passage Retrieval

`passage_retrieve.py` ranks passages from an already retrieved local corpus. This is **not** a PubMed search and does not claim to retrieve every relevant paper or passage. It only searches saved `papers/PMID*.json` files.

```bash
python3 evidence_extraction/passage_retrieve.py \
  --corpus evidence_extraction/corpus/propranolol-ih \
  --query "propranolol cAMP HemSC beta adrenergic signaling" \
  --top-k 10 \
  --out /tmp/labyrinth-rag/selected_passages.json
```

Optional filters:

```bash
--pmid 26574555
--section results
```

`--section` matches the saved passage `section` field exactly, such as `abstract`, `methods`, `results`, `discussion`, `introduction`, or `other`. By default, all saved passage kinds are searched, including abstracts, paragraphs, and figure captions.

For experimental extraction, a Results-only retrieval run is often a useful review queue, but it is not the default because relevant source-grounded quotes may also appear in abstracts or figure captions:

```bash
python3 evidence_extraction/passage_retrieve.py \
  --corpus evidence_extraction/corpus/propranolol-ih \
  --query "propranolol cAMP HemSC beta adrenergic signaling" \
  --section results \
  --top-k 10 \
  --out /tmp/labyrinth-rag/results_passages.json
```

Scoring is a transparent lexical baseline:

```text
unique non-stopword query terms matched in passage text / unique non-stopword query terms
```

Tokenization lowercases text and extracts alphanumeric tokens with a small built-in English stopword list. The default `--normalization exact` mode compares tokens exactly and preserves the original baseline ranking. It does not stem words, add synonyms, match phrases, use embeddings, or infer semantic similarity. Scores are lexical relevance scores only; they are not probabilities, scientific confidence, or evidence strength. Passages with zero matched query terms are omitted. Empty or stopword-only queries are rejected.

An optional conservative biomedical normalization mode handles only explicitly configured token variants, currently including the demonstrated `HemSCs`/`hemsc` variation. It does **not** generally strip trailing `s` from biomedical terms.

```bash
python3 evidence_extraction/passage_retrieve.py \
  --corpus evidence_extraction/corpus/propranolol-ih \
  --query "propranolol cAMP HemSC" \
  --normalization biomedical \
  --top-k 10 \
  --out /tmp/labyrinth-rag/selected_passages_biomedical.json
```

Output preserves source provenance and text unchanged: `pmid`, `pmcid`, `title`, `publication_date`, `passage_id`, `section`, `section_title`, `kind`, and `text`, plus `rank`, `score`, and `matched_terms`.

### Handoff to Extraction

`extract.py` already supports repeated or comma-separated `--passage-id` values through its existing filter parser. To extract from selected passages, pass the retrieved IDs explicitly:

```bash
python3 evidence_extraction/extract.py \
  --corpus <retrieved corpus directory> \
  --out /tmp/labyrinth-rag/candidate_records.json \
  --report /tmp/labyrinth-rag/extraction_report.json \
  --model qwen/qwen3.8-27b \
  --passage-id PMC4704871:p22,PMC4704871:p24 \
  --max-passages 2
```

Extraction order follows the corpus file and passage order used by `extract.py`, not necessarily the retrieval rank. Set `--max-passages` to at least the number of selected passage IDs, or omit it, so the selected set is not unintentionally truncated. If passage retrieval returns `results: []`, stop rather than running unfiltered extraction.

## Bridge

The bridge only **proposes**. It writes a separate candidate-evidence file and:

- never edits the scenario JSON
- never changes a node's status or confidence
- never sends anything to the planner, so extracted literature cannot leak outcomes into a historical replay
- marks every candidate `bridge_review_status: needs_review` for a scientist to accept or reject
- preserves source `passage_id` and optional `intervention` when present
- preserves `proposed_direction` for compatibility, but this is not scientific approval; both mapping and direction require review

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

## Extraction MVP

`extract.py` reads retrieved `papers/PMID*.json` files, sends one passage per LLM request, writes candidate records, and includes the existing source-grounding validation report. It never calls `bridge.py`, edits scenario JSON, changes node status or confidence, or sends candidates to the planner.

```bash
python3 evidence_extraction/extract.py \
  --corpus evidence_extraction/corpus/propranolol-ih \
  --out evidence_extraction/examples/llm_candidate_records.json \
  --report evidence_extraction/examples/llm_extraction_report.json \
  --model <model ID> \
  --max-passages 5
```

For a reproducible one-passage smoke test, add filters:

```bash
python3 evidence_extraction/extract.py \
  --corpus <retrieved corpus directory> \
  --out /tmp/llm_candidate_records.json \
  --report /tmp/llm_extraction_report.json \
  --model <model ID> \
  --pmid 26574555 \
  --passage-id PMC4704871:p22 \
  --max-passages 1
```

The extractor uses `GROQ_API_KEY` from the environment and does not print it. `--model` is required so runs record the model ID explicitly. API errors, malformed model JSON, and truncated outputs produce report errors and no fallback records for that passage.

The LLM is instructed to return zero records when a passage does not explicitly describe a relevant experimental finding. The extractor assigns `record_id`, `pmid`, `pmcid`, `passage_id`, and `review_status: unreviewed` programmatically, so it does not trust model-generated provenance or approval status. The optional `intervention` field should name the intervention actually tested in the passage, such as isoprenaline or propranolol, only when explicitly reported; it must not default to the scenario drug.

`supporting_text` must be one contiguous, verbatim substring of the supplied passage. The extractor must not join separated sentences, skip intervening source text, insert ellipses, or rewrite punctuation. If a finding requires separated source material, either choose one contiguous span long enough to support the record, including intervening source text, or create separate records; the schema does not support multi-span quotes.

Future extraction outputs include reproducibility metadata: `model`, `prompt_version`, `prompt_sha256`, and request configuration (`temperature`, `max_tokens`, and `response_format`). The current extraction prompt version is `passage_grounded_extraction_v2_contiguous_quote`.

### Development Checkpoint

One development smoke test after adding the contiguous-quote instruction produced 2 candidate records, 1 source-grounding pass, 1 `QUOTE_NOT_FOUND` failure, and 0 API errors. The failed ERK record still stitched noncontiguous source spans rather than returning one contiguous quote. This is a development observation only; it is not an evaluation accuracy estimate, not evidence of model improvement or regression rates, and not scientific evidence.

The original candidate records and extraction report from that smoke test should be preserved unchanged. Do not repair, overwrite, or relabel them; use the failure to guide future development and review.

## Input: extracted records

A JSON list of records, or an object with a `records` list. One record per reported experiment, following the extraction schema in the project plan.

| Field | Required | Notes |
|---|---|---|
| `record_id` | yes | Unique per record |
| `pmid` | yes | Source paper in the retrieved corpus |
| `passage_id` | yes for `validate.py` | Source passage within `papers/PMID<pmid>.json`; required for source-grounding validation |
| `pmcid` | no | Additional provenance when available |
| `experiment` | yes | Reported assay or intervention |
| `outcome_label` | yes | `supportive`, `contradictory`, `mixed_inconclusive`, or `not_determinable`, relative to the stated endpoint |
| `supporting_text` | yes | Exact source passage |
| `endpoint`, `biological_model`, `intervention`, `finding`, `conditions`, `publication_date` | no | Missing values become `not reported`; `intervention` is the explicitly tested intervention, not the scenario drug by default |
| `review_status` | no | `rejected` records are excluded |
| `node_id` | no | Manual mapping that overrides keyword matching |

## Source-grounding validation

`validate.py` checks extracted records against retrieved paper files before they are bridged to scenario nodes. It writes a separate report and never edits input records, retrieved papers, scenario JSON, node status, confidence, or planner state.

```bash
python3 evidence_extraction/validate.py \
  --records evidence_extraction/examples/pubmed_records.json \
  --corpus evidence_extraction/corpus/propranolol-ih \
  --out evidence_extraction/examples/pubmed_validation_report.json
```

The validator accepts the same record-file shape as the bridge: a JSON list, or an object with a `records` list. For each record it checks:

- Required fields have the expected type and are not empty: `record_id`, `pmid`, `passage_id`, `experiment`, `outcome_label`, and `supporting_text`.
- `outcome_label` is one of `supportive`, `contradictory`, `mixed_inconclusive`, or `not_determinable`.
- `record_id` is not duplicated within the record file.
- `pmid` identifies a paper present in the supplied retrieved corpus.
- `passage_id` exists within that PMID's paper JSON.
- `supporting_text` occurs inside that cited passage after whitespace normalization only.

Quote matching is exact substring matching after collapsing whitespace. It does not use fuzzy matching, an LLM, or semantic similarity. The report preserves the original `supporting_text` and the cited source passage text when available.

Missing optional scientific fields such as `endpoint`, `biological_model`, `finding`, `conditions`, and `publication_date` are warnings, not errors. They stay missing; the validator does not invent biological models, doses, concentrations, sample sizes, costs, time estimates, QC verdicts, planner actions, or conclusions from an abstract.

The output report uses `source_grounding_passed`. This means only that the record structure is valid and the quoted text is located in the cited passage. It is not `scientifically_verified`, does not prove that the quote supports every extracted field, does not validate the outcome interpretation, and does not assess study reliability. Human review remains separate.

Existing hand-written example records were created before `passage_id` was required, so they may fail source-grounding validation until explicit passage provenance is added. Do not automatically rewrite them; use the report to identify missing provenance.

## LLM Field-Support Review

`judge.py` is an automated review aid. It checks whether individual extracted fields appear supported by the original cited passage. It is not scientific verification, scientist approval, study-quality assessment, or a replacement for independent human evaluation.

```bash
python3 evidence_extraction/judge.py \
  --records /tmp/labyrinth-eval/candidate_records.json \
  --corpus <retrieved corpus directory> \
  --out /tmp/labyrinth-eval/judge_report.json \
  --model qwen/qwen3.8-27b \
  --max-records 10
```

The judge uses `GROQ_API_KEY` from the environment and does not print it. It first reuses source-grounding validation. Records that fail quote grounding, have missing papers, or cite missing passages are marked `skipped_source_grounding_failed` and are not sent to the model.

For source-grounded records, the model receives only the candidate record and the cited passage. Passage text and candidate content are treated as data, not instructions. The model reviews:

- `intervention`
- `biological_model`
- `endpoint`
- `conditions`, when present
- `finding`
- `outcome_label`

Allowed field judgments are:

- `supported_by_passage`
- `unsupported_by_passage`
- `contradicted_by_passage`
- `insufficient_context`
- `not_applicable`

Flagged fields require a short source-based explanation. The judge is instructed not to infer clinical efficacy from cellular findings, not to confuse comparators with target interventions, not to invent hypotheses for ambiguous `outcome_label` values, and not to use outside knowledge.

Each record receives one status:

- `no_issue_flagged`
- `issues_flagged`
- `insufficient_context`
- `skipped_source_grounding_failed`
- `error`

API failures, malformed model JSON, and truncated outputs are explicit `error` records. They are never converted into passing judgments or fallback scientific assessments. The report is separate and never overwrites candidate records, repairs fields, excludes downstream records, calls `bridge.py`, or updates planner state.

## Draft Evidence Report

`report.py` combines candidate extraction records, a validation report, and an optional judge report into a Markdown report for scientist review.

```bash
python3 evidence_extraction/report.py \
  --records /tmp/labyrinth-eval/candidate_records.json \
  --validation-report /tmp/labyrinth-eval/validation_report.json \
  --judge-report /tmp/labyrinth-eval/judge_report.json \
  --out /tmp/labyrinth-eval/evidence_report.md
```

The report preserves all candidate records, including failed or unreviewed records. Missing validation or judge entries are shown as `not evaluated`, never as passed. It displays each record's PMID, PMCID, passage ID, intervention, biological model, experiment, endpoint, conditions when present, extracted finding, extracted outcome label, exact supporting quote, source-grounding status, validation errors, judge status, and field-level concerns.

The report starts with this disclaimer:

```text
Draft evidence report for scientist review. Quote grounding and automated review do not establish scientific correctness, study quality, or support for clinical use.
```

`report.py` does not generate a runnable Labyrinth scenario, assign confidence, infer costs, recommend planner actions, exclude records, approve records, call `bridge.py`, or modify scientific state.

## Small Extraction Evaluation Pilot

Use `examples/human_annotation_template.json` for manual reference labels. This is a small workflow for prompt and pipeline evaluation, not proof of generalization.

Recommended protocol:

- Select approximately 10-15 passages from 3-5 retrieved papers.
- Include supportive, negative or mixed, and irrelevant/background passages where available.
- Manually annotate passages before inspecting model outputs.
- Separate prompt-development passages from held-out evaluation passages.
- Allow multiple findings per passage when the passage explicitly reports multiple experimental findings.
- Distinguish `not reported` from a negative experimental finding. Missing intervention, model, endpoint, dose, or conditions should stay missing or `not reported`.
- Evaluate quote grounding separately from scientific field correctness. `validate.py` checks whether the quote appears in the cited passage; it does not verify that every extracted scientific field is correct.
- Report missed findings, unsupported extractions, incorrect interventions, incorrect biological models/endpoints, invalid outcome labels, and quote-grounding failures separately.
- Treat bridge keyword mapping as a node suggestion for review, not scientific approval or evidence-map application.

### Offline Extraction Evaluation

`evaluate.py` evaluates extraction records against independently created human annotations. It does not run extraction, call an LLM, judge semantic equivalence automatically, or generate reference answers.

Human reference annotations must be written before inspecting model predictions. After predictions exist, a reviewer creates a separate one-to-one matching worksheet. A match means the same underlying experimental finding, even if wording differs or an extracted field is wrong. Field correctness is judged separately by the reviewer.

Prepare a blank matching worksheet:

```bash
python3 evidence_extraction/evaluate.py prepare-review \
  --predictions /tmp/labyrinth-eval/candidate_records.json \
  --references evaluation/evidence_extraction_pilot/human_annotations.json \
  --out /tmp/labyrinth-eval/matching_review.json
```

Score a completed worksheet:

```bash
python3 evidence_extraction/evaluate.py score-review \
  --predictions /tmp/labyrinth-eval/candidate_records.json \
  --references evaluation/evidence_extraction_pilot/human_annotations.json \
  --review /tmp/labyrinth-eval/matching_review.json \
  --validation-report /tmp/labyrinth-eval/validation_report.json \
  --out /tmp/labyrinth-eval/evaluation_report.json
```

The worksheet groups predictions and reference findings by `pmid` and `passage_id` and contains blank review fields:

```json
{
  "pmid": "...",
  "passage_id": "...",
  "predictions": [{"record_id": "..."}],
  "reference_findings": [{"finding_id": "..."}],
  "review": {
    "review_complete": false,
    "matches": [{"prediction_record_id": "", "reference_finding_id": "", "field_judgments": {"intervention": "", "biological_model": "", "endpoint": "", "outcome_label": "", "finding": ""}}],
    "unmatched_prediction_record_ids": [],
    "unmatched_reference_finding_ids": []
  }
}
```

If a human finding has `finding_id`, the evaluator uses it. Otherwise it derives `ref-<pmid>-<passage_id-slug>-<1-based-index>` from annotation order. This preserves compatibility with the existing annotation template without editing held-out annotations.

Scoring requires every evaluated passage to have `review_complete: true`. Unreviewed predictions do not silently become false positives, and unreviewed reference findings do not silently become false negatives. Incomplete review produces an error rather than headline metrics.

Finding-level metrics use explicit human review decisions:

- TP = matched finding pairs
- FP = explicitly unmatched predictions
- FN = explicitly unmatched reference findings
- precision = TP / (TP + FP)
- recall = TP / (TP + FN)
- F1 = 2TP / (2TP + FP + FN)

Undefined denominators are reported as `null` with an explanatory note. They are not treated as perfect performance.

For matched findings, reviewers label `intervention`, `biological_model`, `endpoint`, `outcome_label`, and `finding` as `correct`, `incorrect`, or `not_assessable`. Field accuracy is computed only over assessable judgments. The evaluator does not use string equality or an LLM judge for scientific field correctness.

Source-grounding validation remains separate. Passing quote validation is not scientific verification, and failed-grounding predictions are not automatically removed from primary extraction metrics because that could inflate performance. The optional validation report is summarized separately and checked against prediction record IDs.

This evaluator measures extraction on supplied passages. It does not evaluate PubMed coverage, local passage retrieval quality, evidence-map bridge correctness, or generalization. No actual performance results exist until human annotations and matching review are completed.

Suggested pilot commands, with outputs outside the repo:

```bash
python3 evidence_extraction/extract.py \
  --corpus <retrieved corpus directory> \
  --out /tmp/labyrinth-eval/candidate_records.json \
  --report /tmp/labyrinth-eval/extraction_report.json \
  --model qwen/qwen3.8-27b \
  --max-passages 15

python3 evidence_extraction/validate.py \
  --records /tmp/labyrinth-eval/candidate_records.json \
  --corpus <retrieved corpus directory> \
  --out /tmp/labyrinth-eval/validation_report.json

python3 evidence_extraction/bridge.py \
  --records /tmp/labyrinth-eval/candidate_records.json \
  --out /tmp/labyrinth-eval/candidate_evidence.json
```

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
