# Annotation Cleanup Notes

Cleanup date: 2026-12-09.

Scope: structural/provenance cleanup only, using `human_annotations.json`, `passage_selection_manifest.json`, `passages_for_annotation.md`, and `evidence_extraction/evaluate.py`. Model predictions, extraction outputs, judge reports, LLM/API calls, and extraction runs were not used.

Scientific correctness of the human reference judgments has not been independently verified.

## Mechanical Corrections

- `36478294` / `PMC9899165:p2`: replaced the placeholder `findings` record with `findings: []`. The passage is marked `relevant_experimental_finding_present: "no"`, the annotation notes identify it as background/study objective only, and the placeholder contained no reported experimental finding.
- `37335657` / `PMC10256395:p3`: replaced the placeholder `findings` record with `findings: []`. The passage is marked `relevant_experimental_finding_present: "no"`, the annotation notes identify it as an introduction/background passage only, and the placeholder stated that no experimental finding was reported.
- `42449025` / `PMC13433490:p1`: replaced the placeholder `findings` record with `findings: []`. The passage is marked `relevant_experimental_finding_present: "no"`, the annotation notes identify it as background only, and the placeholder stated that no experimental finding was reported.
- `36478294` / `PMC9899165:p24`: replaced stitched `supporting_text` containing a literal ellipsis with one contiguous verbatim span from the original passage. The finding and all scientific fields were preserved unchanged; the edit only included the intervening source sentences required for contiguous quote grounding.
- `42449025` / `PMC13433490:p15`: replaced stitched `supporting_text` containing a literal ellipsis with one contiguous verbatim span from the original passage. The finding and all scientific fields were preserved unchanged; the edit only included the intervening source sentence required for contiguous quote grounding.

## Unresolved Issues For Annotator Confirmation

- `42449025` / `PMC13433490:p15`: retained the substantive `findings` entry and its scientific fields. Although the passage is marked `relevant_experimental_finding_present: "no"`, the `findings` entry is not an empty/no-finding placeholder: it contains intervention, biological model, experiment, endpoint, finding, outcome label, and reviewer notes for baseline/randomization characteristics. The original annotator should confirm whether this should remain a reference finding despite the `no` label, or whether it should be converted to `findings: []`.
