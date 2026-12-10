import json
import traceback

import streamlit as st

from evidence_extraction.streamlit_demo import (
    DEFAULT_MODEL,
    DemoConfig,
    build_passage_query,
    build_pubmed_query,
    extraction_coverage,
    load_saved_development_run,
    prepare_recovery_run,
    create_run_dir,
    run_demo_pipeline,
)


st.set_page_config(page_title="Draft Evidence Report Demo", layout="wide")

st.title("Draft evidence report for scientist review")
st.caption(
    "This demo retrieves papers, ranks local passages, extracts passage-grounded candidate records, "
    "validates quote grounding, and optionally runs an LLM field-support review. It does not approve evidence, "
    "claim comprehensive PubMed coverage, generate planner-ready scenarios, or update scientific state."
)

mode = st.radio("Mode", ["View saved development run", "Generate new draft report"], horizontal=True)

if mode == "View saved development run":
    st.info("Saved development run—not a newly generated report.")
    try:
        saved = load_saved_development_run()
        st.write(f"Saved run directory: `{saved['run_dir']}`")
        st.write(f"Markdown report: `{saved['report_path']}`")
        st.write(f"Provenance metadata: `{saved['provenance_path']}`")

        if saved["run_config"]:
            st.subheader("Saved run configuration")
            config = saved["run_config"]
            st.write(f"Research question: {config.get('research_question', 'not recorded')}")
            st.json(config)
        else:
            st.warning("Original run configuration was not available from saved metadata.")

        provenance = saved["provenance"]
        coverage = provenance.get("coverage", {})
        if coverage:
            cols = st.columns(4)
            cols[0].metric("Passages", coverage.get("selected_successful_passages", "n/a"))
            cols[1].metric("Candidate records", coverage.get("candidate_records", saved.get("candidate_count") or "n/a"))
            cols[2].metric("Duplicate IDs", len(coverage.get("duplicate_record_ids", [])))
            cols[3].metric("Source runs", len({p.get("source_run") for p in provenance.get("passages", [])}))

        validation = saved.get("validation")
        if validation:
            st.subheader("Saved validation summary")
            st.json(validation.get("counts", {}))
            warning_counts = {}
            for item in validation.get("records", []):
                for warning in item.get("warnings", []):
                    warning_counts[warning["code"]] = warning_counts.get(warning["code"], 0) + 1
            if warning_counts:
                st.warning("Validation warnings preserved: " + ", ".join(f"{key}={value}" for key, value in sorted(warning_counts.items())))

        st.subheader("Saved Markdown report")
        st.markdown(saved["report_text"])
        st.download_button("Download saved Markdown report", saved["report_text"], file_name="saved_development_evidence_report.md")
        if saved.get("candidate_text"):
            st.download_button("Download saved candidate-record JSON", saved["candidate_text"], file_name="saved_candidate_records.json")
        st.info("Quote grounding does not establish scientific correctness or relevance. This saved report preserves all records and warnings, including findings about other interventions.")
    except Exception as error:
        st.error(f"Could not load saved development run: {error}")
    st.stop()

with st.form("evidence_demo_form"):
    drug = st.text_input("Drug", placeholder="propranolol")
    disease = st.text_input("Disease", placeholder="infantile hemangioma")
    question = st.text_area("Research question", placeholder="What published experimental or clinical findings address safety and efficacy?")
    topic_keywords = st.text_input(
        "PubMed topic keywords (optional)",
        placeholder='cAMP OR MAPK OR "hemangioma stem cells"',
        help="Added to PubMed search as keywords. The full natural-language research question is used for local passage ranking instead.",
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        max_papers = st.number_input("Maximum papers screened", min_value=1, max_value=30, value=5, step=1)
    with col_b:
        max_passages = st.number_input("Passage cap", min_value=1, max_value=30, value=8, step=1)
    with col_c:
        include_judge = st.checkbox("Run optional LLM field review", value=False)

    with st.expander("Advanced retrieval options"):
        require_full_text = st.checkbox("Require PMC full text", value=False)
        include_reviews = st.checkbox("Include reviews/editorials/letters", value=False)
        normalization = st.selectbox("Passage ranking normalization", ["biomedical", "exact"], index=0)
        st.text_input("Extraction model", value=DEFAULT_MODEL, disabled=True)
    st.warning(
        "Publication-type filtering is based on metadata and may miss overview-style articles. "
        "Included papers are not guaranteed to be primary research."
    )

    pubmed_preview = build_pubmed_query(
        drug,
        disease,
        topic_keywords=topic_keywords,
        require_full_text=require_full_text,
    )
    passage_preview = build_passage_query(drug, disease, question)
    if pubmed_preview:
        st.code(pubmed_preview, language="text")
        st.caption("PubMed query. The research question is used later for local passage ranking, not appended verbatim to PubMed search.")
    if passage_preview:
        st.caption(f"Local passage-ranking query: {passage_preview}")

    submitted = st.form_submit_button("Generate draft report", type="primary")

if submitted:
    if not drug.strip() or not disease.strip() or not question.strip():
        st.error("Drug, disease, and research question are required.")
    else:
        config = DemoConfig(
            drug=drug.strip(),
            disease=disease.strip(),
            question=question.strip(),
            topic_keywords=topic_keywords.strip(),
            max_papers=int(max_papers),
            max_passages=int(max_passages),
            include_judge=include_judge,
            normalization=normalization,
            require_full_text=require_full_text,
            include_reviews=include_reviews,
        )
        run_dir = create_run_dir(config)
        progress = st.empty()

        def show_progress(message):
            progress.info(message)

        try:
            result = run_demo_pipeline(config, run_dir, progress=show_progress)
            progress.empty()
            st.session_state["last_demo_result"] = result
        except Exception as error:
            progress.empty()
            st.session_state["last_demo_result"] = {
                "status": "error",
                "run_dir": run_dir,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }

result = st.session_state.get("last_demo_result")
if result:
    st.divider()
    st.subheader("Run status")
    st.write(f"Run directory: `{result['run_dir']}`")

    if result["status"] == "no_search_results":
        st.warning("PubMed returned zero results for the displayed query. Stopping before passage retrieval and extraction.")
    elif result["status"] == "no_included_papers":
        st.warning("PubMed returned papers, but none passed the screening filters. Stopping before passage retrieval and extraction.")
    elif result["status"] == "no_passages":
        st.warning("No local passages matched the research question. Stopping before extraction; no unfiltered extraction was run.")
    elif result["status"] == "missing_groq_api_key":
        st.error("GROQ_API_KEY is not set in the environment. Stopping before extraction.")
    elif result["status"] == "error":
        st.error("Operational error while running the demo.")
        st.code(result["error"])
        with st.expander("Traceback"):
            st.code(result["traceback"])
    elif result["status"] == "complete":
        counts = result["counts"]
        cols = st.columns(6)
        cols[0].metric("Papers screened", counts["papers_screened"])
        cols[1].metric("Papers included", counts["papers_included"])
        cols[2].metric("Passages", counts["passages_selected"])
        cols[3].metric("Candidates", counts["candidate_records"])
        cols[4].metric("Grounded", counts["source_grounding_passed"])
        cols[5].metric("Warnings", counts["validation_warnings"])

        validation = json.loads(result["validation_report"].read_text(encoding="utf-8"))
        selected_passages = json.loads(result["selected_passages"].read_text(encoding="utf-8"))
        extraction_report = json.loads(result["extraction_report"].read_text(encoding="utf-8"))
        coverage = extraction_coverage(extraction_report)
        warning_counts = {}
        for item in validation.get("records", []):
            for warning in item.get("warnings", []):
                warning_counts[warning["code"]] = warning_counts.get(warning["code"], 0) + 1
        if warning_counts:
            st.warning("Validation warnings: " + ", ".join(f"{key}={value}" for key, value in sorted(warning_counts.items())))

        st.subheader("Extraction coverage")
        cov_cols = st.columns(4)
        cov_cols[0].metric("Selected passages", coverage["selected_passages"])
        cov_cols[1].metric("Processed", coverage["successfully_processed_passages"])
        cov_cols[2].metric("Empty extractions", coverage["successful_empty_extractions"])
        cov_cols[3].metric("Failed", coverage["failed_passages"])
        if coverage["failures"]:
            st.error("Partial report: one or more selected passages failed operationally. Failed passages are not no-evidence results.")
            for failure in coverage["failures"]:
                st.write(f"- PMID `{failure['pmid']}` / `{failure['passage_id']}`: `{failure['error_code']}` — {failure['message']}")
            if st.button("Prepare recovery run for failed passages"):
                try:
                    recovery = prepare_recovery_run(result["run_dir"])
                    if recovery["status"] == "prepared":
                        st.success(f"Prepared recovery run: `{recovery['recovery_dir']}`")
                        st.code(recovery["command"], language="bash")
                    else:
                        st.info("No failed passages require recovery.")
                except Exception as error:
                    st.error(f"Could not prepare recovery run: {error}")

        st.subheader("Selected passages")
        st.caption(
            "Lexical score and matched terms indicate nonzero query-term overlap only; they do not establish scientific relevance to the research question."
        )
        for passage in selected_passages.get("results", []):
            with st.expander(f"{passage['rank']}. PMID {passage['pmid']} / {passage['passage_id']} — score {passage['score']:.3f}"):
                st.write(f"Section: `{passage.get('section')}` / {passage.get('section_title') or 'not reported'}")
                st.write("Matched terms: " + (", ".join(passage.get("matched_terms", [])) or "none"))
                st.code(passage.get("text", ""), language="text")

        report_text = result["markdown_report"].read_text(encoding="utf-8")
        records_text = result["predictions"].read_text(encoding="utf-8")
        st.subheader("Draft Markdown report")
        st.markdown(report_text)

        st.download_button("Download Markdown report", report_text, file_name="draft_evidence_report.md")
        st.download_button("Download candidate-record JSON", records_text, file_name="candidate_records.json")

        st.info(
            "Quote grounding and optional LLM review are not scientific approval. "
            "A scientist must review the evidence before any downstream use."
        )
