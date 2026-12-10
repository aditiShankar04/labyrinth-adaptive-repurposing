import html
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
    presentation_cards,
    presentation_overview,
    prepare_recovery_run,
    readable_conditions,
    readable_validation_messages,
    readable_warning_summary,
    create_run_dir,
    run_demo_pipeline,
)


st.set_page_config(page_title="Literature Evidence Workbench", layout="wide")

st.markdown(
    """
    <style>
      :root {
        --lab-page: #f5f2e9;
        --lab-surface: #fbf9f3;
        --lab-ink: #19162f;
        --lab-muted: #5d5a78;
        --lab-line: rgba(25, 22, 47, 0.16);
        --lab-line-strong: rgba(25, 22, 47, 0.28);
        --lab-accent: #3b4fc4;
        --lab-accent-strong: #2b3a9e;
        --lab-accent-soft: rgba(59, 79, 196, 0.10);
        --lab-coral: #cf6a55;
      }

      .stApp {
        background:
          radial-gradient(circle at -15% -20%, rgba(139, 149, 224, 0.16), transparent 38rem),
          radial-gradient(circle at 110% 10%, rgba(150, 190, 215, 0.17), transparent 36rem),
          var(--lab-page);
        color: var(--lab-ink);
      }

      .block-container {
        max-width: 1120px;
        padding-top: 2.4rem;
        padding-bottom: 4rem;
      }

      .lab-hero {
        margin: 0 0 1.4rem;
        padding: 1.2rem 1.35rem 1.35rem;
        border: 1px solid var(--lab-line);
        border-top: 2px solid var(--lab-accent);
        border-radius: 12px;
        background: rgba(251, 249, 243, 0.86);
        box-shadow: 0 10px 28px rgba(25, 22, 47, 0.08);
      }

      .lab-wordmark {
        margin: 0;
        font-family: "Basheq Vintage", Georgia, "Times New Roman", serif;
        font-size: clamp(2.6rem, 7vw, 4.9rem);
        font-weight: 400;
        line-height: 1.02;
        color: var(--lab-ink);
        letter-spacing: 0;
      }

      .lab-heading {
        margin: 0.15rem 0 0;
        font-family: Georgia, "Times New Roman", serif;
        font-size: clamp(1.35rem, 2.4vw, 1.85rem);
        font-weight: 400;
        line-height: 1.2;
        color: var(--lab-ink);
      }

      .lab-subtitle {
        margin: 0.55rem 0 0;
        max-width: 760px;
        color: var(--lab-muted);
        font-size: 0.98rem;
        line-height: 1.5;
      }

      h1, h2, h3 {
        color: var(--lab-ink) !important;
        font-family: Georgia, "Times New Roman", serif !important;
        font-weight: 400 !important;
        letter-spacing: -0.005em;
      }

      p, li, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: var(--lab-ink);
      }

      [data-testid="stCaptionContainer"], .st-emotion-cache-1v0mbdj, small {
        color: var(--lab-muted) !important;
      }

      div[data-testid="stForm"],
      div[data-testid="stExpander"],
      div[data-testid="stMetric"],
      div[data-testid="stJson"],
      div[data-testid="stCodeBlock"],
      .stDownloadButton,
      .stAlert {
        border-radius: 10px !important;
      }

      div[data-testid="stForm"], div[data-testid="stExpander"] {
        border: 1px solid var(--lab-line) !important;
        background: rgba(251, 249, 243, 0.76) !important;
        box-shadow: 0 10px 28px rgba(25, 22, 47, 0.06);
      }

      div[data-testid="stMetric"] {
        padding: 0.7rem 0.85rem;
        border: 1px solid var(--lab-line);
        background: rgba(25, 22, 47, 0.035);
      }

      input, textarea, select {
        border-color: rgba(25, 22, 47, 0.28) !important;
        border-radius: 10px !important;
        background: rgba(251, 249, 243, 0.72) !important;
        color: var(--lab-ink) !important;
      }

      input:focus, textarea:focus, select:focus {
        border-color: var(--lab-accent) !important;
        box-shadow: 0 0 0 2px rgba(59, 79, 196, 0.16) !important;
      }

      .stButton > button, .stDownloadButton > button, button[kind="primary"] {
        border: 1px solid var(--lab-accent) !important;
        border-radius: 999px !important;
        background: var(--lab-accent) !important;
        color: #fbf9f3 !important;
        font-weight: 500 !important;
        letter-spacing: 0.01em;
        box-shadow: none !important;
      }

      .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: var(--lab-accent-strong) !important;
        background: var(--lab-accent-strong) !important;
        color: #fbf9f3 !important;
      }

      .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
        outline: 2px solid var(--lab-accent) !important;
        outline-offset: 2px !important;
      }

      .stAlert {
        border: 1px solid var(--lab-line-strong);
        background: rgba(251, 249, 243, 0.92) !important;
      }

      div[data-baseweb="notification"] {
        border-radius: 10px;
      }

      pre, code, div[data-testid="stCodeBlock"] {
        font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace !important;
      }

      pre {
        border: 1px solid rgba(59, 79, 196, 0.18) !important;
        border-left: 3px solid rgba(59, 79, 196, 0.45) !important;
        border-radius: 10px !important;
        background: rgba(25, 22, 47, 0.045) !important;
      }

      blockquote {
        margin: 1rem 0;
        padding: 0.8rem 1rem;
        border-left: 3px solid rgba(59, 79, 196, 0.45);
        border-radius: 0 10px 10px 0;
        background: rgba(59, 79, 196, 0.07);
        color: var(--lab-muted);
      }

      hr {
        border-color: var(--lab-line) !important;
      }

      .finding-card {
        margin: 0 0 1rem;
        padding: 1rem 1.1rem;
        border: 1px solid var(--lab-line);
        border-top: 2px solid var(--lab-accent);
        border-radius: 12px;
        background: rgba(251, 249, 243, 0.88);
        box-shadow: 0 10px 28px rgba(25, 22, 47, 0.055);
      }

      .finding-card h3 {
        margin: 0 0 0.55rem;
        font-size: 1.1rem;
      }

      .finding-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem 0.7rem;
        margin: 0.7rem 0;
        color: var(--lab-muted);
        font-size: 0.92rem;
      }

      .finding-pill {
        display: inline-flex;
        gap: 0.25rem;
        align-items: baseline;
        padding: 0.2rem 0.55rem;
        border: 1px solid var(--lab-line);
        border-radius: 999px;
        background: rgba(25, 22, 47, 0.035);
      }

      .finding-pill strong {
        color: var(--lab-ink);
        font-weight: 600;
      }

      .quote-box {
        margin: 0.75rem 0 0;
        padding: 0.75rem 0.9rem;
        border-left: 3px solid rgba(59, 79, 196, 0.45);
        border-radius: 0 10px 10px 0;
        background: rgba(59, 79, 196, 0.07);
        color: var(--lab-ink);
        font-size: 0.96rem;
        line-height: 1.55;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
      }

      .issue-text {
        color: #9c2222;
        font-weight: 600;
      }

      .compact-meta {
        color: var(--lab-muted);
        font-size: 0.9rem;
        line-height: 1.45;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="lab-hero">
      <h1 class="lab-heading">Literature Evidence Workbench</h1>
      <p class="lab-subtitle"><strong>From research questions to source-linked draft evidence.</strong></p>
      <p class="lab-subtitle">Search biomedical literature, extract experimental findings, and inspect source quotes and automated review flags. All outputs are drafts requiring human review.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.expander("Scope and limitations"):
    st.markdown(
        """
        - Searches a capped set of PubMed results and accessible source material; does not provide comprehensive literature coverage.
        - Passage ranking uses lexical matching and does not establish scientific relevance.
        - Quote grounding checks source text and provenance, not scientific correctness.
        - Optional LLM field review is an automated review aid, not scientist approval or study-quality assessment.
        - Does not generate planner-ready scenarios or modify Labyrinth scientific state.
        """
    )


def format_metric(value):
    return "Not evaluated" if value is None else value


def normalized_coverage_from_provenance(provenance):
    coverage = (provenance or {}).get("coverage") or {}
    selected = coverage.get("manifest_passages") or coverage.get("selected_passages")
    processed = coverage.get("selected_successful_passages") or coverage.get("successfully_processed_passages")
    if selected is None and processed is None:
        return None
    return {
        "selected_passages": selected,
        "successfully_processed_passages": processed,
    }


def render_overview(records_doc, validation_doc=None, judge_doc=None, coverage=None):
    overview = presentation_overview(records_doc, validation_doc, judge_doc, coverage=coverage)
    quote = overview["quote_checks"]
    st.subheader("Results overview")
    cols = st.columns(4)
    cols[0].metric("Candidate findings", overview["candidate_findings"])
    cols[1].metric("Source papers in records", overview["source_papers_represented"])
    quote_text = f"{format_metric(quote['passed'])} / {format_metric(quote['failed'])} / {format_metric(quote['not_evaluated'])}"
    cols[2].metric("Quote checks passed / failed / not evaluated", quote_text)
    if coverage and coverage.get("selected_passages") is not None and coverage.get("successfully_processed_passages") is not None:
        cols[3].metric("Processed passages", f"{coverage['successfully_processed_passages']} / {coverage['selected_passages']}")
    else:
        cols[3].metric("Processed passages", "Not available")
    st.caption("Source papers represented in extracted records are distinct from papers screened or included during retrieval.")


def source_links(record):
    links = []
    pmid = str(record.get("pmid") or "")
    pmcid = str(record.get("pmcid") or "")
    if pmid.isdigit():
        links.append(f"[PubMed](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)")
    if pmcid.startswith("PMC") and pmcid[3:].isdigit():
        links.append(f"[PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/)")
    return " · ".join(links) if links else "No valid PubMed/PMC links available"


def render_finding_cards(records_doc, validation_doc=None, judge_doc=None):
    cards = presentation_cards(records_doc, validation_doc, judge_doc)
    if not cards:
        st.info("No candidate findings are available in this run.")
        return

    st.subheader("Candidate findings")
    st.caption("All candidate records are shown in their existing order. Intervention labels are model outputs and are not normalized or relabeled here.")
    for card in cards:
        record = card["record"]
        validation = card["validation"]
        judge_summary = card["judge"]
        with st.container(border=True):
            st.markdown(f"### Finding {card['index']}")
            st.write(record.get("finding") or "Finding text not reported.")
            st.markdown(
                "<div class=\"finding-meta\">"
                f"<span class=\"finding-pill\"><strong>Intervention</strong> {html.escape(str(record.get('intervention') or 'not reported'))}</span>"
                f"<span class=\"finding-pill\"><strong>Model</strong> {html.escape(str(record.get('biological_model') or 'not reported'))}</span>"
                f"<span class=\"finding-pill\"><strong>Quote check</strong> {html.escape(validation['status'])}</span>"
                f"<span class=\"finding-pill\"><strong>Automated review</strong> {html.escape(judge_summary['status'])}</span>"
                "</div>",
                unsafe_allow_html=True,
            )
            if validation["status"] == "Failed":
                st.markdown("<p class=\"issue-text\">Quote grounding failed; inspect validation errors below.</p>", unsafe_allow_html=True)
            if judge_summary["status"].startswith("Error") or judge_summary["issues"]:
                st.markdown("<p class=\"issue-text\">Automated review flagged issues/errors; inspect details below.</p>", unsafe_allow_html=True)
            st.markdown(source_links(record))
            quote = record.get("supporting_text") or "Supporting quote not reported."
            st.markdown(f"<div class=\"quote-box\">{html.escape(str(quote))}</div>", unsafe_allow_html=True)
            with st.expander("Record details"):
                st.write(f"Experiment: {record.get('experiment') or 'not reported'}")
                st.write(f"Endpoint: {record.get('endpoint') or 'not reported'}")
                condition_items = readable_conditions(record.get("conditions"))
                if condition_items:
                    st.write("Conditions:")
                    for key, value in condition_items:
                        st.write(f"- {key}: {value}")
                else:
                    st.write("Conditions not reported.")
                st.write(f"Extracted outcome label—not approval: {record.get('outcome_label') or 'not reported'}")
                st.markdown(
                    f"<p class=\"compact-meta\">Record ID: <code>{html.escape(str(record.get('record_id') or 'not reported'))}</code><br>"
                    f"PMID: <code>{html.escape(str(record.get('pmid') or 'not reported'))}</code> · "
                    f"PMCID: <code>{html.escape(str(record.get('pmcid') or 'not reported'))}</code> · "
                    f"Passage ID: <code>{html.escape(str(record.get('passage_id') or 'not reported'))}</code></p>",
                    unsafe_allow_html=True,
                )
                st.write("Validation errors:")
                for message in readable_validation_messages(validation["errors"], "No quote-validation errors."):
                    st.write(f"- {message}")
                st.write("Validation warnings:")
                for message in readable_validation_messages(validation["warnings"], "No validation warnings."):
                    st.write(f"- {message}")
                if judge_doc:
                    judge_index = {item.get("record_id"): item for item in judge_doc.get("records", []) if item.get("record_id")}
                    judge_entry = judge_index.get(record.get("record_id"))
                    st.write("Judge field judgments:")
                    field_judgments = (judge_entry or {}).get("field_judgments", {})
                    if field_judgments:
                        for field, result in sorted(field_judgments.items()):
                            explanation = result.get("explanation") or "No explanation provided."
                            st.write(f"- {field}: {result.get('judgment', 'not evaluated')} — {explanation}")
                    else:
                        st.write("- Not evaluated")
                    if judge_entry and judge_entry.get("status") == "error":
                        st.write(f"Judge error: {judge_entry.get('error_code')} — {judge_entry.get('message')}")
                else:
                    st.write("Judge field judgments: Not evaluated")

mode = st.radio("Mode", ["View saved development run", "Generate new draft report"], horizontal=True)

if mode == "View saved development run":
    st.info("Saved development run—not a newly generated report.")
    try:
        saved = load_saved_development_run()
        if saved["run_config"]:
            config = saved["run_config"]
            st.write(f"Research question: {config.get('research_question', 'not recorded')}")
        else:
            st.warning("Original run configuration was not available from saved metadata.")

        provenance = saved["provenance"]
        validation = saved.get("validation")
        candidates = json.loads(saved["candidate_text"]) if saved.get("candidate_text") else None
        warning_summaries = readable_warning_summary(validation)
        if warning_summaries:
            st.warning(" ".join(warning_summaries))

        if candidates:
            render_overview(candidates, validation, coverage=normalized_coverage_from_provenance(provenance))
            render_finding_cards(candidates, validation)
        else:
            st.warning("Candidate JSON is unavailable; showing the saved Markdown report only.")

        st.download_button("Download saved Markdown report", saved["report_text"], file_name="saved_development_evidence_report.md")
        if saved.get("candidate_text"):
            st.download_button("Download saved candidate-record JSON", saved["candidate_text"], file_name="saved_candidate_records.json")
        with st.expander("Run details and diagnostics"):
            if saved["run_config"]:
                st.write("Saved run configuration")
                st.json(saved["run_config"])
            else:
                st.write("Saved run configuration: unavailable")
            st.write("Local artifact paths")
            st.write(f"- Saved run directory: `{saved['run_dir']}`")
            st.write(f"- Markdown report: `{saved['report_path']}`")
            st.write(f"- Provenance metadata: `{saved['provenance_path']}`")
            st.write("Provenance metadata")
            st.json(provenance)
            if validation:
                st.write("Validation counts")
                st.json(validation.get("counts", {}))
            else:
                st.write("Validation report: unavailable")
        with st.expander("Original Markdown report"):
            st.markdown(saved["report_text"])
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
        warning_summaries = readable_warning_summary(validation)
        if warning_summaries:
            st.warning(" ".join(warning_summaries))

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

        records_doc = json.loads(result["predictions"].read_text(encoding="utf-8"))
        judge_doc = json.loads(result["judge_report"].read_text(encoding="utf-8")) if result.get("judge_report") else None
        render_overview(records_doc, validation, judge_doc, coverage=coverage)
        render_finding_cards(records_doc, validation, judge_doc)

        report_text = result["markdown_report"].read_text(encoding="utf-8")
        records_text = result["predictions"].read_text(encoding="utf-8")
        st.download_button("Download Markdown report", report_text, file_name="draft_evidence_report.md")
        st.download_button("Download candidate-record JSON", records_text, file_name="candidate_records.json")

        with st.expander("Run details and diagnostics"):
            st.subheader("Selected passages")
            st.caption(
                "Lexical score and matched terms indicate nonzero query-term overlap only; they do not establish scientific relevance to the research question."
            )
            for passage in selected_passages.get("results", []):
                st.write(f"{passage['rank']}. PMID `{passage['pmid']}` / `{passage['passage_id']}` — score `{passage['score']:.3f}`")
                st.write(f"Section: `{passage.get('section')}` / {passage.get('section_title') or 'not reported'}")
                st.write("Matched terms: " + (", ".join(passage.get("matched_terms", [])) or "none"))
                st.code(passage.get("text", ""), language="text")
            st.subheader("Validation counts")
            st.json(validation.get("counts", {}))
            st.subheader("Extraction configuration")
            st.json(extraction_report.get("configuration", {}))
        with st.expander("Original Markdown report"):
            st.markdown(report_text)

        st.info(
            "Quote grounding and optional LLM review are not scientific approval. "
            "A scientist must review the evidence before any downstream use."
        )
