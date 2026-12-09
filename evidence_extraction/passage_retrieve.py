"""Rank passages from a local retrieved corpus with lexical matching.

This is passage retrieval over already saved `papers/PMID*.json` files. It is
not a PubMed search and does not imply that all relevant literature has been
retrieved. Scores are lexical relevance scores, not probabilities, scientific
confidence, or evidence strength.
"""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCORING_METHOD = "unique_non_stopword_query_term_coverage_v1"
NORMALIZATION_MODES = {"exact", "biomedical"}
BIOMEDICAL_TOKEN_VARIANTS = {
    # Conservative biomedical acronym plural normalization. This intentionally
    # does not strip trailing "s" generally, because that would alter many
    # biomedical terms incorrectly.
    "hemscs": "hemsc",
}
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "does",
    "for",
    "from",
    "how",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "with",
}


class PassageRetrievalError(Exception):
    pass


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as error:
        raise PassageRetrievalError(f"malformed paper JSON: {path}: {error}") from error
    except OSError as error:
        raise PassageRetrievalError(f"could not read paper JSON: {path}: {error}") from error


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
        file.write("\n")


def parse_filter(values):
    if not values:
        return None

    parsed = []
    for value in values:
        parsed.extend(item.strip() for item in value.split(",") if item.strip())

    return set(parsed) if parsed else None


def tokenize(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def normalize_token(token, normalization="exact"):
    if normalization == "exact":
        return token

    if normalization == "biomedical":
        return BIOMEDICAL_TOKEN_VARIANTS.get(token, token)

    raise PassageRetrievalError("normalization must be one of: " + ", ".join(sorted(NORMALIZATION_MODES)))


def content_terms(text, normalization="exact"):
    return {
        normalize_token(token, normalization)
        for token in tokenize(text)
        if token not in STOPWORDS
    }


def query_terms(query, normalization="exact"):
    terms = content_terms(query, normalization)

    if not terms:
        raise PassageRetrievalError("query must contain at least one non-stopword token")

    return terms


def load_passages(corpus_dir, pmid_filter=None, section_filter=None):
    papers_dir = Path(corpus_dir) / "papers"

    if not papers_dir.exists():
        raise PassageRetrievalError(f"corpus papers directory does not exist: {papers_dir}")

    paper_paths = sorted(papers_dir.glob("PMID*.json"))
    if not paper_paths:
        raise PassageRetrievalError(f"no paper JSON files found in: {papers_dir}")

    passages = []

    for paper_path in paper_paths:
        paper = load_json(paper_path)
        pmid = paper.get("pmid")

        if not isinstance(pmid, str) or not pmid.strip():
            raise PassageRetrievalError(f"paper JSON is missing string pmid: {paper_path}")

        if pmid_filter and pmid not in pmid_filter:
            continue

        for passage in paper.get("passages", []):
            if not isinstance(passage, dict):
                continue

            section = passage.get("section")
            if section_filter and section not in section_filter:
                continue

            passage_id = passage.get("passage_id")
            text = passage.get("text")
            if not isinstance(passage_id, str) or not passage_id.strip() or not isinstance(text, str) or not text.strip():
                continue

            passages.append({
                "pmid": pmid,
                "pmcid": paper.get("pmcid"),
                "title": paper.get("title"),
                "publication_date": paper.get("publication_date"),
                "passage_id": passage_id,
                "section": section,
                "section_title": passage.get("section_title"),
                "kind": passage.get("kind"),
                "text": text,
            })

    return passages


def score_passage(terms, passage, normalization="exact"):
    passage_terms = content_terms(passage["text"], normalization)
    matched = sorted(terms.intersection(passage_terms))
    return len(matched) / len(terms), matched


def retrieve_passages(corpus_dir, query, top_k=10, pmid_filter=None, section_filter=None, normalization="exact",
                      generated_at=None):
    if top_k < 1:
        raise PassageRetrievalError("top-k must be a positive integer")

    if normalization not in NORMALIZATION_MODES:
        raise PassageRetrievalError("normalization must be one of: " + ", ".join(sorted(NORMALIZATION_MODES)))

    terms = query_terms(query, normalization)
    passages = load_passages(corpus_dir, pmid_filter=pmid_filter, section_filter=section_filter)
    scored = []

    for passage in passages:
        score, matched_terms = score_passage(terms, passage, normalization)
        if score == 0:
            continue

        scored.append({
            **passage,
            "score": score,
            "matched_terms": matched_terms,
        })

    scored.sort(key=lambda result: (-result["score"], result["pmid"], result["passage_id"]))
    results = []

    for rank, result in enumerate(scored[:top_k], start=1):
        results.append({"rank": rank, **result})

    return {
        "generated_at": generated_at,
        "query": query,
        "scoring_method": SCORING_METHOD,
        "ranking_mode": "lexical",
        "normalization": normalization,
        "tokenization_note": (
            "Lowercase alphanumeric tokenization with a small built-in English stopword list. "
            "No stemming, phrase matching, synonym expansion, embeddings, or semantic matching are used. "
            "With normalization='biomedical', only explicitly configured biomedical token variants are normalized."
        ),
        "normalization_note": (
            "exact mode compares lowercase tokens exactly. biomedical mode currently normalizes only "
            "documented variants such as HemSCs/hemsc via a small explicit map; it does not generally "
            "strip trailing 's' from biomedical terms."
        ),
        "score_note": (
            "Scores are lexical relevance scores: unique matched non-stopword query terms divided by unique "
            "non-stopword query terms. They are not probabilities, scientific confidence, or evidence strength."
        ),
        "corpus_note": "Retrieval covers only the saved local corpus, not all relevant literature.",
        "filters": {
            "pmid": sorted(pmid_filter) if pmid_filter else None,
            "section": sorted(section_filter) if section_filter else None,
        },
        "top_k": top_k,
        "query_terms": sorted(terms),
        "passages_searched": len(passages),
        "result_count": len(results),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Rank passages from a local retrieved corpus with lexical matching.")
    parser.add_argument("--corpus", required=True, help="Retrieved corpus directory containing papers/PMID*.json.")
    parser.add_argument("--query", required=True, help="Research query used for local passage ranking.")
    parser.add_argument("--top-k", type=int, default=10, help="Maximum number of nonzero-score passages to return.")
    parser.add_argument("--out", required=True, help="Where to write selected_passages.json.")
    parser.add_argument("--pmid", action="append", help="Optional PMID filter. May be repeated or comma-separated.")
    parser.add_argument("--section", action="append", help="Optional section filter matching saved passage section values exactly.")
    parser.add_argument("--normalization", choices=sorted(NORMALIZATION_MODES), default="exact",
                        help="Token normalization mode. Default exact preserves the baseline ranking.")
    args = parser.parse_args()

    try:
        result = retrieve_passages(
            resolve_path(args.corpus),
            args.query,
            top_k=args.top_k,
            pmid_filter=parse_filter(args.pmid),
            section_filter=parse_filter(args.section),
            normalization=args.normalization,
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
    except PassageRetrievalError as error:
        raise SystemExit(str(error)) from error

    out_path = resolve_path(args.out)
    write_json(out_path, result)
    print(
        f"searched {result['passages_searched']} passages, returned {result['result_count']} "
        f"nonzero lexical match(es)"
    )
    print("wrote", out_path)


if __name__ == "__main__":
    main()
