"""Retrieve PubMed records and PubMed Central full text for extraction.

Uses NCBI E-utilities (ESearch, EFetch). It does not scrape the PubMed website.
For each paper it keeps metadata, the abstract, and, when PMC returns an
article body, section-labeled passages with stable IDs that extraction can
quote and validation can check. Every inclusion and exclusion is logged.
"""

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "evidence_extraction" / ".ncbi_cache"
TOOL_NAME = "labyrinth-evidence-extraction"

SECTION_KEYWORDS = [
    ("methods", ["method", "materials", "experimental procedure", "study design", "patients and"]),
    ("results", ["result", "finding"]),
    ("discussion", ["discussion", "conclusion", "limitation"]),
    ("introduction", ["introduction", "background"]),
]

EXCLUDED_PUBLICATION_TYPES = {"Review", "Systematic Review", "Meta-Analysis", "Editorial", "Comment", "Letter"}


class NcbiClient:
    """Rate-limited, cached, retrying access to E-utilities."""

    def __init__(self, api_key=None, email=None, cache_dir=DEFAULT_CACHE_DIR, fetch_fn=None, sleep_fn=time.sleep,
                 max_retries=3, timeout=30):
        self.api_key = api_key
        self.email = email
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.fetch_fn = fetch_fn or self._http_get
        self.sleep_fn = sleep_fn
        self.max_retries = max_retries
        self.timeout = timeout
        # NCBI allows 3 requests/second without an API key and 10 with one.
        self.min_interval = 0.11 if api_key else 0.34
        self.last_request_time = 0.0
        self.request_count = 0

    def build_params(self, params):
        full_params = dict(params)
        full_params["tool"] = TOOL_NAME

        if self.email:
            full_params["email"] = self.email

        if self.api_key:
            full_params["api_key"] = self.api_key

        return full_params

    def cache_path(self, endpoint, params):
        # The API key and email never affect the response, so they stay out of the cache key.
        key_material = endpoint + "?" + urllib.parse.urlencode(sorted(params.items()))
        digest = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{endpoint.replace('.fcgi', '')}_{digest}.txt"

    def _http_get(self, url, timeout):
        request = urllib.request.Request(url, headers={"User-Agent": TOOL_NAME})

        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8")

    def wait_for_rate_limit(self):
        elapsed = time.monotonic() - self.last_request_time

        if elapsed < self.min_interval:
            self.sleep_fn(self.min_interval - elapsed)

        self.last_request_time = time.monotonic()

    def get(self, endpoint, params):
        cache_file = self.cache_path(endpoint, params) if self.cache_dir else None

        if cache_file and cache_file.exists():
            return cache_file.read_text(encoding="utf-8")

        url = EUTILS_BASE + endpoint + "?" + urllib.parse.urlencode(self.build_params(params))
        last_error = None

        for attempt in range(self.max_retries + 1):
            self.wait_for_rate_limit()
            self.request_count += 1

            try:
                text = self.fetch_fn(url, self.timeout)
            except urllib.error.HTTPError as error:
                last_error = error

                if error.code not in (429, 500, 502, 503, 504):
                    raise
            except (urllib.error.URLError, TimeoutError) as error:
                last_error = error
            else:
                if cache_file:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    cache_file.write_text(text, encoding="utf-8")

                return text

            if attempt < self.max_retries:
                self.sleep_fn(2 ** attempt)

        raise RuntimeError(f"NCBI request failed after {self.max_retries + 1} attempts: {last_error}")

    def search_pubmed(self, query, max_results):
        text = self.get("esearch.fcgi", {
            "db": "pubmed",
            "term": query,
            "retmax": str(max_results),
            "retmode": "json",
            "sort": "relevance",
        })
        result = json.loads(text).get("esearchresult", {})

        if "ERROR" in result:
            raise RuntimeError("ESearch error: " + str(result["ERROR"]))

        return {"count": int(result.get("count", 0)), "pmids": result.get("idlist", [])}

    def fetch_pubmed_xml(self, pmids):
        return self.get("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"})

    def fetch_pmc_xml(self, pmcid):
        return self.get("efetch.fcgi", {"db": "pmc", "id": pmcid.replace("PMC", ""), "retmode": "xml"})


def element_text(element):
    if element is None:
        return ""

    return re.sub(r"\s+", " ", "".join(element.itertext())).strip()


def parse_publication_date(article):
    pub_date = article.find(".//Journal/JournalIssue/PubDate")

    if pub_date is None:
        return ""

    year = element_text(pub_date.find("Year"))

    if year:
        month = element_text(pub_date.find("Month"))
        return f"{year}-{month}" if month else year

    match = re.search(r"\d{4}", element_text(pub_date.find("MedlineDate")))
    return match.group(0) if match else ""


def parse_pubmed_articles(xml_text):
    root = ET.fromstring(xml_text)
    articles = []

    for pubmed_article in root.findall("PubmedArticle"):
        citation = pubmed_article.find("MedlineCitation")
        article = citation.find("Article")
        article_ids = {
            article_id.get("IdType"): element_text(article_id)
            for article_id in pubmed_article.findall("PubmedData/ArticleIdList/ArticleId")
        }
        abstract_sections = []

        for index, abstract_text in enumerate(article.findall("Abstract/AbstractText")):
            abstract_sections.append({
                "label": abstract_text.get("Label") or "",
                "text": element_text(abstract_text),
                "index": index,
            })

        articles.append({
            "pmid": element_text(citation.find("PMID")),
            "pmcid": article_ids.get("pmc") or None,
            "doi": article_ids.get("doi") or None,
            "title": element_text(article.find("ArticleTitle")),
            "journal": element_text(article.find("Journal/Title")),
            "publication_date": parse_publication_date(article),
            "publication_types": [element_text(item) for item in article.findall("PublicationTypeList/PublicationType")],
            "abstract_sections": abstract_sections,
        })

    return articles


def normalize_section(title):
    lowered = title.lower()

    for section, keywords in SECTION_KEYWORDS:
        if any(keyword in lowered for keyword in keywords):
            return section

    return "other"


def collect_section_passages(section_element, pmcid, top_section, title_path, counter, passages):
    title = element_text(section_element.find("title"))
    path = title_path + [title] if title else title_path
    section = top_section or normalize_section(title)

    for child in section_element:
        if child.tag == "p":
            text = element_text(child)

            if text:
                counter[0] += 1
                passages.append({
                    "passage_id": f"{pmcid}:p{counter[0]}",
                    "section": section,
                    "section_title": " > ".join(path),
                    "kind": "paragraph",
                    "text": text,
                })
        elif child.tag == "sec":
            collect_section_passages(child, pmcid, section, path, counter, passages)
        elif child.tag == "fig":
            caption = element_text(child.find("caption"))

            if caption:
                counter[0] += 1
                passages.append({
                    "passage_id": f"{pmcid}:p{counter[0]}",
                    "section": section,
                    "section_title": " > ".join(path),
                    "kind": "figure_caption",
                    "text": caption,
                })


def parse_pmc_article(xml_text, pmcid):
    root = ET.fromstring(xml_text)
    article = root.find(".//article")

    if article is None:
        return {"full_text_available": False, "reason": "PMC returned no article", "passages": [], "license": None}

    license_element = article.find(".//permissions/license")
    license_info = None

    if license_element is not None:
        license_info = {
            "type": license_element.get("license-type") or "",
            "url": license_element.get("{http://www.w3.org/1999/xlink}href") or "",
            "text": element_text(license_element)[:300],
        }

    body = article.find("body")

    if body is None:
        return {
            "full_text_available": False,
            "reason": "PMC record has no article body (likely not in the open-access subset)",
            "passages": [],
            "license": license_info,
        }

    passages = []
    counter = [0]

    for child in body:
        if child.tag == "sec":
            collect_section_passages(child, pmcid, None, [], counter, passages)
        elif child.tag == "p":
            text = element_text(child)

            if text:
                counter[0] += 1
                passages.append({
                    "passage_id": f"{pmcid}:p{counter[0]}",
                    "section": "other",
                    "section_title": "",
                    "kind": "paragraph",
                    "text": text,
                })

    return {
        "full_text_available": bool(passages),
        "reason": "" if passages else "article body had no paragraphs",
        "passages": passages,
        "license": license_info,
    }


def abstract_passages(article):
    return [
        {
            "passage_id": f"PMID{article['pmid']}:abstract{section['index'] + 1}",
            "section": "abstract",
            "section_title": section["label"],
            "kind": "abstract",
            "text": section["text"],
        }
        for section in article["abstract_sections"]
        if section["text"]
    ]


def screen_article(article, require_full_text, exclude_reviews):
    reasons = []

    if not article["abstract_sections"]:
        reasons.append("no abstract")

    if exclude_reviews:
        excluded_types = EXCLUDED_PUBLICATION_TYPES.intersection(article["publication_types"])

        if excluded_types:
            reasons.append("publication type: " + ", ".join(sorted(excluded_types)))

    if require_full_text and not article["pmcid"]:
        reasons.append("no PMC full text")

    return reasons


def retrieve_corpus(client, query=None, pmids=None, max_results=20, require_full_text=False, exclude_reviews=True):
    search = None

    if pmids is None:
        search = client.search_pubmed(query, max_results)
        pmids = search["pmids"]

    articles_by_pmid = {}

    for start in range(0, len(pmids), 100):
        for article in parse_pubmed_articles(client.fetch_pubmed_xml(pmids[start:start + 100])):
            articles_by_pmid[article["pmid"]] = article

    papers = []
    decisions = []

    for pmid in dict.fromkeys(pmids):
        article = articles_by_pmid.get(pmid)

        if article is None:
            decisions.append({"pmid": pmid, "included": False, "reasons": ["PubMed returned no record"]})
            continue

        reasons = screen_article(article, require_full_text, exclude_reviews)
        full_text = {"full_text_available": False, "reason": "no PMCID", "passages": [], "license": None}

        if not reasons and article["pmcid"]:
            try:
                full_text = parse_pmc_article(client.fetch_pmc_xml(article["pmcid"]), article["pmcid"])
            except (RuntimeError, ET.ParseError) as error:
                full_text = {"full_text_available": False, "reason": f"PMC fetch failed: {error}", "passages": [],
                             "license": None}

            if require_full_text and not full_text["full_text_available"]:
                reasons.append(full_text["reason"])

        decision = {
            "pmid": pmid,
            "pmcid": article["pmcid"],
            "title": article["title"],
            "included": not reasons,
            "reasons": reasons,
            "full_text_available": full_text["full_text_available"],
            "full_text_note": full_text["reason"],
        }
        decisions.append(decision)

        if reasons:
            continue

        papers.append({
            "pmid": article["pmid"],
            "pmcid": article["pmcid"],
            "doi": article["doi"],
            "title": article["title"],
            "journal": article["journal"],
            "publication_date": article["publication_date"],
            "publication_types": article["publication_types"],
            "license": full_text["license"],
            "full_text_available": full_text["full_text_available"],
            "passages": abstract_passages(article) + full_text["passages"],
        })

    return {
        "search": search,
        "papers": papers,
        "decisions": decisions,
        "request_count": client.request_count,
    }


def write_corpus(result, out_dir, query, pmids_arg, filters):
    out_dir = Path(out_dir)
    papers_dir = out_dir / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)

    for paper in result["papers"]:
        with open(papers_dir / f"PMID{paper['pmid']}.json", "w", encoding="utf-8") as file:
            json.dump(paper, file, indent=2, ensure_ascii=False)
            file.write("\n")

    manifest = {
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "NCBI E-utilities (PubMed, PMC)",
        "query": query,
        "requested_pmids": pmids_arg,
        "filters": filters,
        "search_result_count": result["search"]["count"] if result["search"] else None,
        "included": [decision["pmid"] for decision in result["decisions"] if decision["included"]],
        "decisions": result["decisions"],
        "network_requests": result["request_count"],
    }

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
        file.write("\n")

    return manifest


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main():
    parser = argparse.ArgumentParser(description="Retrieve PubMed/PMC papers for evidence extraction.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--query", help="PubMed query, e.g. 'propranolol AND infantile hemangioma'.")
    source.add_argument("--pmids", help="Comma-separated PMIDs for a hand-picked corpus.")
    parser.add_argument("--max", type=int, default=20, help="Maximum search results (with --query).")
    parser.add_argument("--require-full-text", action="store_true", help="Exclude papers without a PMC article body.")
    parser.add_argument("--include-reviews", action="store_true", help="Keep reviews, editorials, and letters.")
    parser.add_argument("--out", required=True, help="Output folder for manifest.json and papers/.")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    client = NcbiClient(
        api_key=os.environ.get("NCBI_API_KEY"),
        email=os.environ.get("NCBI_EMAIL"),
        cache_dir=None if args.no_cache else DEFAULT_CACHE_DIR,
    )
    pmids = [pmid.strip() for pmid in args.pmids.split(",") if pmid.strip()] if args.pmids else None
    filters = {"require_full_text": args.require_full_text, "exclude_reviews": not args.include_reviews,
               "max_results": args.max}
    result = retrieve_corpus(
        client,
        query=args.query,
        pmids=pmids,
        max_results=args.max,
        require_full_text=args.require_full_text,
        exclude_reviews=not args.include_reviews,
    )
    manifest = write_corpus(result, resolve_path(args.out), args.query, pmids, filters)

    print(f"{len(manifest['decisions'])} papers screened, {len(manifest['included'])} included "
          f"({manifest['network_requests']} network requests)")

    for decision in manifest["decisions"]:
        status = "included" if decision["included"] else "excluded"
        detail = "; ".join(decision["reasons"]) if decision["reasons"] else (
            "full text" if decision.get("full_text_available") else "abstract only: " + decision.get("full_text_note", "")
        )
        print(f"  {status} PMID {decision['pmid']}: {detail}")

    print("wrote", resolve_path(args.out))


if __name__ == "__main__":
    main()
