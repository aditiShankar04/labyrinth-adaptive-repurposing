import json
import tempfile
import unittest
import urllib.error
from pathlib import Path

from evidence_extraction.retrieve import (
    NcbiClient,
    normalize_section,
    parse_pmc_article,
    parse_pubmed_articles,
    retrieve_corpus,
    write_corpus,
)

# Synthetic XML in the shape E-utilities returns. Not real articles.
PUBMED_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>111</PMID>
      <Article>
        <Journal><JournalIssue><PubDate><Year>2016</Year><Month>Jan</Month></PubDate></JournalIssue><Title>Test Journal</Title></Journal>
        <ArticleTitle>Propranolol and <i>cAMP</i> signaling</ArticleTitle>
        <Abstract>
          <AbstractText Label="BACKGROUND">Background sentence.</AbstractText>
          <AbstractText Label="RESULTS">Propranolol reduced cAMP.</AbstractText>
        </Abstract>
        <PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList>
      </Article>
    </MedlineCitation>
    <PubmedData><ArticleIdList>
      <ArticleId IdType="pubmed">111</ArticleId>
      <ArticleId IdType="pmc">PMC900</ArticleId>
      <ArticleId IdType="doi">10.0000/test.111</ArticleId>
    </ArticleIdList></PubmedData>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>222</PMID>
      <Article>
        <Journal><JournalIssue><PubDate><MedlineDate>2019 Mar-Apr</MedlineDate></PubDate></JournalIssue><Title>Test Journal</Title></Journal>
        <ArticleTitle>A review of beta blockers</ArticleTitle>
        <Abstract><AbstractText>Review text.</AbstractText></Abstract>
        <PublicationTypeList><PublicationType>Review</PublicationType></PublicationTypeList>
      </Article>
    </MedlineCitation>
    <PubmedData><ArticleIdList><ArticleId IdType="pubmed">222</ArticleId></ArticleIdList></PubmedData>
  </PubmedArticle>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>333</PMID>
      <Article>
        <Journal><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue><Title>Test Journal</Title></Journal>
        <ArticleTitle>No abstract here</ArticleTitle>
        <PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList>
      </Article>
    </MedlineCitation>
    <PubmedData><ArticleIdList><ArticleId IdType="pubmed">333</ArticleId></ArticleIdList></PubmedData>
  </PubmedArticle>
</PubmedArticleSet>"""

PMC_XML = """<?xml version="1.0"?>
<pmc-articleset><article xmlns:xlink="http://www.w3.org/1999/xlink">
  <front><article-meta><permissions>
    <license license-type="open-access" xlink:href="https://creativecommons.org/licenses/by/4.0/"><p>CC BY</p></license>
  </permissions></article-meta></front>
  <body>
    <sec><title>Introduction</title><p>Intro paragraph.</p></sec>
    <sec><title>Materials and Methods</title>
      <sec><title>Cell culture</title><p>HemSCs were cultured.</p></sec>
    </sec>
    <sec><title>Results</title>
      <p>Propranolol reduced cAMP in HemSCs.</p>
      <fig><caption><p>Figure 1. cAMP levels.</p></caption></fig>
    </sec>
  </body>
</article></pmc-articleset>"""

PMC_NO_BODY_XML = """<?xml version="1.0"?>
<pmc-articleset><article><front><article-meta/></front></article></pmc-articleset>"""

ESEARCH_JSON = json.dumps({"esearchresult": {"count": "3", "idlist": ["111", "222", "333"]}})


def make_fake_fetch(responses):
    calls = []

    def fake_fetch(url, timeout):
        calls.append(url)

        for marker, response in responses.items():
            if marker in url:
                if isinstance(response, Exception):
                    raise response

                return response

        raise AssertionError("unexpected URL " + url)

    return fake_fetch, calls


def make_client(responses, **kwargs):
    fake_fetch, calls = make_fake_fetch(responses)
    client = NcbiClient(cache_dir=None, fetch_fn=fake_fetch, sleep_fn=lambda seconds: None, **kwargs)
    return client, calls


class ParsingTests(unittest.TestCase):
    def test_pubmed_metadata_and_abstract(self):
        articles = parse_pubmed_articles(PUBMED_XML)
        first = articles[0]

        self.assertEqual(first["pmid"], "111")
        self.assertEqual(first["pmcid"], "PMC900")
        self.assertEqual(first["doi"], "10.0000/test.111")
        self.assertEqual(first["title"], "Propranolol and cAMP signaling")
        self.assertEqual(first["publication_date"], "2016-Jan")
        self.assertEqual([section["label"] for section in first["abstract_sections"]], ["BACKGROUND", "RESULTS"])
        self.assertEqual(articles[1]["publication_date"], "2019")
        self.assertIsNone(articles[1]["pmcid"])

    def test_pmc_sections_passages_and_license(self):
        parsed = parse_pmc_article(PMC_XML, "PMC900")
        passages = parsed["passages"]

        self.assertTrue(parsed["full_text_available"])
        self.assertEqual(parsed["license"]["type"], "open-access")
        self.assertEqual([passage["section"] for passage in passages], ["introduction", "methods", "results", "results"])
        self.assertEqual(passages[1]["section_title"], "Materials and Methods > Cell culture")
        self.assertEqual(passages[3]["kind"], "figure_caption")
        self.assertEqual([passage["passage_id"] for passage in passages],
                         ["PMC900:p1", "PMC900:p2", "PMC900:p3", "PMC900:p4"])

    def test_pmc_without_body_is_reported_not_faked(self):
        parsed = parse_pmc_article(PMC_NO_BODY_XML, "PMC901")

        self.assertFalse(parsed["full_text_available"])
        self.assertIn("no article body", parsed["reason"])
        self.assertEqual(parsed["passages"], [])

    def test_section_normalization(self):
        self.assertEqual(normalize_section("Patients and Methods"), "methods")
        self.assertEqual(normalize_section("Results and Discussion"), "results")
        self.assertEqual(normalize_section("Acknowledgements"), "other")


class RetrievalTests(unittest.TestCase):
    def test_query_screens_and_logs_every_paper(self):
        client, _ = make_client({"esearch": ESEARCH_JSON, "db=pubmed": PUBMED_XML, "db=pmc": PMC_XML})
        result = retrieve_corpus(client, query="propranolol AND hemangioma", max_results=3)
        decisions = {decision["pmid"]: decision for decision in result["decisions"]}

        self.assertTrue(decisions["111"]["included"])
        self.assertEqual(decisions["222"]["reasons"], ["publication type: Review"])
        self.assertEqual(decisions["333"]["reasons"], ["no abstract"])

        paper = result["papers"][0]
        self.assertTrue(paper["full_text_available"])
        self.assertEqual(paper["passages"][0]["passage_id"], "PMID111:abstract1")
        self.assertEqual(paper["passages"][-1]["passage_id"], "PMC900:p4")

    def test_require_full_text_excludes_abstract_only_papers(self):
        client, _ = make_client({"db=pubmed": PUBMED_XML, "db=pmc": PMC_NO_BODY_XML})
        result = retrieve_corpus(client, pmids=["111"], require_full_text=True)

        self.assertEqual(result["papers"], [])
        self.assertIn("no article body", result["decisions"][0]["reasons"][0])

    def test_missing_pubmed_record_is_logged(self):
        client, _ = make_client({"db=pubmed": PUBMED_XML, "db=pmc": PMC_XML})
        result = retrieve_corpus(client, pmids=["111", "999"])

        self.assertEqual(result["decisions"][1], {"pmid": "999", "included": False, "reasons": ["PubMed returned no record"]})

    def test_retries_transient_errors_then_succeeds(self):
        attempts = []

        def flaky_fetch(url, timeout):
            attempts.append(url)

            if len(attempts) < 3:
                raise urllib.error.HTTPError(url, 429, "Too Many Requests", None, None)

            return ESEARCH_JSON

        client = NcbiClient(cache_dir=None, fetch_fn=flaky_fetch, sleep_fn=lambda seconds: None)

        self.assertEqual(client.search_pubmed("x", 3)["pmids"], ["111", "222", "333"])
        self.assertEqual(len(attempts), 3)

    def test_gives_up_after_max_retries(self):
        client, _ = make_client({"esearch": urllib.error.URLError("offline")}, max_retries=2)

        with self.assertRaises(RuntimeError):
            client.search_pubmed("x", 3)

    def test_client_errors_are_not_retried(self):
        client, calls = make_client({"esearch": urllib.error.HTTPError("u", 400, "Bad Request", None, None)})

        with self.assertRaises(urllib.error.HTTPError):
            client.search_pubmed("x", 3)

        self.assertEqual(len(calls), 1)

    def test_cache_avoids_repeat_requests_and_excludes_credentials(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            fake_fetch, calls = make_fake_fetch({"esearch": ESEARCH_JSON})
            client = NcbiClient(api_key="secret-key", cache_dir=cache_dir, fetch_fn=fake_fetch,
                                sleep_fn=lambda seconds: None)

            client.search_pubmed("propranolol", 3)
            client.search_pubmed("propranolol", 3)

            self.assertEqual(len(calls), 1)
            self.assertIn("api_key=secret-key", calls[0])
            for cached in Path(cache_dir).iterdir():
                self.assertNotIn("secret-key", cached.name)
                self.assertNotIn("secret-key", cached.read_text())

    def test_rate_limit_waits_between_requests(self):
        waits = []
        fake_fetch, _ = make_fake_fetch({"esearch": ESEARCH_JSON})
        client = NcbiClient(cache_dir=None, fetch_fn=fake_fetch, sleep_fn=waits.append)

        client.search_pubmed("a", 3)
        client.search_pubmed("b", 3)

        self.assertEqual(len(waits), 1)
        self.assertLessEqual(waits[0], 0.34)

    def test_write_corpus_outputs_manifest_and_papers(self):
        client, _ = make_client({"esearch": ESEARCH_JSON, "db=pubmed": PUBMED_XML, "db=pmc": PMC_XML})
        result = retrieve_corpus(client, query="q", max_results=3)

        with tempfile.TemporaryDirectory() as out_dir:
            manifest = write_corpus(result, out_dir, "q", None, {"require_full_text": False})

            self.assertEqual(manifest["included"], ["111"])
            self.assertEqual(len(manifest["decisions"]), 3)
            self.assertTrue((Path(out_dir) / "papers" / "PMID111.json").exists())


if __name__ == "__main__":
    unittest.main()
