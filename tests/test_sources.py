import xml.etree.ElementTree as ET

from src.citations import build_citation
from src.sources import ArxivSource, PaperRecord, deduplicate_papers

ENTRY = """
<entry xmlns="http://www.w3.org/2005/Atom">
  <id>http://arxiv.org/abs/2305.18290v3</id>
  <published>2023-05-29T17:57:46Z</published>
  <title>Direct Preference Optimization:
    Your Language Model is Secretly a Reward Model</title>
  <summary>DPO optimizes the policy directly on preferences.</summary>
  <author><name>Rafael Rafailov</name></author>
  <author><name>Archit Sharma</name></author>
  <link href="http://arxiv.org/pdf/2305.18290v3" type="application/pdf"/>
</entry>
"""

NAMESPACE = {"atom": "http://www.w3.org/2005/Atom"}


def test_arxiv_entry_is_parsed():

    paper = ArxivSource._parse_entry(ET.fromstring(ENTRY), NAMESPACE)

    assert paper.paper_id == "arxiv:2305.18290v3"
    assert paper.title.startswith("Direct Preference Optimization: Your")
    assert paper.year == 2023
    assert paper.authors == ["Rafael Rafailov", "Archit Sharma"]
    assert paper.pdf_url == "http://arxiv.org/pdf/2305.18290v3"
    assert paper.source == "arXiv"


def test_duplicate_papers_are_merged():

    first = PaperRecord(paper_id="arxiv:1", title="A", authors=["x"])
    second = PaperRecord(paper_id="arxiv:1", title="A", abstract="text")

    merged = deduplicate_papers([first, second])

    assert len(merged) == 1
    assert merged[0].abstract == "text"


def test_arxiv_citation_includes_year_and_link():

    citation = build_citation(
        {
            "metadata": {
                "title": "DPO",
                "source": "arXiv",
                "year": 2023,
                "page": -1,
                "url": "http://arxiv.org/abs/2305.18290v3",
            }
        }
    )

    assert citation == "DPO (arXiv, 2023) — http://arxiv.org/abs/2305.18290v3"


def test_local_citation_has_no_placeholder_fields():

    citation = build_citation(
        {
            "metadata": {
                "title": "notes.txt",
                "source": "local text",
                "year": -1,
                "page": -1,
                "url": "",
            }
        }
    )

    assert citation == "notes.txt (local text)"
