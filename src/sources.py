from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import requests

ARXIV_API = (
    "https://export.arxiv.org/api/query"
)


@dataclass
class PaperRecord:
    """
    Canonical representation of an academic paper.
    """

    paper_id: str
    title: str

    abstract: str | None = None
    year: int | None = None

    authors: list[str] | None = None

    url: str | None = None
    pdf_url: str | None = None

    doi: str | None = None
    source: str = "unknown"


class ArxivSource:
    """
    arXiv API adapter.

    Responsibilities:
    - pagination
    - retries
    - parsing
    - canonical IDs
    - metadata extraction

    It does NOT perform vector indexing.
    """

    def __init__(
        self,
        timeout: int = 20,
        max_retries: int = 3,
    ):

        self.timeout = timeout
        self.max_retries = max_retries

        # arXiv API terms: at most one request every 3 seconds.
        self.min_request_interval = 3.0
        self._last_request_at = 0.0

        self.session = requests.Session()

        self.session.headers.update(
            {
                "User-Agent": (
                    "AgenticResearchAssistant/1.0 "
                    "(research retrieval client)"
                )
            }
        )

    def search(
        self,
        query: str,
        limit: int = 10,
        page_size: int = 5,
    ) -> list[PaperRecord]:

        query = query.strip()

        if not query:
            return []

        limit = max(
            1,
            min(limit, 100),
        )

        page_size = max(
            1,
            min(page_size, 50),
        )

        records: list[PaperRecord] = []

        start = 0

        while len(records) < limit:

            batch_size = min(
                page_size,
                limit - len(records),
            )

            params = {
                "search_query": (
                    f"all:{query}"
                ),
                "start": start,
                "max_results": batch_size,
                "sortBy": "relevance",
                "sortOrder": "descending",
            }

            response = self._get(
                ARXIV_API,
                params=params,
            )

            if response is None:
                break

            try:
                root = ET.fromstring(
                    response.text
                )
            except ET.ParseError:
                break

            namespace = {
                "atom":
                "http://www.w3.org/2005/Atom"
            }

            entries = root.findall(
                "atom:entry",
                namespace,
            )

            if not entries:
                break

            for entry in entries:

                record = self._parse_entry(
                    entry,
                    namespace,
                )

                if record:
                    records.append(
                        record
                    )

                if len(records) >= limit:
                    break

            if len(entries) < batch_size:
                break

            start += batch_size

        return records

    def _get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
    ):

        for attempt in range(
            self.max_retries
        ):

            wait = (
                self._last_request_at
                + self.min_request_interval
                - time.monotonic()
            )

            if wait > 0:
                time.sleep(wait)

            self._last_request_at = time.monotonic()

            try:

                response = self.session.get(
                    url,
                    params=params,
                    timeout=self.timeout,
                )

                if response.status_code == 200:
                    return response

                if response.status_code in {
                    429,
                    500,
                    502,
                    503,
                    504,
                }:

                    time.sleep(
                        2 ** attempt
                    )

                    continue

                return None

            except requests.RequestException:

                if (
                    attempt
                    == self.max_retries - 1
                ):
                    return None

                time.sleep(
                    2 ** attempt
                )

        return None

    @staticmethod
    def _parse_entry(
        entry,
        namespace: dict,
    ) -> PaperRecord | None:

        id_element = entry.find(
            "atom:id",
            namespace,
        )

        title_element = entry.find(
            "atom:title",
            namespace,
        )

        if (
            id_element is None
            or title_element is None
        ):
            return None

        raw_id = (
            id_element.text or ""
        ).strip()

        arxiv_id = (
            raw_id.rstrip("/")
            .split("/")
            [-1]
        )

        title = " ".join(
            (title_element.text or "")
            .split()
        )

        summary_element = entry.find(
            "atom:summary",
            namespace,
        )

        abstract = None

        if summary_element is not None:
            abstract = " ".join(
                (summary_element.text or "")
                .split()
            )

        published_element = entry.find(
            "atom:published",
            namespace,
        )

        year = None

        if published_element is not None:
            try:
                year = datetime.fromisoformat(
                    (
                        published_element.text
                        or ""
                    ).replace(
                        "Z",
                        "+00:00",
                    )
                ).year
            except ValueError:
                pass

        authors = []

        for author in entry.findall(
            "atom:author",
            namespace,
        ):

            name = author.find(
                "atom:name",
                namespace,
            )

            if name is not None and name.text:
                authors.append(
                    name.text.strip()
                )

        pdf_url = None
        html_url = raw_id

        for link in entry.findall(
            "atom:link",
            namespace,
        ):

            href = link.attrib.get(
                "href"
            )

            link_type = link.attrib.get(
                "type"
            )

            if (
                link_type == "application/pdf"
                and href
            ):
                pdf_url = href

        if not pdf_url:
            pdf_url = (
                f"https://arxiv.org/pdf/"
                f"{arxiv_id}.pdf"
            )

        return PaperRecord(
            paper_id=f"arxiv:{arxiv_id}",
            title=title,
            abstract=abstract,
            year=year,
            authors=authors,
            url=html_url,
            pdf_url=pdf_url,
            source="arXiv",
        )

def normalize_title(
    title: str,
) -> str:

    return " ".join(
        title.lower()
        .strip()
        .split()
    )


def canonical_paper_key(
    paper: PaperRecord,
) -> str:

    if paper.doi:
        return (
            "doi:"
            + paper.doi.lower().strip()
        )

    if paper.paper_id:
        return paper.paper_id.lower()

    return (
        "title:"
        + normalize_title(
            paper.title
        )
    )


def deduplicate_papers(
    papers: list[PaperRecord],
) -> list[PaperRecord]:

    unique: dict[
        str,
        PaperRecord
    ] = {}

    for paper in papers:

        key = canonical_paper_key(
            paper
        )

        existing = unique.get(key)

        if existing is None:
            unique[key] = paper
            continue

        # Prefer records with more metadata.
        if (
            len(paper.authors or [])
            > len(existing.authors or [])
        ):
            existing.authors = (
                paper.authors
            )

        if (
            not existing.abstract
            and paper.abstract
        ):
            existing.abstract = (
                paper.abstract
            )

        if (
            not existing.pdf_url
            and paper.pdf_url
        ):
            existing.pdf_url = (
                paper.pdf_url
            )

        if (
            not existing.doi
            and paper.doi
        ):
            existing.doi = paper.doi

    return list(
        unique.values()
    )
