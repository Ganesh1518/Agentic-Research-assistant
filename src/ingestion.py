from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any

import pymupdf


class DocumentIngestionError(Exception):
    """Raised when document ingestion fails."""


def sha256_bytes(data: bytes) -> str:
    """Return a stable content hash."""

    return hashlib.sha256(data).hexdigest()


def clean_pdf_text(text: str) -> str:
    """
    Clean common PDF extraction artifacts without destroying
    paragraph boundaries.

    Important:
    We intentionally preserve double newlines because they
    represent useful document structure.
    """

    if not text:
        return ""

    # Remove control characters while preserving \n and \t.
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]",
        "",
        text,
    )

    # Join words split by hyphenation:
    # "neu-\nral" -> "neural"
    text = re.sub(
        r"(?<=\w)-\n(?=\w)",
        "",
        text,
    )

    # Normalize Windows line endings.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Normalize horizontal whitespace.
    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    # Remove spaces before newlines.
    text = re.sub(
        r" +\n",
        "\n",
        text,
    )

    # Collapse 3+ blank lines to one paragraph break.
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    return text.strip()


def remove_repeated_page_artifacts(
    pages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Remove repeated headers/footers that appear on many pages.

    We only remove lines repeated across >= 60% of pages.
    This is intentionally conservative.
    """

    if len(pages) < 3:
        return pages

    line_counts: dict[str, int] = {}

    for page in pages:
        lines = {
            line.strip()
            for line in page["text"].splitlines()
            if line.strip()
        }

        for line in lines:
            line_counts[line] = (
                line_counts.get(line, 0) + 1
            )

    threshold = max(
        3,
        int(len(pages) * 0.6),
    )

    repeated = {
        line
        for line, count in line_counts.items()
        if count >= threshold
    }

    if not repeated:
        return pages

    cleaned = []

    for page in pages:

        lines = page["text"].splitlines()

        filtered = [
            line
            for line in lines
            if line.strip() not in repeated
        ]

        cleaned.append(
            {
                **page,
                "text": "\n".join(filtered).strip(),
            }
        )

    return cleaned


def extract_pdf_pages(
    pdf_bytes: bytes,
    max_pages: int = 500,
) -> list[dict[str, Any]]:
    """
    Extract PDF text while preserving page numbers.
    """

    if not pdf_bytes:
        raise DocumentIngestionError(
            "PDF is empty."
        )

    try:
        document = pymupdf.open(
            stream=io.BytesIO(pdf_bytes),
            filetype="pdf",
        )
    except Exception as exc:
        raise DocumentIngestionError(
            f"Invalid PDF: {exc}"
        ) from exc

    pages: list[dict[str, Any]] = []

    try:

        if document.page_count > max_pages:
            raise DocumentIngestionError(
                f"PDF contains {document.page_count} pages; "
                f"maximum allowed is {max_pages}."
            )

        for page_number in range(
            document.page_count
        ):

            page = document.load_page(
                page_number
            )

            raw_text = page.get_text(
                "text",
                sort=True,
            )

            cleaned = clean_pdf_text(
                raw_text
            )

            if cleaned:
                pages.append(
                    {
                        "page": page_number + 1,
                        "text": cleaned,
                    }
                )

    finally:
        document.close()

    return remove_repeated_page_artifacts(
        pages
    )


def extract_text_file(
    path: str | Path,
) -> list[dict[str, Any]]:

    path = Path(path)

    text = path.read_text(
        encoding="utf-8"
    )

    text = clean_pdf_text(text)

    if not text:
        return []

    return [
        {
            "page": None,
            "text": text,
        }
    ]


def split_into_paragraphs(
    text: str,
) -> list[str]:
    """
    Preserve paragraph boundaries instead of simply
    splitting the entire document into words.
    """

    paragraphs = re.split(
        r"\n\s*\n",
        text,
    )

    return [
        paragraph.strip()
        for paragraph in paragraphs
        if paragraph.strip()
    ]


def chunk_page(
    text: str,
    page_number: int | None,
    chunk_size: int = 220,
    overlap: int = 50,
) -> list[dict[str, Any]]:
    """
    Paragraph-aware sliding window chunker.

    The chunker tries to preserve paragraphs but falls back
    to word windows when a paragraph is very large.
    """

    if chunk_size <= overlap:
        raise ValueError(
            "chunk_size must be greater than overlap."
        )

    paragraphs = split_into_paragraphs(
        text
    )

    chunks: list[dict[str, Any]] = []

    current_words: list[str] = []

    for paragraph in paragraphs:

        paragraph_words = paragraph.split()

        # Normal paragraph.
        if (
            len(current_words)
            + len(paragraph_words)
            <= chunk_size
        ):
            current_words.extend(
                paragraph_words
            )
            continue

        if current_words:
            chunks.append(
                {
                    "text": " ".join(
                        current_words
                    ),
                    "page": page_number,
                }
            )

        # Very large paragraph.
        if len(paragraph_words) > chunk_size:

            start = 0

            while start < len(
                paragraph_words
            ):

                end = min(
                    start + chunk_size,
                    len(paragraph_words),
                )

                chunks.append(
                    {
                        "text": " ".join(
                            paragraph_words[
                                start:end
                            ]
                        ),
                        "page": page_number,
                    }
                )

                if end >= len(
                    paragraph_words
                ):
                    break

                start = end - overlap

            current_words = []

        else:
            # Preserve overlap from previous chunk.
            current_words = current_words[
                max(
                    0,
                    len(current_words)
                    - overlap,
                ):
            ]

            current_words.extend(
                paragraph_words
            )

    if current_words:
        chunks.append(
            {
                "text": " ".join(
                    current_words
                ),
                "page": page_number,
            }
        )

    return chunks


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 220,
    overlap: int = 50,
) -> list[dict[str, Any]]:

    all_chunks: list[dict[str, Any]] = []

    for page in pages:

        page_chunks = chunk_page(
            page["text"],
            page.get("page"),
            chunk_size=chunk_size,
            overlap=overlap,
        )

        all_chunks.extend(
            page_chunks
        )

    return all_chunks
