import pytest

from src.ingestion import (
    chunk_page,
    clean_pdf_text,
)


def test_pdf_hyphenation_cleanup():

    text = (
        "This is neu-\n"
        "ral network research."
    )

    cleaned = clean_pdf_text(
        text
    )

    assert (
        "neural network"
        in cleaned
    )


def test_paragraphs_are_preserved():

    text = """
First paragraph contains information.

Second paragraph contains additional
information.
"""

    chunks = chunk_page(
        text,
        page_number=1,
        chunk_size=20,
        overlap=5,
    )

    assert chunks
    assert all(
        chunk["page"] == 1
        for chunk in chunks
    )


def test_chunk_size_is_validated():

    with pytest.raises(ValueError):
        chunk_page(
            "some text",
            page_number=1,
            chunk_size=10,
            overlap=10,
        )
