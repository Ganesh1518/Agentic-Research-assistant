from src.retrieval import (
    RetrievalPipeline,
)


def test_rrf_combines_results():

    result_a = [
        {
            "id": "a",
            "text": "document A",
            "metadata": {},
        },
        {
            "id": "b",
            "text": "document B",
            "metadata": {},
        },
    ]

    result_b = [
        {
            "id": "b",
            "text": "document B",
            "metadata": {},
        },
        {
            "id": "c",
            "text": "document C",
            "metadata": {},
        },
    ]

    fused = (
        RetrievalPipeline
        .reciprocal_rank_fusion(
            [
                result_a,
                result_b,
            ]
        )
    )

    ids = [
        item["id"]
        for item in fused
    ]

    assert set(ids) == {
        "a",
        "b",
        "c",
    }

    # B occurs highly in both rankings,
    # therefore it should rank strongly.
    assert ids.index("b") <= 1


def test_source_diversity():

    documents = [
        {
            "id": "a1",
            "text": "A",
            "metadata": {
                "document_id": "paper-a"
            },
            "cross_encoder_score": 10,
        },
        {
            "id": "a2",
            "text": "A",
            "metadata": {
                "document_id": "paper-a"
            },
            "cross_encoder_score": 9,
        },
        {
            "id": "b1",
            "text": "B",
            "metadata": {
                "document_id": "paper-b"
            },
            "cross_encoder_score": 8,
        },
    ]

    selected = (
        RetrievalPipeline
        ._apply_source_diversity(
            documents,
            top_k=2,
        )
    )

    source_ids = {
        item["metadata"][
            "document_id"
        ]
        for item in selected
    }

    assert source_ids == {
        "paper-a",
        "paper-b",
    }
