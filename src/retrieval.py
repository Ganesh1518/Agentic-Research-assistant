from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.ingestion import (
    DocumentIngestionError,
    chunk_pages,
    extract_pdf_pages,
    extract_text_file,
)
from src.observability import logger
from src.sources import PaperRecord


class RetrievalPipeline:

    def __init__(
        self,
        persist_dir: str = "./data/chroma",
        embedding_model: str = (
            "BAAI/bge-large-en-v1.5"
        ),
        reranker_model: str = (
            "cross-encoder/"
            "ms-marco-MiniLM-L-6-v2"
        ),
    ):

        self.chroma_client = (
            chromadb.PersistentClient(
                path=persist_dir
            )
        )

        self.embed_fn = (
            embedding_functions
            .SentenceTransformerEmbeddingFunction(
                model_name=embedding_model
            )
        )

        self.collection = (
            self.chroma_client
            .get_or_create_collection(
                name="research_papers",
                embedding_function=(
                    self.embed_fn
                ),
                metadata={
                    "hnsw:space": "cosine"
                },
            )
        )

        self.cross_encoder = CrossEncoder(
            reranker_model,
            device="cpu",
        )

        # BM25 corpus is loaded from Chroma.
        self._bm25 = None
        self._bm25_records = []

        self._rebuild_bm25()

    # ==================================================
    # INDEXING
    # ==================================================

    def index_chunks(
        self,
        document_id: str,
        title: str,
        chunks: list[dict],
        metadata: dict[str, Any] | None = None,
        rebuild_bm25: bool = True,
    ) -> int:

        if not chunks:
            return 0

        metadata = metadata or {}

        # Delete previous version first.
        self.collection.delete(
            where={
                "document_id": document_id
            }
        )

        ids = []
        documents = []
        metadatas = []

        for index, chunk in enumerate(
            chunks
        ):

            text = chunk["text"].strip()

            if not text:
                continue

            chunk_id = (
                f"{document_id}:"
                f"chunk:{index}"
            )

            chunk_metadata = {
                "document_id": document_id,
                "title": title,
                "page": (
                    chunk.get("page")
                    if chunk.get("page")
                    is not None
                    else -1
                ),
                "source": metadata.get(
                    "source",
                    "unknown",
                ),
                "year": metadata.get(
                    "year",
                    -1,
                ),
                "role": metadata.get(
                    "role",
                    "public",
                ),
                "url": metadata.get("url", ""),
            }

            ids.append(chunk_id)
            documents.append(text)
            metadatas.append(
                chunk_metadata
            )

        if not ids:
            return 0

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

        if rebuild_bm25:
            self._rebuild_bm25()

        return len(ids)

    def index_papers(
        self,
        papers: list[PaperRecord],
    ) -> int:
        """Index paper abstracts, skipping papers already in the collection."""

        indexed = 0

        for paper in papers:

            if not paper.abstract:
                continue

            if self.collection.get(ids=[f"{paper.paper_id}:chunk:0"])["ids"]:
                continue

            indexed += self.index_chunks(
                document_id=paper.paper_id,
                title=paper.title,
                chunks=[
                    {
                        "text": f"{paper.title}\n\n{paper.abstract}",
                        "page": None,
                    }
                ],
                metadata={
                    "source": paper.source,
                    "year": paper.year or -1,
                    "url": paper.url or "",
                },
                rebuild_bm25=False,
            )

        if indexed:
            self._rebuild_bm25()

        return indexed

    def index_local_pdf(
        self,
        path: str | Path,
        title: str,
        max_bytes: int,
    ) -> int:

        data = Path(path).read_bytes()

        if len(data) > max_bytes:
            raise DocumentIngestionError(
                f"{title} exceeds the maximum allowed size."
            )

        return self.index_chunks(
            document_id=title,
            title=title,
            chunks=chunk_pages(extract_pdf_pages(data)),
            metadata={"source": "local PDF"},
        )

    def index_local_text(
        self,
        path: str | Path,
        title: str,
    ) -> int:

        return self.index_chunks(
            document_id=title,
            title=title,
            chunks=chunk_pages(extract_text_file(path)),
            metadata={"source": "local text"},
        )

    def index_directory(
        self,
        directory: str | Path,
        max_pdf_bytes: int,
    ) -> dict[str, int]:

        directory = Path(directory)
        indexed: dict[str, int] = {}

        if not directory.is_dir():
            return indexed

        for path in sorted(directory.iterdir()):

            suffix = path.suffix.lower()

            try:
                if suffix == ".pdf":
                    indexed[path.name] = self.index_local_pdf(
                        path,
                        title=path.name,
                        max_bytes=max_pdf_bytes,
                    )
                elif suffix == ".txt":
                    indexed[path.name] = self.index_local_text(
                        path,
                        title=path.name,
                    )
            except (DocumentIngestionError, UnicodeDecodeError) as exc:
                logger.warning("Skipping %s: %s", path.name, exc)

        return indexed

    # ==================================================
    # BM25
    # ==================================================

    def _rebuild_bm25(self):

        total = self.collection.count()

        if total == 0:
            self._bm25 = None
            self._bm25_records = []
            return

        result = self.collection.get(
            include=[
                "documents",
                "metadatas",
            ]
        )

        records = []

        for i, doc_id in enumerate(
            result["ids"]
        ):

            records.append(
                {
                    "id": doc_id,
                    "text": result[
                        "documents"
                    ][i],
                    "metadata": result[
                        "metadatas"
                    ][i],
                }
            )

        self._bm25_records = records

        tokenized = [
            record["text"]
            .lower()
            .split()
            for record in records
        ]

        if tokenized:
            self._bm25 = BM25Okapi(
                tokenized
            )

    def bm25_search(
        self,
        query: str,
        top_k: int = 30,
        user_role: str = "public",
    ) -> list[dict]:

        if self._bm25 is None:
            return []

        scores = self._bm25.get_scores(
            query.lower().split()
        )

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )

        results = []

        for index in ranked_indices:

            record = self._bm25_records[
                index
            ]

            role = record[
                "metadata"
            ].get(
                "role",
                "public",
            )

            if role not in {
                "public",
                user_role,
            }:
                continue

            item = {
                **record,
                "bm25_score": float(
                    scores[index]
                ),
            }

            results.append(item)

            if len(results) >= top_k:
                break

        return results

    # ==================================================
    # DENSE
    # ==================================================

    def dense_search(
        self,
        query: str,
        top_k: int = 30,
        user_role: str = "public",
    ) -> list[dict]:

        result = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where={
                "role": {
                    "$in": [
                        "public",
                        user_role,
                    ]
                }
            },
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        results = []

        ids = result[
            "ids"
        ][0]

        documents = result[
            "documents"
        ][0]

        metadatas = result[
            "metadatas"
        ][0]

        distances = result[
            "distances"
        ][0]

        for i, doc_id in enumerate(
            ids
        ):

            results.append(
                {
                    "id": doc_id,
                    "text": documents[i],
                    "metadata": metadatas[i],
                    "distance": float(
                        distances[i]
                    ),
                }
            )

        return results

    # ==================================================
    # RRF
    # ==================================================

    @staticmethod
    def reciprocal_rank_fusion(
        result_lists: list[list[dict]],
        k: int = 60,
    ) -> list[dict]:

        scores = defaultdict(float)
        documents = {}

        for result_list in result_lists:

            for rank, document in enumerate(
                result_list,
                start=1,
            ):

                doc_id = document["id"]

                scores[doc_id] += (
                    1.0
                    / (k + rank)
                )

                documents[doc_id] = document

        ranked_ids = sorted(
            scores,
            key=scores.get,
            reverse=True,
        )

        output = []

        for doc_id in ranked_ids:

            item = documents[doc_id].copy()

            item["rrf_score"] = (
                scores[doc_id]
            )

            output.append(item)

        return output

    # ==================================================
    # HYBRID
    # ==================================================

    def hybrid_search(
        self,
        query: str,
        dense_top_k: int = 30,
        bm25_top_k: int = 30,
        final_top_k: int = 30,
        user_role: str = "public",
    ) -> list[dict]:

        dense_results = (
            self.dense_search(
                query,
                top_k=dense_top_k,
                user_role=user_role,
            )
        )

        bm25_results = (
            self.bm25_search(
                query,
                top_k=bm25_top_k,
                user_role=user_role,
            )
        )

        fused = (
            self.reciprocal_rank_fusion(
                [
                    dense_results,
                    bm25_results,
                ]
            )
        )

        return fused[
            :final_top_k
        ]

    # ==================================================
    # RERANK
    # ==================================================

    def rerank_with_cross_encoder(
        self,
        query: str,
        candidate_docs: list[dict],
        top_k: int = 8,
    ) -> list[dict]:

        if not candidate_docs:
            return []

        pairs = [
            [
                query,
                document["text"],
            ]
            for document in candidate_docs
        ]

        scores = self.cross_encoder.predict(
            pairs,
            show_progress_bar=False,
        )

        for document, score in zip(
            candidate_docs,
            scores,
            strict=True,
        ):

            document[
                "cross_encoder_score"
            ] = float(score)

        ranked = sorted(
            candidate_docs,
            key=lambda x: x[
                "cross_encoder_score"
            ],
            reverse=True,
        )

        return self._apply_source_diversity(
            ranked,
            top_k,
        )

    # ==================================================
    # SOURCE DIVERSITY
    # ==================================================

    @staticmethod
    def _apply_source_diversity(
        documents: list[dict],
        top_k: int,
    ) -> list[dict]:

        selected = []
        source_counts = defaultdict(int)

        # First pass: max one chunk/source.
        for document in documents:

            source_id = document[
                "metadata"
            ].get(
                "document_id",
                document["id"],
            )

            if source_counts[
                source_id
            ] >= 1:
                continue

            selected.append(document)
            source_counts[
                source_id
            ] += 1

            if len(selected) >= top_k:
                return selected

        # Second pass: fill remaining slots.
        for document in documents:

            if document in selected:
                continue

            selected.append(document)

            if len(selected) >= top_k:
                break

        return selected
