import logging

from config.settings import get_settings
from src.retrieval import RetrievalPipeline

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    settings = get_settings()

    retrieval = RetrievalPipeline(
        persist_dir=settings.chroma_path,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model,
    )

    indexed = retrieval.index_directory(
        settings.local_papers_dir,
        max_pdf_bytes=settings.max_pdf_bytes,
    )

    for name, count in indexed.items():
        print(f"{name}: {count} chunks")

    print(
        f"Indexed {len(indexed)} documents from "
        f"{settings.local_papers_dir}; collection now has "
        f"{retrieval.collection.count()} chunks."
    )
