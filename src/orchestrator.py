from __future__ import annotations

from google.genai import types
from pydantic import BaseModel, Field

from config.settings import get_settings
from src.citations import build_reference_list
from src.evidence import EvidenceEvaluator
from src.llm import generate_content, make_gemini_client
from src.planner import ResearchPlanner
from src.prompts import SystemPrompts, format_evidence
from src.retrieval import RetrievalPipeline
from src.security import SecurityGateway
from src.sources import ArxivSource, deduplicate_papers


class FinalAnswer(BaseModel):
    answer: str
    claims: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    evidence_sufficient: bool
    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )


class ResearchOrchestrator:

    def __init__(self):
        settings = get_settings()

        self.client = make_gemini_client(
            api_key=settings.gemini_api_key
        )

        self.model = settings.gemini_model

        self.planner = ResearchPlanner()
        self.retrieval = RetrievalPipeline(
            persist_dir=settings.chroma_path,
            embedding_model=settings.embedding_model,
            reranker_model=settings.reranker_model,
        )
        self.evidence = EvidenceEvaluator()
        self.arxiv = ArxivSource(
            timeout=settings.request_timeout_seconds,
        )

        self.retrieval.index_directory(
            settings.local_papers_dir,
            max_pdf_bytes=settings.max_pdf_bytes,
        )

    def fetch_arxiv_papers(
        self,
        queries: list[str],
        results_per_query: int,
    ) -> int:
        """Search arXiv and index new abstracts; returns how many were added."""

        papers = []

        for query in queries:
            papers.extend(
                self.arxiv.search(
                    query,
                    limit=results_per_query,
                    page_size=results_per_query,
                )
            )

        return self.retrieval.index_papers(
            deduplicate_papers(papers)
        )

    @staticmethod
    def _insufficient_evidence(plan: dict) -> dict:
        return {
            "answer": (
                "I could not retrieve sufficient "
                "evidence to answer this question reliably."
            ),
            "claims": [],
            "limitations": [],
            "confidence": 0.0,
            "sources": [],
            "research_plan": plan,
        }

    def run(
        self,
        question: str,
        user_role: str = "public",
    ) -> dict:

        settings = get_settings()

        # ------------------------------------------
        # 1. PLAN
        # ------------------------------------------

        plan = self.planner.create_plan(
            question
        )

        queries = plan.search_queries[
            : settings.max_queries_per_question
        ]

        # ------------------------------------------
        # 2. FETCH EXTERNAL PAPERS (arXiv abstracts)
        # ------------------------------------------

        if settings.arxiv_enabled:
            self.fetch_arxiv_papers(
                queries[: settings.arxiv_queries_per_question],
                results_per_query=settings.max_search_results_per_source,
            )

        if self.retrieval.collection.count() == 0:
            return self._insufficient_evidence(plan.model_dump())

        # ------------------------------------------
        # 3. SEARCH (dense + BM25, fused with RRF)
        # ------------------------------------------

        all_candidates = []

        for search_query in queries:

            candidates = self.retrieval.hybrid_search(
                search_query,
                dense_top_k=settings.retrieval_top_k,
                bm25_top_k=settings.retrieval_top_k,
                final_top_k=settings.retrieval_top_k,
                user_role=user_role,
            )

            all_candidates.extend(candidates)

        # Deduplicate.
        unique = {}

        for item in all_candidates:
            unique[item["id"]] = item

        candidates = list(unique.values())

        # ------------------------------------------
        # 4. RERANK
        # ------------------------------------------

        ranked = self.retrieval.rerank_with_cross_encoder(
            question,
            candidates,
            top_k=settings.rerank_top_k,
        )

        if not ranked:
            return self._insufficient_evidence(plan.model_dump())

        # ------------------------------------------
        # 5. SYNTHESIZE
        # ------------------------------------------

        context = "\n\n---\n\n".join(
            format_evidence(
                doc["id"],
                doc["metadata"].get("title"),
                doc["metadata"].get("page"),
                doc["text"],
            )
            for doc in ranked
        )

        response = generate_content(
            self.client,
            model=self.model,
            contents=(
                f"Research question:\n{question}\n\n"
                f"Research plan:\n{plan.model_dump_json()}\n\n"
                "Evidence:\n"
                f"{SecurityGateway.wrap_untrusted_evidence(context)}"
            ),
            config=types.GenerateContentConfig(
                system_instruction=(
                    SystemPrompts.SUMMARIZER
                ),
                response_mime_type="application/json",
                response_schema=FinalAnswer,
                temperature=0.1,
            ),
        )

        result = FinalAnswer.model_validate_json(
            response.text
        )

        # ------------------------------------------
        # 6. CITATIONS
        # ------------------------------------------

        references = build_reference_list(
            ranked
        )

        # ------------------------------------------
        # 7. ABSTENTION
        # ------------------------------------------

        if not result.evidence_sufficient:
            result.answer = (
                result.answer
                + "\n\n"
                "The available evidence is insufficient "
                "for a high-confidence conclusion."
            )

        return {
            "answer": result.answer,
            "claims": result.claims,
            "limitations": result.limitations,
            "confidence": result.confidence,
            "sources": references,
            "research_plan": plan.model_dump(),
        }
