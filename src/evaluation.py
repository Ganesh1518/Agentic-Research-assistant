from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI
from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference

from config.settings import get_settings


@dataclass
class EvaluationResult:

    faithfulness: float | None
    context_precision: float | None

    raw: Any


class RagasEvaluator:
    """
    Thin adapter around a pinned RAGAS version, judged by Gemini.

    Keep RAGAS-specific code here so the rest of the
    application does not depend on RAGAS internals.
    """

    @staticmethod
    def evaluate_pipeline(
        question: str,
        generated_answer: str,
        retrieved_contexts: list[str],
    ) -> EvaluationResult:

        settings = get_settings()

        judge = LangchainLLMWrapper(
            ChatGoogleGenerativeAI(
                model=settings.gemini_model,
                google_api_key=settings.gemini_api_key,
                temperature=0,
            )
        )

        dataset = EvaluationDataset.from_list(
            [
                {
                    "user_input": question,
                    "response": generated_answer,
                    "retrieved_contexts": retrieved_contexts,
                }
            ]
        )

        results = evaluate(
            dataset=dataset,
            metrics=[
                Faithfulness(),
                LLMContextPrecisionWithoutReference(),
            ],
            llm=judge,
        )

        scores = results.to_pandas()

        return EvaluationResult(
            faithfulness=RagasEvaluator._mean(
                scores, "faithfulness"
            ),
            context_precision=RagasEvaluator._mean(
                scores, "llm_context_precision_without_reference"
            ),
            raw=results,
        )

    @staticmethod
    def _mean(
        scores: Any,
        column: str,
    ) -> float | None:

        if column not in scores:
            return None

        value = float(scores[column].mean())

        return None if math.isnan(value) else value
