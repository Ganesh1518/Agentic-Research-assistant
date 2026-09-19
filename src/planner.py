from google.genai import types

from config.settings import get_settings
from src.llm import generate_content, make_gemini_client
from src.prompts import SystemPrompts
from src.schemas import QueryExpansion, ResearchPlan


class ResearchPlanner:

    def __init__(self):
        settings = get_settings()

        self.client = make_gemini_client(
            api_key=settings.gemini_api_key
        )

        self.model = settings.gemini_model

    def create_plan(
        self,
        question: str,
    ) -> ResearchPlan:

        response = generate_content(
            self.client,
            model=self.model,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=(
                    SystemPrompts.RESEARCH_PLANNER
                ),
                response_mime_type="application/json",
                response_schema=ResearchPlan,
                temperature=0.1,
            ),
        )

        return ResearchPlan.model_validate_json(
            response.text
        )

    def expand(
        self,
        question: str,
    ) -> QueryExpansion:

        response = generate_content(
            self.client,
            model=self.model,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=(
                    SystemPrompts.QUERY_TRANSFORMER
                ),
                response_mime_type="application/json",
                response_schema=QueryExpansion,
                temperature=0.2,
            ),
        )

        return QueryExpansion.model_validate_json(
            response.text
        )
