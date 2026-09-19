from google.genai import types

from config.settings import get_settings
from src.llm import generate_content, make_gemini_client
from src.prompts import SystemPrompts
from src.schemas import ResearchClaim


class EvidenceEvaluator:

    def __init__(self):
        settings = get_settings()

        self.client = make_gemini_client(
            api_key=settings.gemini_api_key
        )

        self.model = settings.gemini_model

    def evaluate_claim(
        self,
        claim: str,
        evidence: list[dict],
    ) -> ResearchClaim:

        evidence_text = "\n\n".join(
            f"[{item['id']}] {item['text']}"
            for item in evidence
        )

        prompt = f"""
Claim:
{claim}

Evidence:
{evidence_text}
"""

        response = generate_content(
            self.client,
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    SystemPrompts.EVIDENCE_ANALYZER
                ),
                response_mime_type="application/json",
                response_schema=ResearchClaim,
                temperature=0.0,
            ),
        )

        return ResearchClaim.model_validate_json(
            response.text
        )
