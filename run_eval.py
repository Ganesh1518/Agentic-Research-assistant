import sys

from config.settings import get_settings
from src.evaluation import RagasEvaluator

if __name__ == "__main__":
    if not get_settings().gemini_api_key:
        sys.exit("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")

    test_question = "How does Direct Preference Optimization eliminate the reward model?"
    test_answer = (
        "Direct Preference Optimization (DPO) reparameterizes the reward function using the policy network itself. "
        "This allows the language model to be optimized directly on preference pairs using an implicit reward function."
    )
    test_contexts = [
        "By reparameterizing the reward function in terms of the policy, DPO bypasses the need for a separate reward model and optimizes LLMs directly."
    ]

    print("--- Running Automated Evaluation ---")
    scores = RagasEvaluator.evaluate_pipeline(test_question, test_answer, test_contexts)
    print("\nEvaluation Results:")
    print(scores)
