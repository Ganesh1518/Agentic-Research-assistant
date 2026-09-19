"""
Direct Preference Optimization (DPO) for grounded research answers.

Fine-tunes a small open chat model with LoRA so that, given a research
question and retrieved evidence in the same format the assistant uses at
inference time, it prefers grounded, cited answers over fabricated ones,
answers that fail to abstain, answers that obey instructions injected into
evidence, and answers that ignore contradicting evidence.

DPO needs no separate reward model or RL sampling loop: it optimizes the
policy directly on (prompt, chosen, rejected) pairs, with the frozen base
model (LoRA adapters disabled) acting as the reference policy.

Usage (from the project root):
    python -m training.dpo_train
    python -m training.dpo_train --max-steps 2 --cpu   # quick smoke run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.prompts import SystemPrompts, format_evidence
from src.security import SecurityGateway

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATA_PATH = Path(__file__).with_name("preference_pairs.jsonl")
REQUIRED_KEYS = {"question", "evidence", "chosen", "rejected"}


def load_preference_pairs(path: Path = DATA_PATH) -> list[dict]:

    pairs = []

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):

        if not line.strip():
            continue

        row = json.loads(line)

        missing = REQUIRED_KEYS - row.keys()

        if missing:
            raise ValueError(
                f"{path}:{line_number} is missing {sorted(missing)}"
            )

        if row["chosen"].strip() == row["rejected"].strip():
            raise ValueError(
                f"{path}:{line_number} has identical chosen and rejected answers"
            )

        pairs.append(row)

    if not pairs:
        raise ValueError(f"{path} contains no preference pairs")

    return pairs


def to_conversation(pair: dict) -> dict:

    evidence = "\n\n---\n\n".join(
        format_evidence(
            item["id"],
            item["title"],
            item.get("page"),
            item["text"],
        )
        for item in pair["evidence"]
    )

    prompt = (
        f"Research question:\n{pair['question']}\n\n"
        "Evidence:\n"
        f"{SecurityGateway.wrap_untrusted_evidence(evidence)}"
    )

    return {
        "prompt": [
            {"role": "system", "content": SystemPrompts.SUMMARIZER},
            {"role": "user", "content": prompt},
        ],
        "chosen": [{"role": "assistant", "content": pair["chosen"]}],
        "rejected": [{"role": "assistant", "content": pair["rejected"]}],
    }


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])

    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", default="dpo_aligned_model")
    parser.add_argument("--final-dir", default="dpo_aligned_model_final")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--cpu", action="store_true")

    return parser.parse_args()


def main() -> None:

    args = parse_args()

    # Heavy ML imports stay here so the data helpers import without torch.
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    pairs = load_preference_pairs(args.data)
    dataset = Dataset.from_list([to_conversation(pair) for pair in pairs])

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model)

    config = DPOConfig(
        output_dir=args.output_dir,
        beta=args.beta,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        max_length=1024,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        use_cpu=args.cpu,
        seed=42,
    )

    trainer = DPOTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )

    print(f"Training on {len(pairs)} preference pairs with {args.model}")

    trainer.train()

    trainer.save_model(args.final_dir)
    tokenizer.save_pretrained(args.final_dir)

    logged = [
        entry
        for entry in trainer.state.log_history
        if "rewards/accuracies" in entry
    ]

    if logged:
        last = logged[-1]
        print(
            f"Last step: reward accuracy {last['rewards/accuracies']:.2f}, "
            f"reward margin {last['rewards/margins']:.3f}"
        )

    print(f"LoRA adapter saved to {args.final_dir}/")


if __name__ == "__main__":
    main()
