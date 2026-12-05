import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from evaluation_lab import EVALUATION_SCENARIOS, evaluate_result
from rag import ROOT, ask


DEFAULT_MODELS = ["gpt-4o-mini", "gpt-4.1-mini"]
OUTPUT_PATH = ROOT / "experiment_results.json"


def passage_signature(passages):
    payload = json.dumps(
        [{"label": item["label"], "text": item["text"]} for item in passages],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def run_experiment(scenario, models, judge_model, top_k):
    question = scenario["question"]
    expected_output = scenario["expected_output"]
    records = []
    reference_signature = None
    original_model = os.environ.get("OPENAI_MODEL")

    try:
        for model in models:
            os.environ["OPENAI_MODEL"] = model
            started_at = time.perf_counter()
            answer, passages = ask(question, top_k=top_k)
            answer_seconds = time.perf_counter() - started_at
            current_signature = passage_signature(passages)
            if reference_signature is None:
                reference_signature = current_signature
            elif current_signature != reference_signature:
                raise RuntimeError("Retrieved passages changed between model runs; the experiment is invalid.")

            result = {
                "question": question,
                "expected_output": expected_output,
                "answer": answer,
                "passages": passages,
            }
            deepeval_started_at = time.perf_counter()
            deepeval_scores = evaluate_result(result, full=True)
            deepeval_seconds = time.perf_counter() - deepeval_started_at

            records.append(
                {
                    "answer_model": model,
                    "judge_model": judge_model,
                    "top_k": top_k,
                    "question": question,
                    "expected_output": expected_output,
                    "answer": answer,
                    "answer_seconds": round(answer_seconds, 3),
                    "deepeval_seconds": round(deepeval_seconds, 3),
                    "passage_signature": current_signature,
                    "passages": passages,
                    "deepeval": deepeval_scores,
                }
            )
            print(f"Completed {model}")
            print(f"DeepEval: {[(item['name'], round(item['score'], 3)) for item in deepeval_scores]}")
    finally:
        if original_model is None:
            os.environ.pop("OPENAI_MODEL", None)
        else:
            os.environ["OPENAI_MODEL"] = original_model

    return records


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Compare RAG answer models with DeepEval.")
    parser.add_argument("--scenario", choices=[item["name"] for item in EVALUATION_SCENARIOS], default="Direct principle")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--judge-model", default=os.getenv("OPENAI_JUDGE_MODEL", "gpt-4o-mini"))
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    scenario = next(item for item in EVALUATION_SCENARIOS if item["name"] == args.scenario)
    print(f"Scenario: {scenario['name']}")
    print(f"Models: {', '.join(args.models)}")
    print(f"Judge: {args.judge_model}; top_k: {args.top_k}")
    records = run_experiment(scenario, args.models, args.judge_model, args.top_k)
    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scenario": scenario,
        "fixed_settings": {
            "top_k": args.top_k,
            "judge_model": args.judge_model,
            "chunking": "1200 characters / 200 overlap",
            "retrieval": "semantic cosine search",
            "passage_signature": records[0]["passage_signature"],
        },
        "runs": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(f"Saved experiment results to {args.output}")


if __name__ == "__main__":
    main()
