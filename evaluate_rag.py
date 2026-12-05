import argparse
import sys

from dotenv import load_dotenv

from evaluation_lab import EVALUATION_SCENARIOS, evaluate_result
from rag import ROOT, ask


def scenario_names():
    return [scenario["name"] for scenario in EVALUATION_SCENARIOS]


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(
        description="Run curated DeepEval RAG scenarios against the local letter index."
    )
    parser.add_argument("--list-scenarios", action="store_true")
    parser.add_argument("--scenario", choices=scenario_names(), default="Direct principle")
    parser.add_argument("--all", action="store_true", help="Run all scenarios; incurs more API usage.")
    args = parser.parse_args()

    if args.list_scenarios:
        for scenario in EVALUATION_SCENARIOS:
            print(f"{scenario['name']}: {scenario['question']}")
        return 0

    selected = (
        EVALUATION_SCENARIOS
        if args.all
        else [item for item in EVALUATION_SCENARIOS if item["name"] == args.scenario]
    )
    all_passed = True
    for scenario in selected:
        print(f"\nScenario: {scenario['name']}\nQuestion: {scenario['question']}")
        answer, passages = ask(scenario["question"], top_k=6)
        result = {
            "question": scenario["question"],
            "expected_output": scenario["expected_output"],
            "answer": answer,
            "passages": passages,
        }
        measurements = evaluate_result(result, full=True)
        print(f"\nAnswer:\n{answer}")
        for measurement in measurements:
            passed = measurement["passed"]
            all_passed = all_passed and passed
            print(
                f"\n{measurement['name']}: {measurement['score']:.2f} "
                f"({'PASS' if passed else 'FAIL'})"
            )
            print(f"Reason: {measurement['reason']}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())