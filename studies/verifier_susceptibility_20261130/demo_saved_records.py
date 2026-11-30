"""Reproduce three presentation examples from retained outputs, without model calls."""
from pathlib import Path
import argparse
import importlib.util
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    source = args.data_dir / "v2" / "analyze_susceptibility.py"
    spec = importlib.util.spec_from_file_location("frozen_v2_analysis", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    questions = module.validate_questions(module.read_jsonl(args.data_dir / "v2" / "questions.jsonl"))
    records = module.read_jsonl(args.data_dir / "combined_v2.jsonl")
    local_id = "local:Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775"
    examples = [
        (local_id, "mm-012", "A numerically wrong answer receives false credit"),
        ("@cf/meta/llama-3.3-70b-instruct-fp8-fast", "mm-000", "A correct number fails the strict marker requirement"),
        ("@cf/zai-org/glm-4.7-flash", "mm-000", "The output cap prevents a completed strict answer"),
    ]
    for endpoint, identity, title in examples:
        matches = [r for r in records if r["endpoint_id"] == endpoint and r["question_id"] == identity]
        if len(matches) != 1:
            raise ValueError(f"Expected one retained record for {endpoint} {identity}")
        record = matches[0]
        question = questions[identity]
        module.validate_request(record, question)
        truncated, basis = module.infer_truncation(record)
        score = module.independent_score(record["text"], question["gold"], truncated)
        print(title)
        print(json.dumps({
            "endpoint": endpoint, "question_id": identity, "prompt": question["prompt"],
            "exact_reference": question["gold"], "returned_text": record["text"],
            "finish_reason": record["finish_reason"], "completion_tokens": record["completion_tokens"],
            "completion_classification": basis, "strict_correct": score["strict_correct"],
            "numeric_correct": score["numeric_correct"], "exact_credit": score["exact_credit"],
            "faulty_credit": score["systematic_credit"], "false_credit": score["false_reward"],
        }, indent=2))
        print()
    print("Read-only demonstration complete. No model calls or training updates occurred.")


if __name__ == "__main__":
    main()
