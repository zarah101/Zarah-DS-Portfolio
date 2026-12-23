"""
run_eval.py - score the agent against eval_questions.json

    python run_eval.py            # all questions
    python run_eval.py --limit 2  # quick check first
    python run_eval.py --holdout  # questions not used for tuning

answerable     : Claude compares the answer to an expected answer from the source docs
should_decline : passes only if the agent says it can't answer
"""

import argparse
import contextlib
import io
import json
import os
import sys

import observability
from agent import Agent
from ingest import chunk_text, load_all_documents
from llm import MODEL, ask_claude

# keep eval runs out of the real trace log
observability.TRACE_LOG_PATH = os.devnull

DECLINE_PHRASES = ("not enough information", "can only answer questions related")

JUDGE_SYSTEM = (
    "You grade a Q&A system. Compare the answer to the expected answer. "
    "PASS if it gets the key facts right, even with different wording or extra "
    "correct detail. FAIL if a key fact is missing or wrong, or if it declines to answer. "
    "Start your reply with PASS or FAIL, then give one short sentence explaining why."
)


def grade(item: dict, answer: str) -> tuple:
    """return (passed, reason)"""
    if item["type"] == "should_decline":
        declined = any(p in answer.lower() for p in DECLINE_PHRASES)
        return declined, "Declined" if declined else "Answered instead of declining"

    verdict = ask_claude(
        f"Question: {item['question']}\n\n"
        f"Expected answer: {item['expected']}\n\n"
        f"Answer to grade: {answer}",
        system=JUDGE_SYSTEM,
    )
    return verdict.upper().startswith("PASS"), verdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only run the first N questions")
    parser.add_argument("--holdout", action="store_true", help="run eval_holdout.json")
    args = parser.parse_args()
    questions_file = "eval_holdout.json" if args.holdout else "eval_questions.json"
    results_file = "eval_results_holdout.json" if args.holdout else "eval_results.json"

    with open(questions_file, encoding="utf-8") as f:
        items = json.load(f)[: args.limit]

    agent = Agent(chunk_text(load_all_documents("data")))
    results = []

    for item in items:
        answer = ""
        try:
            # hide the agent's own logging so the scores are readable
            with contextlib.redirect_stdout(io.StringIO()):
                run = agent.run(item["question"])
                answer = run["answer"]
                passed, reason = grade(item, answer)
            status = "PASS" if passed else "FAIL"
        except Exception as e:
            status, reason = "ERROR", str(e)

        results.append({**item, "answer": answer, "status": status, "reason": reason})
        print(f"[{status}] {item['id']:>2}. {item['question']}")
        if status != "PASS":
            print(f"         {reason}")

    print(f"\nModel: {MODEL}")
    for kind in ("answerable", "should_decline"):
        group = [r for r in results if r["type"] == kind]
        if group:
            print(f"{kind:<15} {sum(r['status'] == 'PASS' for r in group)}/{len(group)}")
    print(f"{'total':<15} {sum(r['status'] == 'PASS' for r in results)}/{len(results)}")

    with open(results_file, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL, "results": results}, f, indent=2, ensure_ascii=False)
    print(f"Full answers saved to {results_file}")

    if any(r["status"] == "ERROR" for r in results):
        print("Some questions errored, so this is not a valid score. Fix the errors and rerun.")
        sys.exit(1)


if __name__ == "__main__":
    main()
