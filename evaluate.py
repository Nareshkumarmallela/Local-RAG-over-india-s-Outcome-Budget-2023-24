"""Measure retrieval and answer quality against eval_set.json.

    python evaluate.py                 # both
    python evaluate.py --retrieval     # retrieval metrics only (fast)
"""
import argparse
import json
import logging

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import config
from core import ask, get_llm, get_store
from logging_setup import setup_logging

log = logging.getLogger(__name__)

EVAL_SET = config.BASE_DIR/"eval_set.json"

JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You grade answers. Compare the given answer to the answer. "
     "Reply with exactly one word: CORRECT, PARTIAL or WRONG. "
     "Wording may differ; judge the facts. "),
    ("human",
     "Question: {question}\nExpected: {expected}\nGiven: {given}\n\nVerdict:"),
])

def load_cases():
    with EVAL_SET.open(encoding="utf-8") as handle:
        return json.load(handle)

def evaluate_retrieval(cases):
    """Score on expected_pages when present, else on expected_source.
    
    With a single source document, matching on filename is meaningless -
    recall would always be 100%. Page numbers are the real test.
    """
    store = get_store()
    grounded = [c for c in cases if c.get("expected_pages") or c.get("expected_source")]
    if not grounded:
        print("No cases with an expected_source. ")
        return

    hits = 0
    reciprocal_ranks = []

    for case in grounded:
        documents = store.similarity_search(case["question"], k = config.K)

        if case.get("expected_pages"):
            wanted = set(case["expected_pages"])
            got = [(d.metadata.get("page") or 0) + 1 for d in documents]
            label_ = f"pages {sorted(wanted)}"
        else:
            wanted = {case["expected_source"]}
            got = [d.metadata.get("source") for d in documents]
            label_ = f"source {case['expected_source']}"

        ranks = [i for i, value in enumerate(got, start=1) if value in wanted]

        if ranks:
            hits += 1
            reciprocal_ranks.append(1 / ranks[0])
        else:
            reciprocal_ranks.append(0.0)
            print(f"MISS: {case['question']}")
            print(f"      wanted {label_}, got {got}")

    total = len(grounded)
    print(f"\nRecall@{config.K}: {hits}/{total} = {hits/ total:.1%}")
    print(f"MRR:        {sum(reciprocal_ranks)/ total:.3f}\n")

def evaluate_answers(cases):
    judge = JUDGE_PROMPT | get_llm() | StrOutputParser()
    tally = {"CORRECT": 0, "PARTIAL": 0, "WRONG": 0}

    for case in cases:
        answer,_ = ask(case["question"])

        if case["expected_answer"] == "NOT_IN_DOCS":
            refused = config.REFUSAL.lower()[:20] in answer.lower()
            verdict = "CORRECT" if refused else "WRONG"
        else:
            raw = judge.invoke({
                "question": case["question"],
                "expected": case["expected_answer"],
                "given": answer,
            }).strip().upper()
            verdict = next((v for v in tally if v in raw), "WRONG")

        tally[verdict] += 1
        if verdict != "CORRECT":
            print(f"{verdict}: {case['question']}")
            print(f"        got: {answer[:160]}\n")

    total = sum(tally.values())
    print(f"\n{tally} ({tally['CORRECT'] / total:.1%} correct)\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval", action="store_true",
                        help= 'retrieval metrics only')
    args = parser.parse_args()

    setup_logging(console_level=logging.WARNING)

    if not EVAL_SET.exists():
        print(f"Create {EVAL_SET.name} first - see the sample in the repo")
        return

    cases = load_cases()
    print(f"{len(cases)} cases\n")

    evaluate_retrieval(cases)
    if not args.retrieval:
        evaluate_answers(cases)


if __name__ == "__main__":
    main()