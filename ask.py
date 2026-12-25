"""Command-line question answering against the store built by ingest.py.

    python ask.py                      # interactive
    python ask.py "your question"      # one shot
"""
import logging
import sys

from core import ask, count_chunks, label
from logging_setup import setup_logging

log = logging.getLogger(__name__)

def show(answer, used):
    print(f"\n{answer}\n")
    if used:
        print("Sources:")
        for index, (document, score) in enumerate(used, start=1):
            print(f" {label(document, index)} (distance {score:.3f})")
    print()

def main():
    setup_logging(console_level=logging.WARNING)

    total = count_chunks()
    if total == 0:
        print("The collection is empty. Run `python ingest.py` first.")
        return
    
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        show(*ask(question))
        return

    print(f"Ready. {total} chunks indexed. Type a question, or 'exit'.\n")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return

        if question.lower() in {"exit", "quit"}:
            return
        if not question:
            continue

        try:
            show(*ask(question))
        except Exception:
            log.exception("Failed to answer %r", question)
            print("Something went wrong - see logs/rag.log\n")

if __name__ == "__main__":
    main()