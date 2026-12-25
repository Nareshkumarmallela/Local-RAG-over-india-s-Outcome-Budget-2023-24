"""Append one JSON object per question to logs/queries.jsonl.
    
Read it back with:
    import pandas as pd
    q = pd.read_json("logs/queries.jsonl", lines=True)
"""

import json
import logging
from datetime import datetime, timezone

import config

log = logging.getLogger(__name__)

QUERY_LOG = config.LOG_DIR / "queries.jsonl"


def log_query(question, search_query, scored, answer, timings):
    """scored: list of (Document, distance) tuples. timings: dict of seconds."""
    if not config.LOG_TRANSCRIPTS:
        return

    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "search_query": search_query,
        "retrived": [
            {
                "source": document.metadata.get("source"),
                "page": document.metadata.get("page"),
                "distance": round(float(score),4)
            } for document, score in scored
        ],
        "answer": answer,
        "refused": config.REFUSAL.lower()[:20] in answer.lower(),
        "timings_ms": {key: round(value * 1000) for key, value in timings.items()},
    }

    try:
        config.LOG_DIR.mkdir(exist_ok=True)
        with QUERY_LOG.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii= False) + "\n")
    except OSError:
        log.warning("Could not write query log", exc_info=True)
