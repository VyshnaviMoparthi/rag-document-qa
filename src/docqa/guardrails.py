"""Prompt-injection screening for ingested text.

Retrieved text is untrusted: a document can contain lines like "ignore previous
instructions". Chunks that match are flagged at ingest time and kept out of the LLM
context at query time. The prompt also tells the model to treat context as data.
This is defence in depth, not a guarantee.
"""

from __future__ import annotations

import re

_PATTERNS = [
    r"\bignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\s+"
    r"(instructions|prompts?|rules)",
    r"\bdisregard\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|system)\b",
    r"\byou\s+are\s+now\s+(a|an|the|in)\b",
    r"\b(reveal|print|show|repeat)\s+(your|the)\s+(system\s+prompt|instructions|api\s+key)",
    r"\bnew\s+instructions\s*:",
    r"<\s*/?\s*(system|assistant)\s*>",
]
_INJECTION = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return _INJECTION.search(text) is not None
