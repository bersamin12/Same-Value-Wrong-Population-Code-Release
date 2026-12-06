"""Create and use a tiktoken encoder for the guideline parsers.

The batch caller creates the encoder once and passes it to each parser.
"""
from __future__ import annotations

import tiktoken

ENCODING_NAME = "cl100k_base"


def get_encoder():
    return tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str, encoder) -> int:
    return len(encoder.encode(text))


def get_overlap_text(tokens: list[int], n: int, encoder) -> str:
    tail = tokens[-n:] if len(tokens) >= n else tokens
    return encoder.decode(tail)
