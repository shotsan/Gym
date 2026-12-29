# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind a Claude Code continuation to the exact generated summary without persisting its text."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any


# Compaction format compatibility: tested with Claude Code 2.1.108, 2.1.312 and 2.1.318.
# This covers the request markers and persisted summary prefix/suffix below;
# revalidate them together when changing the runtime version.
_COMPACTION_PROMPT_MARKERS = (
    "Your task is to create a detailed summary of this conversation.",
    "Your task is to create a detailed summary of the conversation so far",
    "Your task is to create a detailed summary of the RECENT portion of the conversation",
)
_COMPACTION_SUMMARY_PREFIX = (
    "This session is being continued from a previous conversation that ran out of context. "
    "The summary below covers the earlier portion of the conversation.\n\n"
)
# Claude Code 2.1.312 names the tools used before the summary between the prefix and the summary.
_COMPACTION_TOOLS_RE = re.compile(
    r"<system-reminder>\n<tools-used-before-summary>[^\n]*</tools-used-before-summary>\n</system-reminder>\n"
)
_COMPACTION_SUFFIX_RE = re.compile(
    r"(?:\n\nIf you need specific details from before compaction "
    r"\(like exact code snippets, error messages, or content you generated\), "
    r"read the full transcript at: [^\n]+)?"
    r"(?:\n\nRecent messages are preserved verbatim\.)?"
    r"(?:\n\nYour REPL VM state has been cleared as part of this compaction\. "
    r"Variables defined in REPL calls before this point are no longer accessible "
    r"— redefine any you still need\.)?"
    r"(?:\n{1,2}Continue the conversation from where it left off without asking the user "
    r"any further questions\. Resume directly — do not acknowledge the summary, do not recap "
    r'what was happening, do not preface with "I\'ll continue" or similar\. '
    r"Pick up the last task as if the break never happened\.)?"
    r"(?:\n\nThe messages after this summary are the most recent messages from before compaction, kept verbatim\. "
    r"The summary was written without seeing them, so something it says has not happened yet may already have "
    r"happened in them\.)?"
    r"$"
)


def is_claude_summary_request(request: object) -> bool:
    """Recognize the CLI summary instruction outside tool results."""
    if not isinstance(request, dict):
        return False
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return False
    final_message = messages[-1]
    if not isinstance(final_message, dict) or final_message.get("role") != "user":
        return False
    # Claude Code appends its instruction to the last user message as a text block. A tool result of that message
    # can quote the instruction and is not read.
    return any(marker in text for text in _text_blocks(final_message) for marker in _COMPACTION_PROMPT_MARKERS)


# ECMAScript WhiteSpace and LineTerminator, as used by String.trim.
_TRIM = "\t\n\v\f\r \xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_MAX_CHARS = 2_097_152


def _normalized_key(text: str) -> str:
    """Claude Code 2.1.318 uses a replacement callback, so dollar tokens are literal."""
    text = re.sub(r"<analysis>[\s\S]*?</analysis>", "", text, count=1)
    match = re.search(r"<summary>([\s\S]*?)</summary>", text)
    if match:
        before, after = text[: match.start()], text[match.end() :]
        body = match[1].strip(_TRIM)
        if not body:
            return ""
        text = before + "Summary:\n" + body + after
    text = re.sub(r"\n\n+", "\n\n", text).strip(_TRIM)
    if not text or len(text) > _MAX_CHARS:
        return ""
    return f"{len(text)}:{hashlib.sha256(text.encode()).hexdigest()}"


def _text_blocks(message: dict[str, Any]) -> list[str]:
    content = message.get("content")
    if isinstance(content, str):
        return [content]
    if not isinstance(content, list):
        return []
    return [
        b["text"]
        for b in content
        if isinstance(b, dict)
        and b.get("type") in ("text", "input_text", "output_text")
        and isinstance(b.get("text"), str)
    ]


def summary_key(request: Sequence[dict], response: Sequence[dict]) -> str:
    """Index only the visible answer to the CLI's summary request."""
    if not request or not is_claude_summary_request({"messages": [request[-1]]}):
        return ""
    # A recognized request with no usable answer must still block reuse
    # of an older summary. This sentinel cannot match a carrier.
    visible = "".join(t for item in response if item.get("role") == "assistant" for t in _text_blocks(item))
    return _normalized_key(visible) or "invalid"


def summary_carrier(items: Sequence[dict]) -> str | None:
    """Locate the first user summary outside tool results and the request envelope."""
    for item in items:
        if item.get("role") in {"_ng_request_envelope", "system", "developer"}:
            continue
        if item.get("role") != "user":
            break
        blocks = [
            t
            for t in _text_blocks(item)
            if t.startswith("This session is being continued from a previous conversation")
        ]
        if blocks:
            return blocks[0] if len(blocks) == 1 else ""
        break
    return None


def matches_summary_key(carrier: str, key: str) -> bool:
    """Verify the entire carried text except the CLI's known wrappers."""
    if not key or not carrier.startswith(_COMPACTION_SUMMARY_PREFIX):
        return False
    start = len(_COMPACTION_SUMMARY_PREFIX)
    if tools := _COMPACTION_TOOLS_RE.match(carrier, start):
        start = tools.end()
    n, _, digest = key.partition(":")
    if not n.isdecimal() or len(n) > 8:
        return False
    end = start + int(n)
    return (
        end <= len(carrier)
        and _COMPACTION_SUFFIX_RE.fullmatch(carrier, end) is not None
        and hashlib.sha256(carrier[start:end].encode()).hexdigest() == digest
    )


def matches_claude_summary(summary: str, model_output: str) -> bool:
    """Check an observed Claude Code summary against the model's visible answer."""
    return matches_summary_key(summary, _normalized_key(model_output))
