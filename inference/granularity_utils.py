#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared utilities for constructing community portraits at different granularities.
These helpers are used by both the granularity experiment script and the
standard inference pipeline to ensure identical formatting and truncation rules.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional

__all__ = [
    "normalize_profile_dict",
    "combine_summary",
    "truncate_tokens",
    "build_profile_text",
    "build_group_text",
    "build_user_level_text",
    "build_global_profile_text",
]

_PROFILE_KEYS = (
    "subreddit",
    "subreddit_portrait",
    "thread_portrait",
    "top_posts_in_subreddit",
    "top_comments_in_thread",
)


def _as_clean_str(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if val is None:
        return ""
    return str(val).strip()


def normalize_profile_dict(profile: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """
    Return a shallow copy with only known profile keys and stripped string values.
    Missing keys are filled with empty strings.
    """
    out: Dict[str, str] = {}
    if isinstance(profile, dict):
        for key in _PROFILE_KEYS:
            out[key] = _as_clean_str(profile.get(key, ""))
    else:
        for key in _PROFILE_KEYS:
            out[key] = ""
    return out


def combine_summary(profile: Optional[Dict[str, Any]], sep: str = "\n\n") -> str:
    """
    Combine subreddit and thread summaries with a separator.
    Works with either raw profile dicts or normalized ones.
    """
    prof = normalize_profile_dict(profile)
    pieces = []
    if prof["subreddit_portrait"]:
        pieces.append(prof["subreddit_portrait"])
    if prof["thread_portrait"]:
        pieces.append(prof["thread_portrait"])
    return sep.join(pieces).strip()


def truncate_tokens(text: str, max_tokens: Optional[int]) -> str:
    """
    Rough token truncation by splitting on whitespace and keeping trailing spaces.
    """
    if not isinstance(text, str):
        return text
    if max_tokens is None or max_tokens <= 0:
        return text
    tokens = re.findall(r"\S+\s*", text)
    if len(tokens) <= max_tokens:
        return text
    truncated = "".join(tokens[:max_tokens]).rstrip()
    if not truncated:
        return text
    return truncated + "..."


def build_profile_text(
    profile: Optional[Dict[str, Any]],
    granularity: str,
    token_limit: Optional[int],
    posts_limit: Optional[int],
    comments_limit: Optional[int],
) -> str:
    prof = normalize_profile_dict(profile)
    subreddit = prof["subreddit"]
    top_posts = prof["top_posts_in_subreddit"]
    top_comments = prof["top_comments_in_thread"]
    summary_body = combine_summary(prof, "\n\n")

    if granularity == "coarse":
        if subreddit:
            return truncate_tokens(f"{subreddit}", token_limit)
        return truncate_tokens("unknown", token_limit)

    if granularity == "summary":
        sections = []
        if subreddit:
            sections.append(f"Community: {subreddit}")
        if summary_body:
            sections.append("Common Identity and Values:\n" + summary_body)
        elif sections:
            sections.append("LLM summary unavailable.")
        if not sections:
            sections.append("Community summary unavailable.")
        text = "\n\n".join(sections).strip()
        return truncate_tokens(text, token_limit)

    if granularity == "fine":
        sections = []
        if subreddit:
            sections.append(f"Community: {subreddit}")
        if summary_body:
            sections.append("Common Identity and Values:\n" + summary_body)
        elif subreddit:
            sections.append("LLM summary unavailable.")
        trimmed_posts = truncate_tokens(top_posts, posts_limit)
        if trimmed_posts:
            sections.append("Representative statements:\n" + trimmed_posts)
        trimmed_comments = truncate_tokens(top_comments, comments_limit)
        if trimmed_comments:
            sections.append("Representative statements:\n" + trimmed_comments)
        if sections:
            text = "\n\n".join(sections).strip()
            return truncate_tokens(text, token_limit)

        # fall back to summaries if raw snippets missing
        if summary_body:
            return truncate_tokens(summary_body, token_limit)
        if subreddit:
            return truncate_tokens(f"Community: {subreddit}", token_limit)
        return truncate_tokens("Community description unavailable.", token_limit)

    raise ValueError(f"Unknown granularity: {granularity}")


def build_group_text(
    profile: Optional[Dict[str, Any]],
    granularity: str,
    token_limit: Optional[int],
    posts_limit: Optional[int],
    comments_limit: Optional[int],
) -> str:
    return build_profile_text(profile, granularity, token_limit, posts_limit, comments_limit)


def _clean_snippet(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    stripped = stripped.lstrip("-*• ")
    return stripped.strip()


def _split_snippets(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    chunks = re.split(r"[\r\n]+", text)
    snippets: List[str] = []
    for chunk in chunks:
        cleaned = _clean_snippet(chunk)
        if len(cleaned) >= 3:
            snippets.append(cleaned)
    return snippets


def _first_positive(*values: Optional[int]) -> Optional[int]:
    for value in values:
        if isinstance(value, int) and value > 0:
            return value
    return None


def build_user_level_text(
    profile: Optional[Dict[str, Any]],
    *,
    seed: Any = None,
    token_limit: Optional[int],
    posts_limit: Optional[int],
    comments_limit: Optional[int],
    sample_size: int = 1,
) -> str:
    """Assemble a pseudo user-level portrait by sampling individual snippets."""

    prof = normalize_profile_dict(profile)
    snippets: List[str] = []
    snippets.extend(_split_snippets(prof.get("top_posts_in_subreddit")))
    snippets.extend(_split_snippets(prof.get("top_comments_in_thread")))

    if not snippets:
        # Fall back to standard summary if no user snippets exist.
        return build_profile_text(profile, "summary", token_limit, posts_limit, comments_limit)

    rng_seed = str(seed if seed is not None else prof.get("subreddit", ""))
    rng = random.Random(rng_seed)
    rng.shuffle(snippets)

    k = max(1, min(sample_size, len(snippets)))
    selected = snippets[:k]

    snippet_limit = _first_positive(posts_limit, comments_limit, token_limit)
    formatted_parts = [f"- {truncate_tokens(snippet, snippet_limit)}" for snippet in selected]
    community = prof.get("subreddit") or "this community"
    header = f"Individual voice{'s' if k > 1 else ''} sampled from {community}:\n"
    text = header + "\n".join(formatted_parts)
    return truncate_tokens(text, token_limit)


def build_global_profile_text(token_limit: Optional[int]) -> str:
    """Return a placeholder profile indicating that no group context is provided."""

    text = "No community profile is provided; rely on general knowledge of broad user populations."
    return truncate_tokens(text, token_limit)
