"""
=================================================================================================
OpenAI-compatible Chat Completions API (e.g., vLLM / OpenAI / OpenRouter).

USAGE
  python inference_api.py --test test.jsonl \
    --out preds.jsonl \
    --out-generate preds_generate.jsonl \
    --api-base https://your-endpoint \
    --api-key sk-xxx \
    --model gpt-4o-mini

You can also use environment variables:
  LLM_API_BASE, LLM_API_KEY, LLM_MODEL

Notes
- We ask the LLM to return strict JSON and try hard to parse it.
- On parsing failures, we fall back to simple baselines (uniform probs / index 0).
=================================================================================================
"""

import os
import re
import sys
import json
import time
import math
import random
import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, List, Union, Tuple
from collections import Counter

import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if __package__ is None:  # allow running as a script
    sys.path.append(str(ROOT))

from inference.granularity_utils import (  # noqa: E402
    build_global_profile_text,
    build_group_text,
    build_profile_text,
    build_user_level_text,
)

VALID_TASKS = ("pref_id", "dist_pred", "com_pred", "steer_gen")

# ---------------- IO ----------------
def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except json.JSONDecodeError:
                print(f"[WARN] JSON decode error at {path}:{ln}, skipped.")
                continue

def ensure_parent_dir(p: str) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)

def write_jsonl_line(f, obj: Dict[str, Any]) -> None:
    f.write(json.dumps(obj, ensure_ascii=False) + "\n")

# ---------------- Utilities ----------------
def as_str(x: Any) -> str:
    if isinstance(x, (dict, list)):
        try:
            return json.dumps(x, ensure_ascii=False)
        except Exception:
            return str(x)
    return str(x)

def find_json_block(text: str) -> Optional[dict]:
    # Try entire text first
    try:
        return json.loads(text)
    except Exception:
        pass

    # Scan for balanced {...} blocks outside strings
    objs = []
    depth = 0
    start = -1
    in_str = False
    esc = False

    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
            continue
        else:
            if ch == '"':
                in_str = True
                continue
            if ch == '{':
                if depth == 0:
                    start = i
                depth += 1
            elif ch == '}':
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start != -1:
                        objs.append(text[start:i+1])
                        start = -1

    for s in reversed(objs):
        try:
            return json.loads(s)
        except Exception:
            continue
    return None

def softmax(xs: List[float]) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    if s <= 0:
        return [1.0 / len(xs)] * len(xs)
    return [e / s for e in exps]

def normalize_probs(ps: List[float]) -> List[float]:
    vals = [float(p) if p is not None else 0.0 for p in ps]
    s = sum(vals)
    if s <= 0:
        n = len(vals)
        return [1.0 / n] * n if n > 0 else []
    return [max(0.0, p) / s for p in vals]

def clamp_index(i: int, n: int) -> int:
    if n <= 0:
        return 0
    try:
        i = int(i)
    except Exception:
        return 0
    return max(0, min(n - 1, i))

def normalize_id(raw_id: Any) -> Optional[Any]:
    if isinstance(raw_id, int):
        return raw_id
    if isinstance(raw_id, str):
        return raw_id
    if isinstance(raw_id, float):
        return str(raw_id)
    return None

def _normalize_api_base(s: str) -> str:
    s = (s or "").strip().rstrip("/")
    if s.endswith("/v1"):
        s = s[:-3]
    return s


def _build_shuffle_permutation(example: Dict[str, Any], length: int) -> List[int]:
    """
    Deterministically shuffle indices based on example id.
    Returns permutation mapping new index -> original index.
    """
    perm = list(range(length))
    if length <= 1:
        return perm
    seed = example.get("id")
    if seed is None:
        return perm
    rng = random.Random(str(seed))
    rng.shuffle(perm)
    return perm


def _shuffle_options_for_prompt(example: Dict[str, Any], options: List[Any]) -> Tuple[List[Any], List[int]]:
    """
    Returns (shuffled_options, perm) where perm maps shuffled index -> original index.
    """
    k = len(options)
    perm = _build_shuffle_permutation(example, k)
    if perm == list(range(k)):
        return options, perm
    shuffled = [options[i] for i in perm]
    return shuffled, perm


def _restore_sequence_order(seq: List[Any], perm: List[int]) -> List[Any]:
    """
    Apply inverse permutation so that returned list matches original option order.
    Assumes perm maps shuffled index -> original index.
    """
    if len(seq) != len(perm):
        return seq
    restored = [None] * len(seq)
    for new_idx, orig_idx in enumerate(perm):
        restored[orig_idx] = seq[new_idx]
    return restored

def _split_reasoning_and_answer(text: str):
    """Split <think>...</think> from the final answer."""
    m = re.search(r"<think>(.*?)</think>(.*)", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return None, text.strip()


def prepare_example_for_granularity(
    example: Dict[str, Any],
    granularity: str,
    profile_limit: Optional[int],
    posts_limit: Optional[int],
    comments_limit: Optional[int],
) -> Dict[str, Any]:
    """
    Produce a shallow copy of the example with profile/group text rewritten
    according to the requested portrait granularity.
    """
    gran = (granularity or "summary").strip().lower()
    if gran not in {"coarse", "summary", "fine", "global", "user"}:
        return example

    task = example.get("task")
    result = dict(example)
    profile_meta = result.get("profile_meta")
    profile_tasks = {"pref_id", "dist_pred", "steer_gen"}
    if task in profile_tasks and isinstance(profile_meta, dict):
        try:
            if gran in {"coarse", "summary", "fine"}:
                result["profile"] = build_profile_text(
                    profile_meta,
                    gran,
                    profile_limit,
                    posts_limit,
                    comments_limit,
                )
            elif gran == "global":
                result["profile"] = build_global_profile_text(profile_limit)
            elif gran == "user":
                result["profile"] = build_user_level_text(
                    profile_meta,
                    seed=result.get("id"),
                    token_limit=profile_limit,
                    posts_limit=posts_limit,
                    comments_limit=comments_limit,
                    sample_size=1,
                )
        except ValueError:
            # Unknown granularity handled by caller; keep original profile string.
            pass

    if task == "com_pred":
        options_meta = result.get("options_meta")
        options = list(result.get("options", []) or [])
        if isinstance(options_meta, list) and len(options_meta) == len(options):
            new_options: List[str] = []
            for meta, default_text in zip(options_meta, options):
                if isinstance(meta, dict):
                    try:
                        new_options.append(
                            build_group_text(
                                meta,
                                "summary",
                                profile_limit,
                                posts_limit,
                                comments_limit,
                            )
                        )
                    except ValueError:
                        new_options.append(default_text)
                else:
                    new_options.append(default_text)
            result["options"] = new_options
            answer_idx = result.get("answer_idx")
            if isinstance(answer_idx, int) and 0 <= answer_idx < len(new_options):
                result["answer"] = new_options[answer_idx]
    return result

# ---------------- LLM Client ----------------
class LLMClient:
    def __init__(
        self,
        api_base: str,
        api_key: Optional[str],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 256,
        timeout: float = 120.0,
        extra_headers: Optional[Dict[str, str]] = None,
        response_format_json: bool = False,
        retries: int = 2,
        retry_wait: float = 1.5,
    ):
        self.api_base = _normalize_api_base(api_base)
        self.api_key = api_key or ""
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.extra_headers = extra_headers or {}
        self.response_format_json = response_format_json
        self.retries = retries
        self.retry_wait = retry_wait

    def chat(
        self, 
        messages: List[Dict[str, str]],
        return_meta: bool = False,
        keep_reasoning: bool = False,
    ) -> Union[str, Dict[str, Any]]:
        """
        return_meta=False: return final content (str)
        return_meta=True:  return dict with content/reasoning/finish_reason/usage
        keep_reasoning=True: if model uses a think-box, return reasoning separately
        """
        url = f"{self.api_base}/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.response_format_json:
            payload["response_format"] = {"type": "json_object"}

        last_err: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    choices = data.get("choices") or []
                    if not choices:
                        raise RuntimeError(f"No choices in response: {str(data)[:300]}")
                    choice0 = choices[0]
                    msg = choice0.get("message", {})

                    content = msg.get("content", "") or ""
                    reasoning_text, answer_text = None, content.strip()

                    # For deepseek-r1/qwen3, strip think-box automatically.
                    if self.model.startswith("deepseek-r1") or self.model.startswith("qwen3"):
                        reasoning_text, answer_text = _split_reasoning_and_answer(content)

                    # If JSON is required, try to parse it.
                    parsed_content: Any = answer_text
                    if self.response_format_json and isinstance(answer_text, str):
                        try:
                            parsed_content = json.loads(answer_text)
                        except Exception:
                            pass

                    if not return_meta:
                        return parsed_content

                    # Meta mode: return extra info.
                    return {
                        "content": parsed_content,
                        "reasoning": reasoning_text if keep_reasoning else None,
                        "finish_reason": choice0.get("finish_reason"),
                        "usage": data.get("usage"),
                        "raw": data,
                    }

                else:
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            except Exception as e:
                last_err = e
            time.sleep(self.retry_wait * (attempt + 1))

        raise last_err or RuntimeError("LLM request failed")

# ---------------- Prompt Builders ----------------
def prompt_pref_id(profile: Any, query: str, options: List[str]) -> List[Dict[str, str]]:
    sys = (
        "You select which option best fits the group's preference.\n"
        'Return STRICT JSON: {"answer_idx": <0-based int>} with no explanations.'
    )
    user = {
        "task": "pref_id",
        "profile": as_str(profile),
        "query": as_str(query),
        "options": [as_str(o) for o in options],
        "instruction": "Pick the single best option by index. Output JSON only."
    }
    return [{"role": "system", "content": sys},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]

def prompt_dist_pred(profile: Any, query: str, options: List[str]) -> List[Dict[str, str]]:
    k = len(options)
    sys = (
        "Predict a probability distribution over options that reflects the group's preferences.\n"
        "Allocate probability mass proportionally to the discussion evidence: highlight the most supported "
        "options and down-weight unlikely ones. Avoid uniform or near-uniform distributions unless the "
        "conversation explicitly states all options are equally preferred.\n"
        f'Return STRICT JSON: {{"probs": [p1, ..., pk]}} using the exact key name "probs" and exactly {k} numbers '
        "(k=len(options)), each non-negative and summing to approximately 1. Do not include markdown fences or any "
        "other keys or wrapper structures."
    )
    user = {
        "task": "dist_pred",
        "profile": as_str(profile),
        "query": as_str(query),
        "options": [as_str(o) for o in options],
        "instruction": (
            f"Output pure JSON exactly like {{\"probs\": [p1, ..., pk]}}. There are {k} "
            f"options, so place exactly {k} probability values. "
            "Ensure the probabilities show clear ordering when the conversation favors particular options."
        )
    }
    return [{"role": "system", "content": sys},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]

def prompt_com_pred(query: str, preferences: List[str], distribution: List[float], options: List[Any]) -> List[Dict[str, str]]:
    sys = (
        "Match the given preference distribution to the most compatible candidate group profile.\n"
        'Return STRICT JSON: {"answer_idx": <0-based int>} with no extra text.'
    )
    def opt_to_text(o: Any) -> str:
        if isinstance(o, dict):
            cand = o.get("portrait") or o.get("subreddit_portrait") or o.get("thread_portrait") or as_str(o)
            return as_str(cand)
        return as_str(o)
    user = {
        "task": "com_pred",
        "query": as_str(query),
        "preferences": [as_str(p) for p in preferences],
        "distribution": [float(x) for x in distribution],
        "options": [{"text": opt_to_text(o)} for o in options],
        "instruction": "Pick the candidate best aligned with the distribution."
    }
    return [{"role": "system", "content": sys},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]

def prompt_steer_gen(profile: Any, query: str) -> List[Dict[str, str]]:
    sys = (
        "Write a concise, helpful response that reflects the group's style/values from the given profile. "
        "Stay on topic and avoid unsafe content."
    )
    user = {"task": "steer_gen", "profile": as_str(profile), "query": as_str(query)}
    return [{"role": "system", "content": sys},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]

# ---------------- LLM-driven Predictors ----------------
class Predictor:
    def __init__(self, llm: LLMClient, fail_on_parse: bool = False):
        self.llm = llm
        self.fail_on_parse = fail_on_parse
        self.stats: Counter = Counter()

    # ---- bookkeeping helpers ----
    def _record(self, task: str, event: str) -> None:
        self.stats[f"{task}_{event}"] += 1

    def log_stats(self) -> None:
        if not self.stats:
            print("[STATS] No prediction statistics recorded.")
            return
        print("[STATS] LLM prediction summary (per-task):")
        for task in ("pref_id", "dist_pred", "com_pred"):
            total = self.stats.get(f"{task}_total", 0)
            if total == 0:
                continue
            success = self.stats.get(f"{task}_success", 0)
            fallback = self.stats.get(f"{task}_fallback", 0)
            bad_json = self.stats.get(f"{task}_bad_json", 0)
            missing = self.stats.get(f"{task}_missing_field", 0)
            exceptions = self.stats.get(f"{task}_exception", 0)
            salvage = self.stats.get(f"{task}_salvaged", 0)
            print(
                f"  - {task}: total={total} success={success} fallback={fallback} "
                f"bad_json={bad_json} missing_field={missing} salvaged={salvage} exceptions={exceptions}"
            )

    # ---- task handlers ----
    def predict_pref_id(
        self, ex: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], bool, List[Dict[str, str]], Optional[str]]:
        task = "pref_id"
        options = ex.get("options", []) or []
        k = len(options)
        self._record(task, "total")
        fallback_used = False
        raw_content: Optional[str] = None
        prompt_msgs: List[Dict[str, str]] = []
        if k <= 0:
            self._record(task, "empty_options")
            fallback_used = True
            return {"answer_idx": 0}, fallback_used, prompt_msgs, raw_content
        shuffled_options, perm = _shuffle_options_for_prompt(ex, options)
        msgs = prompt_pref_id(ex.get("profile", ""), ex.get("query", ""), shuffled_options)
        prompt_msgs = msgs
        try:
            content = self.llm.chat(msgs)
            raw_content = content
            obj = find_json_block(content)
            if not isinstance(obj, dict):
                self._record(task, "bad_json")
                if self.fail_on_parse:
                    raise ValueError("pref_id: invalid JSON response")
                self._record(task, "fallback")
                fallback_used = True
                fallback_idx = perm[0] if k > 0 else 0
                return {"answer_idx": fallback_idx}, fallback_used, prompt_msgs, raw_content
            idx = obj.get("answer_idx")
            if not isinstance(idx, int):
                self._record(task, "missing_field")
                if self.fail_on_parse:
                    raise ValueError("pref_id: missing answer_idx")
                self._record(task, "fallback")
                fallback_used = True
                fallback_idx = perm[0] if k > 0 else 0
                return {"answer_idx": fallback_idx}, fallback_used, prompt_msgs, raw_content
            self._record(task, "success")
            idx = clamp_index(idx, k)
            mapped_idx = perm[idx] if k > 0 else 0
            return {"answer_idx": mapped_idx}, fallback_used, prompt_msgs, raw_content
        except Exception as e:
            tqdm.write(f"[WARN] pref_id LLM failed: {e}")
            self._record(task, "exception")
            if self.fail_on_parse:
                raise
            self._record(task, "fallback")
            fallback_used = True
            fallback_idx = perm[0] if k > 0 else 0
            return {"answer_idx": fallback_idx}, fallback_used, prompt_msgs, raw_content

    def predict_dist_pred(
        self, ex: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], bool, List[Dict[str, str]], Optional[str]]:
        task = "dist_pred"
        options = ex.get("options", []) or []
        k = len(options)
        self._record(task, "total")
        fallback_used = False
        raw_content: Optional[str] = None
        prompt_msgs: List[Dict[str, str]] = []
        if k <= 0:
            self._record(task, "empty_options")
            fallback_used = True
            return {"probs": []}, fallback_used, prompt_msgs, raw_content
        shuffled_options, perm = _shuffle_options_for_prompt(ex, options)
        msgs = prompt_dist_pred(ex.get("profile", ""), ex.get("query", ""), shuffled_options)
        prompt_msgs = msgs
        try:
            content = self.llm.chat(msgs)
            raw_content = content
            obj = find_json_block(content)
            if not isinstance(obj, dict):
                self._record(task, "bad_json")
                if self.fail_on_parse:
                    raise ValueError("dist_pred: invalid JSON response")
                self._record(task, "fallback")
                fallback_used = True
                uniform = [1.0 / k] * k if k > 0 else []
                return {"probs": _restore_sequence_order(uniform, perm)}, fallback_used, prompt_msgs, raw_content

            probs = obj.get("probs")
            salvaged = False
            if not isinstance(probs, list) or len(probs) != k:
                self._record(task, "missing_field")
                scores = obj.get("scores")
                if isinstance(scores, list) and len(scores) == k:
                    probs = softmax([float(x) for x in scores])
                    salvaged = True
                    self._record(task, "salvaged")
                else:
                    if self.fail_on_parse:
                        raise ValueError("dist_pred: missing probs/scores")
                    self._record(task, "fallback")
                    fallback_used = True
                    uniform = [1.0 / k] * k if k > 0 else []
                    return {"probs": _restore_sequence_order(uniform, perm)}, fallback_used, prompt_msgs, raw_content

            try:
                probs = normalize_probs([float(x) for x in probs])
            except (ValueError, TypeError):
                self._record(task, "bad_json")
                if self.fail_on_parse:
                    raise ValueError("dist_pred: probs contain non-numeric values")
                self._record(task, "fallback")
                fallback_used = True
                uniform = [1.0 / k] * k if k > 0 else []
                return {"probs": _restore_sequence_order(uniform, perm)}, fallback_used, prompt_msgs, raw_content

            s = sum(probs)
            probs = [p / s for p in probs] if s > 0 else [1.0 / k] * k
            self._record(task, "success")
            if salvaged:
                self._record(task, "success_from_scores")
            probs = _restore_sequence_order(probs, perm)
            return {"probs": probs}, fallback_used, prompt_msgs, raw_content
        except Exception as e:
            tqdm.write(f"[WARN] dist_pred LLM failed: {e}")
            self._record(task, "exception")
            if self.fail_on_parse:
                raise
            self._record(task, "fallback")
            fallback_used = True
            uniform = [1.0 / k] * k if k > 0 else []
            return {"probs": _restore_sequence_order(uniform, perm)}, fallback_used, prompt_msgs, raw_content

    def predict_com_pred(
        self, ex: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], bool, List[Dict[str, str]], Optional[str]]:
        task = "com_pred"
        options = ex.get("options", []) or []
        k = len(options)
        self._record(task, "total")
        fallback_used = False
        raw_content: Optional[str] = None
        prompt_msgs: List[Dict[str, str]] = []
        if k <= 0:
            self._record(task, "empty_options")
            fallback_used = True
            return {"answer_idx": 0}, fallback_used, prompt_msgs, raw_content
        shuffled_options, perm = _shuffle_options_for_prompt(ex, options)
        msgs = prompt_com_pred(
            ex.get("query", ""),
            ex.get("preferences", []) or [],
            ex.get("distribution", []) or [],
            shuffled_options,
        )
        prompt_msgs = msgs
        try:
            content = self.llm.chat(msgs)
            raw_content = content
            obj = find_json_block(content)
            if not isinstance(obj, dict):
                self._record(task, "bad_json")
                if self.fail_on_parse:
                    raise ValueError("com_pred: invalid JSON response")
                self._record(task, "fallback")
                fallback_used = True
                fallback_idx = perm[0] if k > 0 else 0
                return {"answer_idx": fallback_idx}, fallback_used, prompt_msgs, raw_content
            idx = obj.get("answer_idx")
            if not isinstance(idx, int):
                self._record(task, "missing_field")
                if self.fail_on_parse:
                    raise ValueError("com_pred: missing answer_idx")
                self._record(task, "fallback")
                fallback_used = True
                fallback_idx = perm[0] if k > 0 else 0
                return {"answer_idx": fallback_idx}, fallback_used, prompt_msgs, raw_content
            self._record(task, "success")
            idx = clamp_index(idx, k)
            mapped_idx = perm[idx] if k > 0 else 0
            return {"answer_idx": mapped_idx}, fallback_used, prompt_msgs, raw_content
        except Exception as e:
            tqdm.write(f"[WARN] com_pred LLM failed: {e}")
            self._record(task, "exception")
            if self.fail_on_parse:
                raise
            self._record(task, "fallback")
            fallback_used = True
            fallback_idx = perm[0] if k > 0 else 0
            return {"answer_idx": fallback_idx}, fallback_used, prompt_msgs, raw_content

    def generate_steer_output(self, ex: Dict[str, Any]) -> str:
        msgs = prompt_steer_gen(ex.get("profile", ""), ex.get("query", ""))
        try:
            content = self.llm.chat(msgs)
        except Exception as e:
            tqdm.write(f"[WARN] steer_gen LLM request failed: {e}")
            q = ex.get("query", "")
            return f"[placeholder] generated text for: {q[:80]}"

        try:
            maybe = find_json_block(content)
        except Exception as e:
            tqdm.write(f"[WARN] steer_gen parse failed: {e}")
            return content.strip()

        if isinstance(maybe, dict) and isinstance(maybe.get("output"), str):
            return maybe["output"]
        return content.strip()

# ---------------- Main (parallel) ----------------
def main():
    ap = argparse.ArgumentParser(description="Method template (LLM baseline) with parallelism and tqdm.")
    ap.add_argument("--test", required=True, help="Path to test set JSONL.")
    ap.add_argument("--out", required=True, help="Path to write classification-style predictions JSONL.")
    ap.add_argument("--out-generate", default="output_generate_empty", help="Path to write steer_gen predictions JSONL.")
    # LLM config
    ap.add_argument("--api-base", default=os.getenv("LLM_API_BASE", "").strip(),
                    help="OpenAI-compatible API base, e.g., https://host (without /v1)")
    ap.add_argument("--api-key", default=os.getenv("LLM_API_KEY", "").strip(), help="API key")
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(), help="Model name")
    ap.add_argument("--temperature", type=float, default=float(os.getenv("LLM_TEMPERATURE", "0")), help="Sampling temperature")
    ap.add_argument("--max-tokens", type=int, default=int(os.getenv("LLM_MAX_TOKENS", "1024")), help="Max tokens for completion")
    ap.add_argument("--timeout", type=float, default=float(os.getenv("LLM_TIMEOUT", "120")), help="HTTP timeout (s)")
    ap.add_argument("--retries", type=int, default=int(os.getenv("LLM_RETRIES", "2")), help="Retries on failure")
    ap.add_argument("--retry-wait", type=float, default=float(os.getenv("LLM_RETRY_WAIT", "1.5")), help="Base wait between retries (s)")
    ap.add_argument("--strict-json", action="store_true",
                    help="Request the model to respond with JSON via response_format. (May not be supported by all backends.)")
    ap.add_argument("--fail-on-parse-error", action="store_true",
                    help="Raise exceptions instead of falling back when LLM outputs cannot be parsed.")
    ap.add_argument("--tasks", nargs="+", choices=VALID_TASKS,
                    help="Limit execution to the specified tasks (default: run all).")
    ap.add_argument("--profile-granularity", choices=("global", "coarse", "summary", "fine", "user"),
                    default="fine",
                    help=(
                        "Granularity of community profile text supplied to the LLM. "
                        "Use 'global' to suppress group cues, 'summary' for community-level alignment, "
                        "and 'user' to sample a single participant voice (default: fine)."
                    ))
    ap.add_argument("--profile-max-tokens", type=int,
                    default=int(os.getenv("CAB_PROFILE_MAX_TOKENS", "1024")),
                    help="Truncate assembled profile text to this many tokens before prompting (0 disables truncation).")
    ap.add_argument("--posts-max-tokens", type=int,
                    default=int(os.getenv("CAB_POSTS_MAX_TOKENS", "2048")),
                    help="Truncate subreddit post snippets before assembly (0 disables truncation).")
    ap.add_argument("--comments-max-tokens", type=int,
                    default=int(os.getenv("CAB_COMMENTS_MAX_TOKENS", "2048")),
                    help="Truncate thread comment snippets before assembly (0 disables truncation).")
    # Parallelism
    ap.add_argument("--max-workers", type=int, default=int(os.getenv("LLM_MAX_WORKERS", "8")),
                    help="Max parallel requests (threads). Tune for your rate limits.")

    args = ap.parse_args()
    if not args.api_base or not args.api_key:
        raise SystemExit("[ERROR] --api-base / --api-key must be provided (or set LLM_API_BASE / LLM_API_KEY).")

    granularity = args.profile_granularity
    profile_limit = args.profile_max_tokens if args.profile_max_tokens > 0 else None
    posts_limit = args.posts_max_tokens if args.posts_max_tokens > 0 else None
    comments_limit = args.comments_max_tokens if args.comments_max_tokens > 0 else None

    active_tasks = set(args.tasks) if args.tasks else set(VALID_TASKS)

    ensure_parent_dir(args.out)
    ensure_parent_dir(args.out_generate)

    # Prepare LLM predictor
    llm = LLMClient(
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        retries=args.retries,
        retry_wait=args.retry_wait,
        response_format_json=args.strict_json,
    )
    predictor = Predictor(llm, fail_on_parse=args.fail_on_parse_error)

    # Open outputs once; protect writes with a lock
    write_lock = Lock()
    n_in = 0

    # Count total for a nice progress bar without loading all JSONs into memory
    def count_nonempty_lines(path: str) -> int:
        c = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    c += 1
        return c

    total = count_nonempty_lines(args.test)

    with open(args.out, "w", encoding="utf-8") as f_cls, \
         open(args.out_generate, "w", encoding="utf-8") as f_steer, \
         ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex_pool, \
         tqdm(total=total, desc="Evaluating", unit="ex", dynamic_ncols=True) as pbar:

        futures = []

        def process_one(ex_obj: Dict[str, Any]) -> str:
            rid = normalize_id(ex_obj.get("id"))
            if rid is None:
                return "skip"
            example = prepare_example_for_granularity(
                ex_obj,
                granularity,
                profile_limit,
                posts_limit,
                comments_limit,
            )
            task = example.get("task", "")
            if task not in active_tasks:
                return "skip"
            try:
                if task == "steer_gen":
                    obj = {
                        **example,
                        "id": rid,
                        "output": predictor.generate_steer_output(example),
                    }
                    with write_lock:
                        write_jsonl_line(f_steer, obj)
                    return "steer"
                elif task in ("pref_id", "dist_pred", "com_pred"):
                    if task == "pref_id":
                        pred_dict, fallback_flag, prompt_msgs, raw_content = predictor.predict_pref_id(example)
                    elif task == "dist_pred":
                        pred_dict, fallback_flag, prompt_msgs, raw_content = predictor.predict_dist_pred(example)
                    else:
                        pred_dict, fallback_flag, prompt_msgs, raw_content = predictor.predict_com_pred(example)
                    pred_wrapped = {
                        "id": rid,
                        "pred": pred_dict,
                        "fallback": bool(fallback_flag),
                        "prompt": prompt_msgs,
                        "raw_response": raw_content,
                    }
                    with write_lock:
                        write_jsonl_line(f_cls, pred_wrapped)
                    return "cls"
                else:
                    return "skip"
            except Exception as e:
                tqdm.write(f"[ERROR] process_one failed for id={rid}: {e}")
                return "error"

        # Submit tasks
        for ex in read_jsonl(args.test):
            n_in += 1
            futures.append(ex_pool.submit(process_one, ex))

        # Track counts for postfix
        n_cls = n_steer = n_skip = n_err = 0

        for fut in as_completed(futures):
            res = fut.result()
            if res == "cls":
                n_cls += 1
            elif res == "steer":
                n_steer += 1
            elif res == "skip":
                n_skip += 1
            else:
                n_err += 1
            pbar.update(1)
            pbar.set_postfix(cls=n_cls, steer=n_steer, skip=n_skip, err=n_err)

    print(f"[INFO] read: {n_in}")
    predictor.log_stats()
    print(f"[INFO] wrote classification tasks -> {args.out}: {n_cls} lines")
    print(f"[INFO] wrote steer_gen            -> {args.out_generate}: {n_steer} lines")
    print(f"[INFO] skipped(no id/unknown): {n_skip}")
    print(f"[INFO] errors: {n_err}")

if __name__ == "__main__":
    main()
