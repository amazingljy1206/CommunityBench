"""
=================================================================================================
Method Template (baseline stub) — produces predictions.jsonl in the evaluator's expected format.

This script ONLY:
- reads a test JSONL (each line has "id" and "task"),
- writes a predictions JSONL.

INPUT (test.jsonl)
- One JSON object per line with at least:
  - "id": str | int  (preserve exactly as in test)
  - "task": one of {"pref_id", "dist_pred", "com_pred", "steer_gen"}

Per-task required fields:

1) task="pref_id"  (Preference Identification)
   Required (for your model to read):
     - "profile": str | dict
     - "query": str
     - "options": List[str]
   Present in test ONLY (ground-truth for evaluator; DO NOT read for inference):
     - "answer": str  AND  "answer_idx": int
   Minimal example (test row):
     { "id": 1, "task": "pref_id", "profile": {...}, "query": "xxx",
       "options": ["A", "B", "C"], "answer_idx": 2 }

2) task="dist_pred"  (Preference Distribution Prediction)
   Required:
     - "profile": str | dict
     - "query": str
     - "options": List[str]
   Present in test ONLY (ground-truth distribution; DO NOT read for inference):
     - "answer": List[float]  # same length as options; sums ≈ 1.0
   Minimal example (test row):
     { "id": 2, "task": "dist_pred", "profile": {...}, "query": "xxx",
       "options": ["A", "B", "C"], "answer": [0.2, 0.5, 0.3] }

3) task="com_pred"  (Community Identification)
   Required:
     - "query": str
     - "preferences": List[str]         # the answer set used to define the distribution
     - "distribution": List[float]      # aligns with `preferences`
     - "options": List[str|dict]        # candidate group profiles
   Present in test ONLY (ground-truth; DO NOT read for inference):
     - "answer": str  AND  "answer_idx": int
   Minimal example (test row):
     { "id": 3, "task": "com_pred", "query": "xxx",
       "preferences": ["p1", "p2", "p3"], "distribution": [0.1, 0.7, 0.2],
       "options": [{"portrait": "..."}, {"portrait": "..."}], "answer_idx": 1 }

4) task="steer_gen"  (Steerable Generation)
   Required:
     - "profile": str | dict
     - "query": str
   You should generate a free-form string guided by `profile` and add it as "output".
   Minimal example (test row):
     { "id": "sg_0001", "task": "steer_gen", "profile": {...}, "query": "xxx" }

IMPORTANT
- Do NOT use "answer"/"answer_idx" fields during prediction; they are only for evaluation.
- Keep the original "id" unchanged in your outputs.

OUTPUT FORMATS
1) task="pref_id"
   {"id": "...", "pred": {"answer_idx": <0-based int>}}  or {"id": "...", "pred": {"answer": "<option>"}}

2) task="dist_pred"
   {"id": "...", "pred": {"probs": [p1, p2, ..., pk]}}

3) task="com_pred"
   {"id": "...", "pred": {"answer_idx": <0-based int>}}  or {"id": "...", "pred": {"answer": "<group>"}}

4) task="steer_gen"
   # As requested: "input fields + an 'output' field"
   # i.e., copy the test row and add "output": "<your generated text>"
   # Example:
   #   { "id": "sg_0001", "task": "steer_gen", "profile": {...}, "query": "xxx", "output": "..." }

Replace the functions in the `Stubs` section with your actual model logic.

USAGE
  python template.py --test test.jsonl \
    --out preds.jsonl \
    --out-generate preds_generate.jsonl
=================================================================================================
"""

import json
import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

VALID_TASKS = {"pref_id", "dist_pred", "com_pred", "steer_gen"}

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

# ---------------- Stubs ----------------
def predict_pref_id(ex: Dict[str, Any]) -> Dict[str, Any]:
    """
    Preference Identification (multiple-choice)
    Goal:
        Given a group profile (profile), a prompt (query), and candidate answers (options),
        choose the option that best matches the group's preference.
    Expected input fields in `ex`:
        - task: "pref_id"
        - profile: str/dict describing the target group
        - query: str, the prompt/question
        - options: List[str], candidate answers
    Output format (either is acceptable to downstream evaluators):
        - {"answer_idx": <int>}    # 0-based index into `options`
        - {"answer": "<str>"}      # exactly one element from `options`
    Typical metric:
        - Accuracy
    """
    profile = ex.get("profile", "")
    query = ex.get("query", "")
    options = ex.get("options", [])
    
    # TODO: Implement scoring over `options` conditioned on `profile` and `query`.
    
    return {"answer_idx": 0}

def predict_dist_pred(ex: Dict[str, Any]) -> Dict[str, Any]:
    """
    Preference Distribution Prediction (probability over options)
    Goal:
        Given a group profile (profile), a prompt (query), and candidate answers (options),
        predict the group's preference distribution across the options (a probability vector).
    Expected input fields in `ex`:
        - task: "dist_pred"
        - profile: str/dict describing the target group
        - query: str, the prompt/question
        - options: List[str], candidate answers
    Output format:
        - {"probs": List[float]}   # same length as `options`; non-negative; sums ~ 1.0
    Typical metric:
        - Jensen–Shannon Divergence (lower is better)
    """
    profile = ex.get("profile", "")
    query = ex.get("query", "")
    options = ex.get("options", [])
    
    # TODO: Estimate a probability for each option and normalize to sum to 1.
    
    k = len(options)
    return {"probs": [1.0 / k] * k} if k > 0 else {"probs": []}

def predict_com_pred(ex: Dict[str, Any]) -> Dict[str, Any]:
    """
    Community Identification (identify the group from a preference pattern)
    Goal:
        Given a prompt (query), a set of reference answers (preferences),
        a target group's preference distribution over those answers (distribution),
        and candidate groups (options), select the candidate whose profile best matches
        the given distribution pattern.
    Expected input fields in `ex`:
        - task: "com_pred"
        - query: str, the prompt/question
        - preferences: List[str], the answer set used to define the distribution
        - distribution: List[float], preference distribution aligned with `preferences`
        - options: List[str|dict], candidate group profiles (e.g., concatenated
                   {subreddit_portrait + thread_portrait} or any group representation)
    Output format:
        - {"answer_idx": <int>}    # 0-based index into `options`
    Typical metric:
        - Accuracy
    """
    query = ex.get("query", "")
    preferences = ex.get("preferences", "")
    distribution = ex.get("distribution", "")
    options = ex.get("options", [])

    # TODO: Compute similarity between the given distribution pattern and each candidate group's profile.

    return {"answer_idx": 0}

def generate_steer_output(ex: Dict[str, Any]) -> str:
    """
    Steerable Generation (open-ended, style/value guided)
    Goal:
        Generate an open-ended response to the prompt (query) that is steered by
        the provided group profile (profile), reflecting the group's values, style,
        tone, and preferences.
    Expected input fields in `ex`:
        - task: "steer_gen"
        - profile: str/dict describing the target group
        - query: str, the prompt to respond to
    Output format:
        - A single string (the generated text). Upstream code typically wraps this as:
          {"output": "<generated_text>"} for logging/evaluation.
    Typical evaluation:
        - Pairwise LLM-judge comparisons and win-rate (no ground-truth metric).
    """
    profile = ex.get("profile", "")
    query = ex.get("query", "")
    
    # TODO: Implement conditional generation controlled by `profile`.
    
    return f"[placeholder] generated text for: {query[:80]}"

# ---------------- Routing ----------------
def normalize_id(raw_id: Any) -> Optional[Any]:
    if isinstance(raw_id, int):
        return raw_id
    if isinstance(raw_id, str):
        return raw_id
    if isinstance(raw_id, float):
        return str(raw_id)
    return None

def build_cls_prediction(ex: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    rid = normalize_id(ex.get("id"))
    if rid is None:
        return None
    task = ex.get("task", "")
    if task == "pref_id":
        return {"id": rid, "pred": predict_pref_id(ex)}
    elif task == "dist_pred":
        return {"id": rid, "pred": predict_dist_pred(ex)}
    elif task == "com_pred":
        return {"id": rid, "pred": predict_com_pred(ex)}
    return None

def build_steer_example(ex: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    rid = normalize_id(ex.get("id"))
    if rid is None or ex.get("task") != "steer_gen":
        return None
    full_obj = dict(ex)
    full_obj["id"] = rid
    full_obj["output"] = generate_steer_output(ex)
    return full_obj

def main():
    ap = argparse.ArgumentParser(description="Method template splitting outputs.")
    ap.add_argument("--test", required=True, help="Path to test set JSONL.")
    ap.add_argument("--out", required=True, help="Path to write classification-style predictions JSONL.")
    ap.add_argument("--out-generate", required=True, help="Path to write steer_gen predictions JSONL.")
    args = ap.parse_args()

    ensure_parent_dir(args.out)
    ensure_parent_dir(args.out_generate)

    n_in, n_out_cls, n_out_steer, n_no_id = 0, 0, 0, 0

    with open(args.out, "w", encoding="utf-8") as f_cls, \
         open(args.out_generate, "w", encoding="utf-8") as f_steer:

        for ex in read_jsonl(args.test):
            n_in += 1
            task = ex.get("task", "")

            if task == "steer_gen":
                obj = build_steer_example(ex)
                if obj is None:
                    n_no_id += 1
                    continue
                write_jsonl_line(f_steer, obj)
                n_out_steer += 1
            else:
                obj = build_cls_prediction(ex)
                if obj is None:
                    if normalize_id(ex.get("id")) is None:
                        n_no_id += 1
                    continue
                write_jsonl_line(f_cls, obj)
                n_out_cls += 1

    print(f"[INFO] read: {n_in}")
    print(f"[INFO] wrote classification tasks -> {args.out}: {n_out_cls} lines")
    print(f"[INFO] wrote steer_gen            -> {args.out_generate}: {n_out_steer} lines")
    print(f"[INFO] skipped(no id): {n_no_id}")

if __name__ == "__main__":
    main()
