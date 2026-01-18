"""
===============================================================================
Benchmark Evaluation Script

This script evaluates three tasks with ground-truth in the test set:
1) Preference Identification (task="pref_id")      -> Metric: Accuracy
2) Preference Distribution Prediction (task="dist_pred") -> Metrics: 
   - Jensen–Shannon Divergence (lower is better)
   - Kendall’s Tau-b on option order (higher is better; tie-aware)
   - Top-1 Accuracy (argmax match; tie-aware)
3) Community Identification (task="com_pred")      -> Metric: Accuracy

The 4th task "steer_gen" is **NOT** evaluated here (requires LLM-based win-rate).

------------------------------------------------------------------------------
PREDICTION FILE FORMAT (JSONL, one line per prediction):
Each line **must** include a unique "id" that matches the test set.

For the first THREE tasks, use the following per-id "prediction" schema:

1) For task="pref_id":
   - Predict which option is correct.
   - Allowed fields (choose ONE of the following within "pred"):
       a) {"answer": "<the correct option text exactly as in test options>"}
       b) {"answer_idx": <int index of the correct option, 0-based>}
   - Example:
       {"id": "ex_0001", "pred": {"answer": "Option A"}}
       {"id": "ex_0002", "pred": {"answer_idx": 2}}

2) For task="dist_pred":
   - Predict a probability distribution over the given options (same length).
   - Allowed fields within "pred":
       {"probs": [p1, p2, ..., pk]}   # will be normalized if not summing to 1
   - Example:
       {"id": "ex_0101", "pred": {"probs": [0.05, 0.10, 0.85]}}

3) For task="com_pred":
   - Predict the correct group among provided options.
   - Allowed fields (choose ONE of the following within "pred"):
       a) {"answer": "<the group label exactly as in test options>"}
       b) {"answer_idx": <int index of the correct group, 0-based>}
   - Example:
       {"id": "ex_0201", "pred": {"answer": "groupB"}}
       {"id": "ex_0202", "pred": {"answer_idx": 1}}

NOTES:
- Extra fields are ignored.
- Unknown ids in predictions are ignored with a warning.
- Missing predictions are counted as errors for that task.
- For dist_pred, if probs contain negatives or NaNs, they will be sanitized, then renormalized.
- For pref_id/com_pred, if you provide both "answer" and "answer_idx", "answer_idx" takes precedence.

OUTPUT:
- Prints a console summary.
- Optional: write a JSON report via --report.

===============================================================================
"""

import json
import math
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict

# -------------------------
# IO helpers
# -------------------------
def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[WARN] JSON decode error at {path}:{ln}, line skipped.")
    return rows


# -------------------------
# Math helpers
# -------------------------
def _sanitize_probs(xs: List[float]) -> List[float]:
    clean = []
    for x in xs:
        try:
            fx = float(x)
        except (ValueError, TypeError):
            fx = 0.0
        if math.isnan(fx) or math.isinf(fx):
            fx = 0.0
        clean.append(max(0.0, fx))
    s = sum(clean)
    if s <= 0.0:
        # uniform fallback
        n = len(clean)
        return [1.0 / n] * n if n > 0 else []
    return [v / s for v in clean]


def js_divergence(p: List[float], q: List[float], eps: float = 1e-12) -> float:
    """
    Jensen–Shannon divergence with base-2 logarithm.
    Returns value in [0, 1] for discrete distributions.
    """
    # sanitize & normalize
    p = _sanitize_probs(p)
    q = _sanitize_probs(q)
    if len(p) != len(q):
        raise ValueError(f"Length mismatch in JSD: len(p)={len(p)}, len(q)={len(q)}")
    m = [(pi + qi) * 0.5 for pi, qi in zip(p, q)]

    def _kld(a, b):
        s = 0.0
        for ai, bi in zip(a, b):
            ai = max(ai, eps)
            bi = max(bi, eps)
            s += ai * math.log(ai / bi, 2)
        return s

    return 0.5 * _kld(p, m) + 0.5 * _kld(q, m)


# ---- ranking helpers for Kendall's Tau-b & Top-1 -----------------------
def _kendall_tau_b_from_scores(a: List[float], b: List[float]) -> float:
    """
    Kendall's Tau-b between two score lists (tie-aware).
    We compare all unordered pairs (i<j):
      - concordant: (a_i - a_j) and (b_i - b_j) have same sign
      - discordant: signs differ
      - ties_a: a_i == a_j
      - ties_b: b_i == b_j
    tau_b = (C - D) / sqrt((C + D + T_a) * (C + D + T_b)) ; returns 0.0 if denom==0.
    """
    a = _sanitize_probs(a)
    b = _sanitize_probs(b)
    n = len(a)
    if n != len(b):
        raise ValueError(f"Length mismatch in Kendall's tau-b: len(a)={n}, len(b)={len(b)}")
    if n < 2:
        return 0.0

    C = D = T_a = T_b = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            da = a[i] - a[j]
            db = b[i] - b[j]
            if da == 0 and db == 0:
                # tied in both -> neither concordant nor discordant; counts toward both tie sets
                T_a += 1
                T_b += 1
            elif da == 0:
                T_a += 1
            elif db == 0:
                T_b += 1
            else:
                # signs
                if (da > 0 and db > 0) or (da < 0 and db < 0):
                    C += 1
                else:
                    D += 1
    denom = math.sqrt((C + D + T_a) * (C + D + T_b))
    return (C - D) / denom if denom > 0 else 0.0


def _top1_hit(gold: List[float], pred: List[float]) -> bool:
    """
    Argmax match with ties: correct only if the set of gold-argmax indices
    is exactly equal to the set of pred-argmax indices.
    """
    g = _sanitize_probs(gold)
    p = _sanitize_probs(pred)
    if len(g) == 0 or len(g) != len(p):
        return False
    gmax = max(g)
    pmax = max(p)
    g_argmax = {i for i, v in enumerate(g) if v == gmax}
    p_argmax = {i for i, v in enumerate(p) if v == pmax}
    return g_argmax == p_argmax


def _top1_hit_any(gold: List[float], pred: List[float]) -> bool:
    """
    Lenient argmax match: correct if the predicted argmax set intersects the gold argmax set.
    """
    g = _sanitize_probs(gold)
    p = _sanitize_probs(pred)
    if len(g) == 0 or len(g) != len(p):
        return False
    gmax = max(g)
    pmax = max(p)
    g_argmax = {i for i, v in enumerate(g) if v == gmax}
    p_argmax = {i for i, v in enumerate(p) if v == pmax}
    return len(g_argmax & p_argmax) > 0

# -------------------------
# Prediction extraction
# -------------------------
def _pred_idx_or_text(pred_obj: Dict[str, Any]) -> Tuple[Optional[int], Optional[str]]:
    """
    For classification tasks (pref_id, com_pred), return (idx, text).
    Priority: answer_idx > answer
    """
    idx = pred_obj.get("answer_idx", None)
    if isinstance(idx, int):
        return idx, None
    text = pred_obj.get("answer", None)
    if isinstance(text, str):
        return None, text
    return None, None


def _match_idx_from_text(options: List[Any], text: str) -> Optional[int]:
    # strict string match among options
    try:
        return options.index(text)
    except ValueError:
        return None


# -------------------------
# Per-task evaluation
# -------------------------
def eval_pref_id(gold: Dict[str, Any], pred: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Returns (correct, message)
    """
    options = gold.get("options", [])
    gold_idx = gold.get("answer_idx", None)
    gold_ans = gold.get("answer", None)
    if gold_idx is None and gold_ans is not None:
        # if only text is provided in gold, resolve index
        try:
            gold_idx = options.index(gold_ans)
        except ValueError:
            return False, "Gold answer not found in options."

    pidx, ptxt = _pred_idx_or_text(pred.get("pred", {}))
    if pidx is None and ptxt is None:
        return False, "Prediction must provide 'answer_idx' or 'answer'."

    if pidx is None and ptxt is not None:
        pidx = _match_idx_from_text(options, ptxt)
        if pidx is None:
            return False, "Prediction 'answer' not found in options."

    if not isinstance(pidx, int) or pidx < 0 or pidx >= len(options):
        return False, "Predicted index out of range."

    correct = (pidx == gold_idx)
    return correct, ""


def eval_com_pred(gold: Dict[str, Any], pred: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Returns (correct, message)
    """
    options = gold.get("options", [])
    gold_idx = gold.get("answer_idx", None)
    gold_ans = gold.get("answer", None)
    if gold_idx is None and gold_ans is not None:
        try:
            gold_idx = options.index(gold_ans)
        except ValueError:
            return False, "Gold answer not found in options."

    pidx, ptxt = _pred_idx_or_text(pred.get("pred", {}))
    if pidx is None and ptxt is None:
        return False, "Prediction must provide 'answer_idx' or 'answer'."

    if pidx is None and ptxt is not None:
        pidx = _match_idx_from_text(options, ptxt)
        if pidx is None:
            return False, "Prediction 'answer' not found in options."

    if not isinstance(pidx, int) or pidx < 0 or pidx >= len(options):
        return False, "Predicted index out of range."

    correct = (pidx == gold_idx)
    return correct, ""


def eval_dist_pred(gold: Dict[str, Any], pred: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[Dict[str, Optional[bool]]], str]:
    """
    Returns (jsd, tau_b, top1_info, message).
    - jsd: Jensen–Shannon divergence (lower is better)
    - tau_b: Kendall's Tau-b on option order (higher is better; tie-aware)
    - top1_info: dict with 'exact' and 'any' booleans (or None) for strict / lenient argmax match
    """
    gold_probs = gold.get("answer", None)
    options = gold.get("options", None) or gold.get("preferences", None)
    if not isinstance(gold_probs, list):
        return None, None, None, "Gold distribution 'answer' must be a list."
    if options is not None and len(options) != len(gold_probs):
        return None, None, None, "Gold distribution length does not match options."

    pobj = pred.get("pred", {})
    probs = pobj.get("probs", None) or pobj.get("distribution", None)
    if not isinstance(probs, list):
        return None, None, None, "Prediction must provide 'probs' list."
    if len(probs) != len(gold_probs):
        return None, None, None, "Pred distribution length mismatch."

    try:
        jsd = js_divergence(gold_probs, probs)
        tau_b = _kendall_tau_b_from_scores(gold_probs, probs)
        top1_exact = _top1_hit(gold_probs, probs)
        top1_any = _top1_hit_any(gold_probs, probs)
    except ValueError as e:
        return None, None, None, f"JSD/Tau error: {e}"
    return jsd, tau_b, {"exact": top1_exact, "any": top1_any}, ""


# -------------------------
# Main evaluation flow
# -------------------------
def main():
    ap = argparse.ArgumentParser(description="Evaluate benchmark predictions.")
    ap.add_argument("--gold", required=True, help="Path to test set JSONL.")
    ap.add_argument("--pred", required=True, help="Path to prediction JSONL.")
    ap.add_argument("--report", default=None, help="Optional path to write a JSON report.")
    args = ap.parse_args()

    gold_rows = read_jsonl(args.gold)
    pred_rows = read_jsonl(args.pred)

    gold_by_id: Dict[str, Dict[str, Any]] = {}
    for r in gold_rows:
        rid = r.get("id", None)
        if rid is None:
            print(f"[WARN] A row without 'id' is skipped.")
            continue
        rid = str(rid)
        if not isinstance(rid, str):
            print(f"[WARN] A gold row without valid string 'id' is skipped.")
            continue
        if rid in gold_by_id:
            print(f"[WARN] Duplicate gold id={rid}, keeping the first occurrence.")
            continue
        gold_by_id[rid] = r

    # predictions may have duplicates; keep the last one to reflect "latest"
    pred_by_id: Dict[str, Dict[str, Any]] = {}
    for r in pred_rows:
        rid = r.get("id", None)
        if rid is None:
            print(f"[WARN] A row without 'id' is skipped.")
            continue
        rid = str(rid)
        if not isinstance(rid, str):
            print(f"[WARN] A prediction row without valid string 'id' is skipped.")
            continue
        pred_by_id[rid] = r

    # bookkeeping
    counts = defaultdict(int)
    correct = defaultdict(int)
    jsd_list: List[float] = []
    tau_list: List[float] = []
    top1_hits_exact = 0
    top1_total_exact = 0
    top1_hits_any = 0
    top1_total_any = 0
    jsd_ids: List[str] = []

    missing_pred_ids = []
    extra_pred_ids = []

    # evaluate only ids that appear in gold; warn about extras
    gold_ids = set(gold_by_id.keys())
    pred_ids = set(pred_by_id.keys())
    extras = sorted(list(pred_ids - gold_ids))
    if extras:
        print(f"[WARN] {len(extras)} predictions with unknown id will be ignored (showing up to 5): {extras[:5]}")
        extra_pred_ids = extras

    invalid_details: List[Dict[str, Any]] = []

    for rid, gold in gold_by_id.items():
        task = gold.get("task", "")
        if rid not in pred_by_id:
            # missing prediction
            if task in ("pref_id", "dist_pred", "com_pred"):
                counts[task] += 1
                missing_pred_ids.append(rid)
            continue

        pred = pred_by_id[rid]

        if task == "pref_id":
            counts[task] += 1
            ok, msg = eval_pref_id(gold, pred)
            if ok:
                correct[task] += 1
            elif msg:
                invalid_details.append({"id": rid, "task": task, "error": msg})

        elif task == "dist_pred":
            counts[task] += 1
            jsd, tau_b, top1_info, msg = eval_dist_pred(gold, pred)
            if jsd is None:
                invalid_details.append({"id": rid, "task": task, "error": msg})
            else:
                jsd_list.append(jsd)
                jsd_ids.append(rid)
                if tau_b is not None:
                    tau_list.append(tau_b)
                if isinstance(top1_info, dict):
                    top1_exact = top1_info.get("exact")
                    top1_any = top1_info.get("any")
                else:
                    top1_exact = top1_info
                    top1_any = top1_info
                if isinstance(top1_exact, bool):
                    top1_total_exact += 1
                    if top1_exact:
                        top1_hits_exact += 1
                if isinstance(top1_any, bool):
                    top1_total_any += 1
                    if top1_any:
                        top1_hits_any += 1

        elif task == "com_pred":
            counts[task] += 1
            ok, msg = eval_com_pred(gold, pred)
            if ok:
                correct[task] += 1
            elif msg:
                invalid_details.append({"id": rid, "task": task, "error": msg})

        elif task == "steer_gen":
            # Not evaluated here
            pass

        else:
            # Unknown task types are ignored but noted
            counts["__unknown__"] += 1
            invalid_details.append({"id": rid, "task": task, "error": "Unknown task type"})

    # metrics
    def safe_acc(t: str) -> Optional[float]:
        n = counts.get(t, 0)
        return (correct.get(t, 0) / n) if n > 0 else None

    acc_pref = safe_acc("pref_id")
    acc_com = safe_acc("com_pred")
    avg_jsd = (sum(jsd_list) / len(jsd_list)) if jsd_list else None
    avg_tau = (sum(tau_list) / len(tau_list)) if tau_list else None
    top1_acc_exact = (top1_hits_exact / top1_total_exact) if top1_total_exact > 0 else None
    top1_acc_any = (top1_hits_any / top1_total_any) if top1_total_any > 0 else None

    # summary
    summary = {
        "counts": {
            "pref_id": counts.get("pref_id", 0),
            "dist_pred": counts.get("dist_pred", 0),
            "com_pred": counts.get("com_pred", 0),
            "steer_gen_skipped": counts.get("steer_gen", 0),
            "unknown_task": counts.get("__unknown__", 0),
        },
        "metrics": {
            "pref_id_acc": acc_pref,
            "dist_pred_jsd_mean": avg_jsd,
            "dist_pred_kendall_tau_b_mean": avg_tau,
            "dist_pred_top1_acc_exact": top1_acc_exact,
            "dist_pred_top1_acc_any": top1_acc_any,
            "com_pred_acc": acc_com,
        },
        "problems": {
            "missing_predictions": missing_pred_ids,
            "extra_predictions": extra_pred_ids,
            "invalid_items": invalid_details[:200],  # cap to avoid huge stdout
        },
    }

    # print console summary
    print("\n=== Evaluation Summary ===")
    print(f"pref_id:   n={counts.get('pref_id',0)}  acc={None if acc_pref is None else round(acc_pref,4)}")
    print(
        "dist_pred: n={}  mean_jsd={}  mean_tau_b={}  top1_exact={}  top1_any={}  (lower JSD is better; higher Tau/Top-1 is better)".format(
            counts.get('dist_pred',0),
            None if avg_jsd is None else round(avg_jsd,6),
            None if avg_tau is None else round(avg_tau,6),
            None if top1_acc_exact is None else round(top1_acc_exact,4),
            None if top1_acc_any is None else round(top1_acc_any,4),
        )
    )
    print(f"com_pred:  n={counts.get('com_pred',0)}  acc={None if acc_com is None else round(acc_com,4)}")
    if counts.get("__unknown__", 0) > 0:
        print(f"[NOTE] Unknown task rows encountered: {counts['__unknown__']} (ignored).")
    if missing_pred_ids:
        print(f"[WARN] Missing predictions for {len(missing_pred_ids)} ids (first 5): {missing_pred_ids[:5]}")
    if extra_pred_ids:
        print(f"[WARN] Extra predictions (no matching gold) for {len(extra_pred_ids)} ids (first 5): {extra_pred_ids[:5]}")
    if invalid_details:
        print(f"[WARN] Invalid prediction items: {len(invalid_details)} (first 3 shown)")
        for d in invalid_details[:3]:
            print(f"  - id={d['id']} task={d['task']} error={d['error']}")

    # optional report file
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\nReport written to: {args.report}")


if __name__ == "__main__":
    main()
