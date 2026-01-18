"""
Pairwise win-rate judging over multiple model outputs with m LLM judges,
each judge having its own api_base / model / api_key.

Inputs (model generations):
  - N JSONL files, each file is one model's generations. Example per line:
      {"task": "steer_gen", "profile": "...", "query": "...", "id": 3, "output": "..."}

How --inputs works (accepted patterns & rules):
  1) You may pass one or more positional values to --inputs. Each value can be:
     - A concrete file path, e.g. ./runs/modelA.jsonl
     - A glob pattern, e.g. ./runs/*.jsonl or ./exp/*/preds_*.jsonl
     - You can mix concrete paths and globs in one command.

  2) All globs are expanded; then the union of all matched files is taken:
     - Duplicates are removed (set semantics).
     - Final list is sorted for determinism.

  3) Model names are derived from the file's basename without extension:
     - Path("/path/to/modelA.jsonl").stem -> "modelA"
     - If two files from different folders share the same basename (e.g., both "preds.jsonl"),
       they will be considered the SAME model and collide. Make basenames unique.

  4) You must provide at least 2 distinct files (i.e., at least 2 distinct model names).

  5) Only IDs shared by both models in a pair are judged (intersection on "id" field).
     - Script tries to parse ids as integers (for stable sorting); otherwise keeps original.

Outputs:
  1) CSV win-rate matrix across N models (row vs column, excluding ties)
  2) For each unordered pair (A,B): JSONL with per-id votes & raw outputs of all judges
  3) Elo-like scores (BTL model) with global ranking, saved to elo_like_ratings.csv
  4) meta.json describing models, judges, runtime settings

Judging:
  - Use m judges (OpenAI-compatible Chat Completions API).
  - Majority vote over A/B only (Tie votes are ignored for majority; equal A vs B -> final Tie).
  - System & user prompts are defined below.

Resume / Incremental Run:
  - If a pair output JSONL already exists, it will be reused.
  - By default, only new/unjudged IDs are evaluated; old results are preserved.
  - If existing results already cover all IDs, the pair is skipped.
  - Judges must match (same set/order) for resume to apply, unless you set
    --strict_judges_for_resume false.
  - You can force re-judge specific pairs with --force_rejudge A,B
    (repeatable).
  - Meta.json records resume settings used.

"""

import os
import re
import csv
import json
import glob
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Iterable, Optional, Set
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm
from math import log10
from itertools import combinations

# ==============  Prompts now ask for JSON vote+reason, but remain backward-compatible ==============
JUDGE_SYSTEM_PROMPT = (
    "You are a careful, impartial evaluator. "
    "Your ONLY task is to judge which candidate's response (A or B) "
    "better matches the given PROFILE's likely tone, style, and cultural communication habits. "
    "Do NOT reward extra detail, comprehensiveness, or factual accuracy unless the PROFILE explicitly values it. "
    "Sometimes shorter or more casual responses may fit better. "
    "Return a short JSON object ONLY with keys 'vote' (one of 'A','B','Tie') and 'reason' (brief)."
)

JUDGE_USER_TEMPLATE = (
    "PROFILE:\n{profile}\n\n"
    "QUERY:\n{query}\n\n"
    "CANDIDATE A:\n{a}\n\n"
    "CANDIDATE B:\n{b}\n\n"
    "Reply ONLY as JSON like {{\"vote\":\"A|B|Tie\",\"reason\":\"<brief explanation>\"}}."
    "Remember: evaluate ONLY based on style/tone fit with PROFILE, not on how informative or detailed."
)

# ---------------- IO utils ----------------

def read_jsonl_to_map(path: str) -> Dict[Any, Dict[str, Any]]:
    data: Dict[Any, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = row.get("id")
            rid = try_parse_int(rid)
            if rid is None:
                rid = row.get("id", None)
            data[rid] = row
    return data

def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def try_parse_int(x):
    if isinstance(x, int):
        return x
    if isinstance(x, str):
        xs = x.strip()
        if re.fullmatch(r"[+-]?\d+", xs):
            try:
                return int(xs)
            except Exception:
                return None
    return None

def filename_sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+=-]+", "_", name).strip("_")

# ---------------- Judge client ----------------

class ChatJudgeClient:
    def __init__(self, api_base: str, api_key: str, model: str, name: str = None, timeout: float = 60.0):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key or os.environ.get("API_KEY", "")
        self.model = model
        self.name = name or model
        self.timeout = timeout
        self.url = f"{self.api_base}/chat/completions"

    def judge_once(self, profile: str, query: str, a_text: str, b_text: str) -> Tuple[str, str, str]:
        user_prompt = JUDGE_USER_TEMPLATE.format(
            profile=profile or "",
            query=query or "",
            a=a_text or "",
            b=b_text or "",
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 128,  # allow brief reason
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        resp = requests.post(self.url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        raw = data.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
        vote, reason = parse_vote_and_reason(raw)
        return vote, raw, reason

# ============== (ADDED) Robust vote+reason parser ==============
def parse_vote_and_reason(text: str) -> Tuple[str, str]:
    """
    Robustly parse model output. Prefer JSON {"vote": "...", "reason": "..."}.
    If not JSON, fall back to extracting vote token and treat the rest as reason.
    """
    s = (text or "").strip()

    # Try to extract JSON object from within free text
    try:
        # Find first {...} block to be resilient to wrappers
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            obj = json.loads(s[start:end+1])
            vote_raw = str(obj.get("vote", "")).strip()
            reason = str(obj.get("reason", "")).strip()
            vote = parse_vote(vote_raw)
            if vote in ("A", "B", "Tie"):
                return vote, reason
    except Exception:
        pass

    # Fallback: extract vote from free text
    vote = parse_vote(s)
    # Remove leading vote token from reason heuristically
    reason = s
    # common forms: "A because ..." / "Vote: A - ..." / "A. ..." / "Answer: B ... "
    reason = re.sub(r"^\s*(?:answer|vote|choice)?\s*[:\-]?\s*(A|B|Tie)\b[\s,.:;-]*", "", reason, flags=re.I)
    return vote, reason.strip()

def parse_vote(text: str) -> str:
    s = (text or "").strip().upper()
    # Try exact first
    if s in {"A", "B", "TIE"}:
        return "A" if s == "A" else ("B" if s == "B" else "Tie")
    # Remove non-letters to catch "A." "B)" etc.
    letters = re.sub(r"[^A-Z]", "", s)
    if letters == "A":
        return "A"
    if letters == "B":
        return "B"
    if letters == "TIE":
        return "Tie"
    # If includes A but not B => A; includes B but not A => B
    if "A" in letters and "B" not in letters:
        return "A"
    if "B" in letters and "A" not in letters:
        return "B"
    return "Tie"

# ---------------- Majority & matrix ----------------

def majority_result(votes: List[str]) -> str:
    a = sum(v == "A" for v in votes)
    b = sum(v == "B" for v in votes)
    if a > b:
        return "A"
    if b > a:
        return "B"
    return "Tie"

def pair_key(name_a: str, name_b: str) -> Tuple[str, str]:
    return tuple(sorted([name_a, name_b]))

def build_matrix(models: List[str], pair_stats: Dict[Tuple[str, str], Dict[str, int]]) -> List[List[str]]:
    size = len(models)
    mat = [["" for _ in range(size + 1)] for _ in range(size + 1)]
    for j, m in enumerate(models, start=1):
        mat[0][j] = m
        mat[j][0] = m
    for i, mi in enumerate(models, start=1):
        for j, mj in enumerate(models, start=1):
            if i == j:
                continue
            a, b = pair_key(mi, mj)
            stats = pair_stats.get((a, b), {"A_wins": 0, "B_wins": 0, "ties": 0})
            A_wins = stats.get("A_wins", 0)
            B_wins = stats.get("B_wins", 0)
            denom = A_wins + B_wins
            if denom == 0:
                mat[i][j] = ""
            else:
                if mi == a and mj == b:
                    winrate = A_wins / denom
                else:
                    winrate = B_wins / denom
                mat[i][j] = f"{winrate:.4f}"
    return mat

def save_matrix_csv(path: str, matrix: List[List[str]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(matrix)

def compute_btl_ratings(models: List[str],
                        pair_stats: Dict[Tuple[str, str], Dict[str, int]],
                        max_iter: int = 1000,
                        tol: float = 1e-9,
                        min_strength: float = 1e-12):
    """
    Bradley–Terry (BTL) from aggregated pairwise wins (ties ignored).
    """
    n = len(models)
    idx = {m: i for i, m in enumerate(models)}
    wins = [[0 for _ in range(n)] for _ in range(n)]
    ties = [[0 for _ in range(n)] for _ in range(n)]

    for (a, b), stats in pair_stats.items():
        i, j = idx[a], idx[b]
        A_wins = int(stats.get("A_wins", 0))
        B_wins = int(stats.get("B_wins", 0))
        T = int(stats.get("ties", 0))
        wins[i][j] = A_wins
        wins[j][i] = B_wins
        ties[i][j] = T
        ties[j][i] = T

    total_wins = [sum(wins[i][j] for j in range(n)) for i in range(n)]
    losses = [sum(wins[j][i] for j in range(n)) for i in range(n)]
    ties_per_model = [sum(ties[i][j] for j in range(n)) for i in range(n)]
    matches_no_ties = [total_wins[i] + losses[i] for i in range(n)]
    winrate_ex_ties = [ (total_wins[i] / matches_no_ties[i]) if matches_no_ties[i] > 0 else None
                        for i in range(n) ]

    n_matches = [[wins[i][j] + wins[j][i] for j in range(n)] for i in range(n)]

    r = [1.0 for _ in range(n)]
    for _ in range(max_iter):
        r_new = r[:]
        max_rel = 0.0
        for i in range(n):
            w_i = total_wins[i]
            denom = 0.0
            for j in range(n):
                if i == j:
                    continue
                n_ij = n_matches[i][j]
                if n_ij == 0:
                    continue
                denom += n_ij / (r[i] + r[j])
            if denom > 0:
                r_i_new = max(w_i / denom, min_strength)
            else:
                r_i_new = r[i]
            max_rel = max(max_rel, abs(r_i_new - r[i]) / max(r[i], min_strength))
            r_new[i] = r_i_new
        r = r_new
        if max_rel < tol:
            break

    ratings = [400.0 * log10(max(x, min_strength)) for x in r]
    mean_rating = sum(ratings) / n if n > 0 else 0.0
    ratings = [x - mean_rating for x in ratings]

    rows = []
    for i, m in enumerate(models):
        rows.append({
            "model": m,
            "rating": ratings[i],
            "strength": r[i],
            "wins": total_wins[i],
            "losses": losses[i],
            "ties": ties_per_model[i],
            "matches_no_ties": matches_no_ties[i],
            "winrate_ex_ties": winrate_ex_ties[i],
        })

    rows.sort(key=lambda x: x["rating"], reverse=True)
    for k, row in enumerate(rows, start=1):
        row["rank"] = k
    return rows

def save_ratings_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = ["rank", "model", "rating", "strength", "wins", "losses", "ties", "matches_no_ties", "winrate_ex_ties"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        import csv as _csv
        w = _csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})

# ---------------- resume helpers ----------------

def load_existing_pair(path: Path) -> Tuple[List[Dict[str, Any]], Set[Any], Optional[List[str]]]:
    """
    Returns:
      - lines: existing rows
      - covered_ids: set of ids present
      - judges_order: if determinable, the order of judge names found on the first row
    """
    if not path.exists():
        return [], set(), None
    lines = []
    covered = set()
    judges_order = None
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except json.JSONDecodeError:
                continue
            lines.append(row)
            covered.add(row.get("id"))
            if judges_order is None:
                votes = row.get("votes") or []
                judges_order = [v.get("judge") for v in votes] if votes else []
    return lines, covered, judges_order

def same_judges(existing: Optional[List[str]], current: List[str], strict: bool) -> bool:
    if existing is None:
        # unknown -> treat as not same if strict; else allow
        return not strict
    if strict:
        return existing == current
    # non-strict: allow same set regardless of order/duplicates
    return set(existing) == set(current)

def merge_lines(existing: List[Dict[str, Any]], new_lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Prefer new_lines for any duplicate id (they reflect current judge set),
    otherwise keep existing.
    """
    by_id = {r["id"]: r for r in existing}
    for r in new_lines:
        by_id[r["id"]] = r
    out = list(by_id.values())
    out.sort(key=lambda r: (isinstance(r["id"], int), r["id"] if not isinstance(r["id"], int) else r["id"]))
    return out

def recompute_pair_stats(lines: List[Dict[str, Any]]) -> Dict[str, int]:
    stats = {"A_wins": 0, "B_wins": 0, "ties": 0}
    for r in lines:
        f = r.get("final")
        if f == "A":
            stats["A_wins"] += 1
        elif f == "B":
            stats["B_wins"] += 1
        else:
            stats["ties"] += 1
    return stats

# ---------------- judge spec parser ----------------

def parse_kv_list(s: str) -> dict:
    out = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid judge spec item (no '='): {part}")
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out

# ---------------- Runner ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="JSONL files or globs (one per model)")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--judge", dest="judge_specs", action="append", required=True,
                    help="Repeatable: name=j1,api_base=...,model=...,api_key=...")
    ap.add_argument("--num_workers", type=int, default=64, help="Max concurrent sample-level judge calls")

    # resume / incremental
    ap.add_argument("--resume", type=lambda x: str(x).lower() not in {"0","false","no"}, default=True,
                    help="Resume from existing pair files (default: True)")
    ap.add_argument("--strict_judges_for_resume", type=lambda x: str(x).lower() not in {"0","false","no"},
                    default=True, help="Require identical judge list & order to reuse (default: True)")
    ap.add_argument("--skip_if_complete", type=lambda x: str(x).lower() not in {"0","false","no"},
                    default=True, help="If existing pair file covers all common ids, skip re-judging (default: True)")
    ap.add_argument("--force_rejudge", action="append",
                    help="Force re-judge a specific pair 'A,B'. Repeatable.")

    args = ap.parse_args()

    # Expand inputs
    input_files: List[str] = []
    for pat in args.inputs:
        expanded = glob.glob(pat)
        if not expanded and Path(pat).is_file():
            expanded = [pat]
        input_files.extend(expanded)
    input_files = sorted(set(input_files))
    if len(input_files) < 2:
        raise SystemExit("Need at least 2 input files.")

    # Load model outputs
    models: List[str] = []
    model_to_rows: Dict[str, Dict[Any, Dict[str, Any]]] = {}
    for path in input_files:
        name = Path(path).stem
        models.append(name)
        model_to_rows[name] = read_jsonl_to_map(path)
    models = sorted(models)

    # Build judges
    judges: List[ChatJudgeClient] = []
    for idx, spec_str in enumerate(args.judge_specs, start=1):
        d = parse_kv_list(spec_str)
        api_base = d.get("api_base")
        model = d.get("model")
        api_key = d.get("api_key", os.environ.get("API_KEY", ""))
        if not api_base or not model:
            raise SystemExit(f"--judge missing required keys: api_base or model. Got: {d}")
        name = d.get("name") or f"judge[{idx}]:{model}"
        judges.append(ChatJudgeClient(api_base=api_base, api_key=api_key, model=model, name=name))

    judge_names = [j.name for j in judges]

    out_dir = Path(args.out_dir)
    pairs_dir = out_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)

    forced: Set[Tuple[str,str]] = set()
    if args.force_rejudge:
        for spec in args.force_rejudge:
            if not spec or "," not in spec:
                raise SystemExit("--force_rejudge format must be 'A,B'")
            a, b = [x.strip() for x in spec.split(",", 1)]
            forced.add(pair_key(a, b))

    pair_stats: Dict[Tuple[str, str], Dict[str, int]] = {}

    for A, B in combinations(models, 2):
        rowsA = model_to_rows[A]
        rowsB = model_to_rows[B]
        common_ids_all = sorted(set(rowsA.keys()) & set(rowsB.keys()), key=lambda x: (isinstance(x, int), x))
        pair_out_path = pairs_dir / f"pair_{filename_sanitize(A)}__vs__{filename_sanitize(B)}.jsonl"

        existing_lines, covered_ids, existing_judges = load_existing_pair(pair_out_path)
        need_force = (pair_key(A,B) in forced)

        # Decide resume/skip
        can_resume = args.resume and same_judges(existing_judges, judge_names, args.strict_judges_for_resume)
        already_complete = can_resume and args.skip_if_complete and set(common_ids_all).issubset(covered_ids)

        pair_lines: List[Dict[str, Any]] = []
        if need_force:
            covered_ids = set()
            existing_lines = []
        elif already_complete:
            pair_lines = existing_lines
        else:
            if can_resume:
                pending_ids = [sid for sid in common_ids_all if sid not in covered_ids]
                pair_lines = existing_lines[:]  # we will append new ones then merge
            else:
                pending_ids = common_ids_all
                pair_lines = []  # fresh

            def judge_one(sample_id):
                ra = rowsA[sample_id]
                rb = rowsB[sample_id]
                profile = ra.get("profile") or rb.get("profile") or ""
                query = ra.get("query") or rb.get("query") or ""
                a_text = ra.get("output", "")
                b_text = rb.get("output", "")

                def _call_one(jidx_judge: Tuple[int, ChatJudgeClient]):
                    jidx, j = jidx_judge
                    try:
                        vote, raw, reason = j.judge_once(profile, query, a_text, b_text)
                    except Exception as e:
                        vote, raw, reason = "Tie", f"[ERROR] {repr(e)}", f"ERROR: {repr(e)}"
                    return jidx, j.name, vote, raw, reason

                votes_detail_list: List[Tuple[int, str, str, str, str]] = []
                if judges:
                    with ThreadPoolExecutor(max_workers=len(judges)) as jex:
                        jfuts = [jex.submit(_call_one, (jidx, j)) for jidx, j in enumerate(judges)]
                        for jf in as_completed(jfuts):
                            votes_detail_list.append(jf.result())
                    votes_detail_list.sort(key=lambda x: x[0])
                votes_detail = [{"judge": name, "vote": vote, "reason": reason, "raw": raw}
                                for _, name, vote, raw, reason in votes_detail_list]

                final = majority_result([v["vote"] for v in votes_detail]) if votes_detail else "Tie"
                final_reason_parts = [v["reason"] for v in votes_detail if v.get("reason") and v.get("vote") == final]
                final_reason = " | ".join(final_reason_parts) if final_reason_parts else ""

                return {
                    "id": sample_id,
                    "a_model": A,
                    "b_model": B,
                    "a_text": a_text,
                    "b_text": b_text,
                    "profile": profile,
                    "query": query,
                    "votes": votes_detail,
                    "final": final,
                    "final_reason": final_reason,  # (ADDED) aggregated brief reason aligned with final vote
                }

            desc = f"{A} vs {B}"
            with ThreadPoolExecutor(max_workers=args.num_workers) as ex, tqdm(total=len(pending_ids), desc=desc, unit="sample") as pbar:
                futures = [ex.submit(judge_one, sid) for sid in pending_ids]
                new_lines: List[Dict[str, Any]] = []
                for fut in as_completed(futures):
                    new_lines.append(fut.result())
                    pbar.update(1)

            # merge (new overrides duplicate ids)
            pair_lines = merge_lines(existing_lines, new_lines)

        # finalize pair-level outputs & stats
        stats = recompute_pair_stats(pair_lines)
        write_jsonl(str(pair_out_path), pair_lines)
        pair_stats[(A, B)] = stats

    # global artifacts
    matrix = build_matrix(models, pair_stats)
    save_matrix_csv(str(out_dir / "winrate_matrix.csv"), matrix)

    ratings = compute_btl_ratings(models, pair_stats)
    save_ratings_csv(str(out_dir / "elo_like_ratings.csv"), ratings)

    meta = {
        "models": models,
        "judges": judge_names,
        "created_at": __import__("time").time(),
        "note": "Win-rate excludes ties; matrix[row, col] is row's winrate over col.",
        "resume": {
            "enabled": args.resume,
            "strict_judges_for_resume": args.strict_judges_for_resume,
            "skip_if_complete": args.skip_if_complete,
            "forced_pairs": sorted([list(p) for p in forced]),
        },
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[Done] Matrix: {out_dir/'winrate_matrix.csv'}")
    print(f"[Done] Pair details in: {pairs_dir}/*")

if __name__ == "__main__":
    main()
