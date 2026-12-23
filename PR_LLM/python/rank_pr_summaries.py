#!/usr/bin/env python3
"""rank_pr_summaries.py

Rubric-based LLM ranking of PR summaries across 5 quality criteria.

Ranks the original PR description model (TOOL) and every LLM against the human
gold description on 5 criteria:

  1. Accuracy          - Does the description correctly represent the changes?
  2. Adequacy          - Does the description cover the main aspects of the change?
  3. Conciseness       - Is the description brief while still conveying essential information?
  4. Context Awareness - Does the description reflect relevant PR context (commits, rationale)?
  5. Clarity           - Is the description easy for reviewers to understand?

Approach (version 3, 2026-11-22):
  - Presentation order is balanced, as in SUMSLICE_LLM's
    rank_sumslice_summaries.py: for each PR and criterion the five summaries are
    shown in a seeded random order and then in its exact reverse
    (``--orders 2``), so every system occupies mirrored slots and the points are
    averaged over the two presentations.
  - The judge is asked for a placement list -- the best summary's number first
    and the worst last -- the same answer format DPS_LLM's prompts request.
    Slot numbers are mapped back to systems through the presentation order.
  - Every reply is stored raw, together with the slot each system occupied,
    so the parse and any residual position bias can be audited afterwards.
  - Points awarded per presentation: 1st = n points ... last = 1 point. An
    item's score for a criterion is the mean over its presentations; only items
    whose presentations all succeeded are aggregated (``complete`` pairs), so
    that every system is scored over mirrored positions.

History. Version 2 presented the candidates in a fixed order (TOOL first,
then GPT, Qwen, Claude, Mistral) and read the reply as the rank of each slot in
turn. Its prompt did not say which of the two readings was meant and its raw
replies were not kept. Its outputs are archived as
output/rubric_eval_checkpoint_fixed_order.json and
evaluation-results/ranking_*_fixed_order.jsonl for the Discussion.

Outputs:
  PR_LLM/output/judge_checkpoint.json              one entry per PR x criterion x presentation
  PR_LLM/evaluation-results/judge_rankings_long.csv  one row per entry x system (slot, rank, points)
  PR_LLM/evaluation-results/judge_position_bias.csv  share of first places per slot
  PR_LLM/evaluation-results/ranking_detail.jsonl     mean points per PR, criterion and system
  PR_LLM/evaluation-results/ranking_summary.jsonl    per-system averages
  PR_LLM/output/results.json                         "rubric_evaluation" per system + meta

Run after evaluate_pr_summaries.py has produced results.json.

Usage:
    python rank_pr_summaries.py [SYSTEM ...] [--limit N] [--seed S] [--orders K]
                                [--retries R] [--fresh] [--aggregate-only]

:author: Najam Nazar
:version: 3.0.0
:date: 2026-11-22
:license: MIT
"""

from __future__ import annotations

__author__ = "Najam Nazar"
__version__ = "3.0.0"
__date__ = "2026-11-22"
__license__ = "MIT"

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pr_corpus
from pr_corpus import (
    DISPLAY_NAMES,
    OUTPUT_DIR,
    RESULTS_DIR,
    REPO_ROOT,
    system_order,
    write_jsonl,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RESULTS_JSON = OUTPUT_DIR / "results.json"
CHECKPOINT_FILE = OUTPUT_DIR / "judge_checkpoint.json"
LONG_CSV = RESULTS_DIR / "judge_rankings_long.csv"
BIAS_CSV = RESULTS_DIR / "judge_position_bias.csv"

# A reply that does not parse is nearly always a truncation: the judge opened
# with prose and ran out of budget before the ranking. Retrying at the same
# limit would reproduce it, so a retry gets a larger budget and is read from
# its end (parse_ranking_tail), as in SUMSLICE_LLM.
REPAIR_TOKEN_MULTIPLIER = 6

JudgeFn = Callable[[str, Optional[int]], Optional[str]]


# ---------------------------------------------------------------------------
# Environment / API helpers
# ---------------------------------------------------------------------------

def load_env() -> tuple[str, str, str, int, float]:
    """Load and validate .env configuration."""
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY", "")
    api_url = os.getenv("OPENROUTER_API_URL", "")
    model = os.getenv("RANK_SUMMARIES_MODEL", "")
    max_tokens_raw = os.getenv("RANK_SUMMARIES_MAX_TOKENS", "100")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found in .env")
    if not api_url:
        raise ValueError("OPENROUTER_API_URL not found in .env")
    if not model:
        raise ValueError("RANK_SUMMARIES_MODEL not found in .env")

    try:
        max_tokens = int(max_tokens_raw)
    except ValueError:
        max_tokens = 100

    # Ensure enough tokens that the n-item ranking output is never truncated.
    max_tokens = max(max_tokens, 100)
    temperature = float(os.getenv("OPENROUTER_TEMPERATURE", "0.0"))
    return api_key, api_url, model, max_tokens, temperature


def make_openrouter_judge(api_key: str, api_url: str, model: str,
                          max_tokens: int, temperature: float,
                          retries: int = 3) -> JudgeFn:
    """Return ``judge(prompt, tokens=None) -> reply text or None``."""
    import requests

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def call(prompt: str, tokens: Optional[int] = None) -> Optional[str]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": tokens or max_tokens,
        }
        for attempt in range(retries):
            try:
                response = requests.post(api_url, headers=headers, json=payload, timeout=60)
                response.raise_for_status()
                return (response.json()["choices"][0]["message"]["content"] or "").strip()
            except Exception as exc:  # noqa: BLE001
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    print(f"      [API error] {exc}")
        return None

    return call


# ---------------------------------------------------------------------------
# Presentation order
# ---------------------------------------------------------------------------

def presentation_orders(systems: List[str], seed: int, key: str, n: int) -> List[List[str]]:
    """Seeded random order for ``key``, then its exact reverse, then extra shuffles.

    Identical to SUMSLICE_LLM/python/rank_sumslice_summaries.py so that the two
    pipelines control position bias the same way.
    """
    rng = random.Random(int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:16], 16))
    first = systems[:]
    rng.shuffle(first)
    orders = [first]
    if n >= 2:
        orders.append(first[::-1])
    for _ in range(2, n):
        extra = systems[:]
        rng.shuffle(extra)
        orders.append(extra)
    return orders


# ---------------------------------------------------------------------------
# Ranking output parser
# ---------------------------------------------------------------------------

def parse_ranking(content: Optional[str], n: int) -> Optional[List[int]]:
    """Parse a placement list: the slot numbers from best to worst.

    Returns ``[slot_of_1st, slot_of_2nd, ...]`` (1-based slots), or ``None``
    when the reply does not contain a permutation of 1..n.
    """
    if not content:
        return None
    valid = [int(d) for d in re.findall(r"\d+", content) if 1 <= int(d) <= n]
    seen: set[int] = set()
    deduped: List[int] = []
    for value in valid:
        if value not in seen:
            seen.add(value)
            deduped.append(value)
        if len(deduped) == n:
            break
    if len(deduped) != n or set(deduped) != set(range(1, n + 1)):
        return None
    return deduped


def parse_ranking_tail(content: Optional[str], n: int) -> Optional[List[int]]:
    """Parse a placement list from the END of a verbose reply.

    Walks backwards over the in-range integers and returns the last window of
    *n* that forms a permutation of 1..n, i.e. the ranking the judge settled on
    after any analysis, not the numbering its prose opened with. Used only on
    retries, which run with a larger token budget.
    """
    if not content:
        return None
    valid = [int(d) for d in re.findall(r"\d+", content) if 1 <= int(d) <= n]
    for start in range(len(valid) - n, -1, -1):
        window = valid[start:start + n]
        if set(window) == set(range(1, n + 1)):
            return window
    return None


def placement_to_ranks(placement: List[int], order: List[str]) -> Dict[str, int]:
    """Map a placement list over slots back to {system: rank}.

    ``placement[j]`` is the slot (1-based) the judge put in place ``j + 1``;
    ``order[slot - 1]`` is the system presented in that slot.
    """
    return {order[slot - 1]: place for place, slot in enumerate(placement, start=1)}


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

def build_summaries_block(summaries_ordered: List[str]) -> str:
    """Render the numbered 'Generated summaries' block for the judge prompt."""
    return "\n".join(f"{i + 1}. {s}" for i, s in enumerate(summaries_ordered))


def build_prompt(template: str, human_summary: str, summaries_ordered: List[str]) -> str:
    return template.format(
        human_summary=human_summary,
        summaries_block=build_summaries_block(summaries_ordered),
        n=len(summaries_ordered),
    )


def prompt_signature(prompts: Dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------

def judge_once(judge: JudgeFn, prompt: str, n: int, max_tokens: int,
               retries: int) -> tuple[Optional[List[int]], List[Optional[str]]]:
    """Ask the judge, retrying unparsable replies with a larger budget."""
    raws: List[Optional[str]] = []
    for attempt in range(retries + 1):
        if attempt == 0:
            raw = judge(prompt, None)
            parsed = parse_ranking(raw, n)
        else:
            raw = judge(prompt + (
                f"\n\nYour previous reply was not valid. Reply with exactly {n} numbers "
                f"separated by commas, best first, each number from 1 to {n} exactly once."),
                max_tokens * REPAIR_TOKEN_MULTIPLIER)
            parsed = parse_ranking_tail(raw, n)
        raws.append(raw)
        if parsed:
            return parsed, raws
    return None, raws


def checkpoint_key(pr_id: str, criterion: str, presentation: int) -> str:
    return f"{pr_id}::{criterion}::{presentation}"


def load_checkpoint(fresh: bool) -> Dict[str, dict]:
    if fresh or not CHECKPOINT_FILE.exists():
        return {}
    try:
        payload = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        print("  WARNING: checkpoint unreadable - starting fresh")
        return {}
    entries = payload.get("entries") if isinstance(payload, dict) else None
    return entries if isinstance(entries, dict) else {}


def save_checkpoint(entries: Dict[str, dict]) -> None:
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"entries": entries}, indent=1), encoding="utf-8")
    tmp.replace(CHECKPOINT_FILE)


def run(systems: List[str], judge: JudgeFn, judge_model: str, max_tokens: int,
        seed: int, n_orders: int, retries: int, limit: Optional[int],
        fresh: bool) -> Dict[str, dict]:
    """Judge every PR x criterion x presentation not already in the checkpoint."""
    prompts = pr_corpus.load_ranking_prompts()
    summary_maps = {s: pr_corpus.load_system_summaries(s) for s in systems}
    gold = pr_corpus.load_human_summaries()
    common_ids = pr_corpus.common_pr_ids(gold, *(summary_maps[s] for s in systems))
    if limit:
        common_ids = common_ids[:limit]
    print(f"Items: {len(common_ids)}  criteria: {len(prompts)}  presentations: {n_orders}"
          f"  -> up to {len(common_ids) * len(prompts) * n_orders} judge calls")

    sig = {"systems": sorted(systems), "seed": seed, "orders": n_orders,
           "judge_model": judge_model, "prompt_sha": prompt_signature(prompts)}
    ckpt = load_checkpoint(fresh)
    calls = 0
    for seq, pr_id in enumerate(common_ids, start=1):
        for criterion, template in prompts.items():
            orders = presentation_orders(systems, seed, f"{pr_id}|{criterion}", n_orders)
            for p_idx, order in enumerate(orders):
                key = checkpoint_key(pr_id, criterion, p_idx)
                done = ckpt.get(key)
                if done and done.get("status") == "ok" and done.get("config") == sig:
                    continue
                prompt = build_prompt(template, gold[pr_id], [summary_maps[s][pr_id] for s in order])
                placement, raws = judge_once(judge, prompt, len(order), max_tokens, retries)
                calls += len(raws)
                ckpt[key] = {
                    "pr_id": pr_id, "criterion": criterion, "presentation": p_idx,
                    "order": order,                       # order[i] = system shown in slot i+1
                    "raw_replies": raws, "attempts": len(raws),
                    "placement": placement,               # slots from best to worst
                    "ranks": placement_to_ranks(placement, order) if placement else None,
                    "status": "ok" if placement else "failed",
                    "config": sig,
                }
                save_checkpoint(ckpt)
                if not placement:
                    print(f"  [{pr_id}] {criterion} p{p_idx}: parse failed: {raws[-1]!r}")
        print(f"[{seq}/{len(common_ids)}] pr_id={pr_id} done")
    print(f"Judge calls made this run: {calls}")
    return ckpt


# ---------------------------------------------------------------------------
# Aggregation (also imported by run_pr_llm_statistics.py and
# Evaluation_Analysis/judge_vs_human.py)
# ---------------------------------------------------------------------------

def load_judge_long(checkpoint_path: Optional[Path] = None):
    """One row per (pr_id, criterion, presentation, system) from the checkpoint."""
    import pandas as pd

    path = Path(checkpoint_path) if checkpoint_path else CHECKPOINT_FILE
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("entries", payload)
    rows = []
    for e in entries.values():
        if e.get("status") != "ok" or not e.get("ranks"):
            continue
        k = len(e["order"])
        for slot, system in enumerate(e["order"], start=1):
            rank = e["ranks"][system]
            rows.append({"pr_id": e["pr_id"], "criterion": e["criterion"],
                         "presentation": e["presentation"], "system": system,
                         "slot": slot, "rank": rank, "points": k + 1 - rank})
    return pd.DataFrame(rows, columns=["pr_id", "criterion", "presentation", "system",
                                       "slot", "rank", "points"])


def item_points(long, n_orders: int):
    """Mean points per (pr_id, criterion, system) over complete presentation sets.

    Returns (item_df, incomplete_df). ``incomplete_df`` lists the PR x criterion
    cells where at least one presentation failed; they are excluded so that
    every aggregated score was earned over mirrored positions.
    """
    import pandas as pd

    if long.empty:
        empty = pd.DataFrame(columns=["pr_id", "criterion", "system", "points"])
        return empty, pd.DataFrame(columns=["pr_id", "criterion", "presentations_ok"])
    n_ok = long.groupby(["pr_id", "criterion"])["presentation"].nunique().rename("presentations_ok")
    complete = n_ok[n_ok >= n_orders].index
    incomplete = n_ok[n_ok < n_orders].reset_index()
    kept = long.set_index(["pr_id", "criterion"]).loc[lambda d: d.index.isin(complete)].reset_index()
    item = kept.groupby(["pr_id", "criterion", "system"], as_index=False)["points"].mean()
    return item, incomplete


def aggregate_scores(item, systems: List[str], criteria: List[str]) -> Dict[str, dict]:
    """Per-system per-criterion and overall mean points."""
    result: Dict[str, dict] = {}
    for system in systems:
        stats: dict = {}
        sub = item[item["system"] == system]
        for criterion in criteria:
            pts = sub[sub["criterion"] == criterion]["points"]
            stats[f"{criterion}_avg_points"] = round(float(pts.mean()), 4) if len(pts) else None
            stats[f"{criterion}_entries"] = int(len(pts))
        stats["overall_avg_points"] = round(float(sub["points"].mean()), 4) if len(sub) else None
        stats["max_points_per_item"] = len(systems)
        result[system] = stats
    return result


def position_bias(long, k: int):
    import pandas as pd

    firsts = long[long["rank"] == 1]
    if firsts.empty:
        return pd.DataFrame(columns=["slot", "share_ranked_first", "expected_if_unbiased"])
    bias = (firsts.groupby("slot").size() / len(firsts)).rename("share_ranked_first").reset_index()
    bias["expected_if_unbiased"] = 1 / k
    return bias


def write_outputs(systems: List[str], criteria: List[str], n_orders: int,
                  judge_model: str, seed: int) -> Dict[str, dict]:
    long = load_judge_long()
    if long.empty:
        raise SystemExit("No valid judge rankings in the checkpoint yet.")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    long.to_csv(LONG_CSV, index=False)
    bias = position_bias(long, len(systems))
    bias.to_csv(BIAS_CSV, index=False)

    item, incomplete = item_points(long, n_orders)
    scores = aggregate_scores(item, systems, criteria)

    detail_rows = []
    wide = item.pivot_table(index=["pr_id", "criterion"], columns="system", values="points")
    for (pr_id, criterion), row in wide.iterrows():
        detail_rows.append({"pr_id": pr_id, "criterion": criterion,
                            **{f"{s}_points": (None if s not in row or row[s] != row[s] else float(row[s]))
                               for s in systems}})
    write_jsonl(RESULTS_DIR / "ranking_detail.jsonl", detail_rows)
    write_jsonl(RESULTS_DIR / "ranking_summary.jsonl", [{"system": s, **scores[s]} for s in systems])

    entries = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))["entries"]
    failed = sum(e["status"] != "ok" for e in entries.values())
    results: dict = {}
    if RESULTS_JSON.exists():
        try:
            results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            print("  WARNING: results.json unreadable - writing a fresh file")
    for system in systems:
        results.setdefault(system, {})["rubric_evaluation"] = scores[system]
    results["rubric_evaluation_meta"] = {
        "judge_model": judge_model,
        "criteria": criteria,
        "criteria_prompts": pr_corpus.load_ranking_prompts(),
        "systems_compared": systems,
        "presentation": f"seeded random order and its exact reverse (seed={seed}, orders={n_orders})",
        "answer_format": "placement list: best summary's number first",
        "ranking_system": f"1st={len(systems)}pts ... {len(systems)}th=1pt, mean over presentations",
        "judge_calls": len(entries),
        "failed_after_retries": failed,
        "incomplete_item_criteria": int(len(incomplete)),
        "position_bias_share_first_by_slot": {int(r.slot): round(float(r.share_ranked_first), 4)
                                              for r in bias.itertuples()},
    }
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nJudge entries: {len(entries)}, failed after retries: {failed}, "
          f"incomplete PR x criterion cells: {len(incomplete)}")
    print("Share of first places by slot: "
          + ", ".join(f"{int(r.slot)}={r.share_ranked_first:.1%}" for r in bias.itertuples()))
    print("\n=== Mean points (1st=%d ... last=1) ===" % len(systems))
    for system in systems:
        cells = "  ".join(f"{c}={scores[system][f'{c}_avg_points']}" for c in criteria)
        print(f"  {DISPLAY_NAMES.get(system, system):8} {cells}")
    return scores


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    valid_systems = system_order()
    parser = argparse.ArgumentParser(description="Rubric ranking for PR summaries")
    parser.add_argument("systems", metavar="SYSTEM", nargs="*", default=["ALL"],
                        help=f"Systems to rank: {', '.join(valid_systems)}, or ALL. Default: ALL")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N items (useful for testing)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--orders", type=int, default=2,
                        help="Presentations per item and criterion (2 = random order + reverse)")
    parser.add_argument("--retries", type=int, default=2,
                        help="Retries for an unparsable reply, with a larger token budget")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore any existing checkpoint and re-rank from scratch")
    parser.add_argument("--aggregate-only", action="store_true",
                        help="Rebuild the outputs from the checkpoint without calling the judge")
    args = parser.parse_args()

    requested = [s.upper() for s in args.systems]
    if requested == ["ALL"]:
        systems = valid_systems
    else:
        unknown = [s for s in requested if s not in valid_systems]
        if unknown:
            print(f"Unknown system(s): {unknown}. Valid: {valid_systems}")
            sys.exit(1)
        systems = [s for s in valid_systems if s in requested]
    if len(systems) < 2:
        print("Need at least 2 systems to compare. Exiting.")
        sys.exit(1)

    criteria = list(pr_corpus.load_ranking_prompts().keys())
    judge_model = os.getenv("RANK_SUMMARIES_MODEL", "")
    if not args.aggregate_only:
        api_key, api_url, judge_model, max_tokens, temperature = load_env()
        print(f"Judge model : {judge_model}\nMax tokens  : {max_tokens}\nTemperature : {temperature}")
        print(f"Criteria    : {', '.join(criteria)}")
        judge = make_openrouter_judge(api_key, api_url, judge_model, max_tokens, temperature)
        run(systems, judge, judge_model, max_tokens, args.seed, args.orders,
            args.retries, args.limit, args.fresh)
    write_outputs(systems, criteria, args.orders, judge_model, args.seed)
    print("Done. Results written to results.json")


if __name__ == "__main__":
    main()
