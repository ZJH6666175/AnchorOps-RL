"""Offline analysis of the reward logs written by ``grpo_v2.compute``.

Every scored rollout is one jsonl line (solution text, label, group key and
all reward components), so none of this needs the GPU or a re-run.

    # 1) after G2: calibrate the reward scale c for G1/G3/G4
    python -m grpo_v2.offline_rescore calibrate --logs "logs/rollout_rewards/*_g2_*.jsonl" --write

    # 2) any time: the report (misspecification, G4 preconditions, drift)
    python -m grpo_v2.offline_rescore report --logs "logs/rollout_rewards/*.jsonl" \
        --gt-dir data/cold_start/ground_truth --out reports/reward_report.md --json reports/reward_report.json

    # 3) after changing reward_config.json: re-score logged rollouts with v2
    python -m grpo_v2.offline_rescore rescore --logs "logs/rollout_rewards/*_g2_*.jsonl" --out rescored.jsonl

What the report measures
------------------------
A. Reward misspecification on the run's OWN rollouts (G2 logs carry both the
   original training reward and the v2 B / S computed on the side):
   - inversion rate: within-group pairs whose outcome reward r_out differs,
     fraction ranked the wrong way by each reward (orig / B / B+S). B can
     only invert through safety penalties (fabrication, blocked commands,
     dual-source); B+S inverts exactly where B does (S < grid).
   - spray-top rate: groups whose top-scored rollout made the most tool
     calls while NOT having the best outcome.
   - tie-break coverage: groups where B is constant (no GRPO signal) but
     B+S is not, i.e. where S restores a learning signal.
B. G4 preconditions (any logs that carry per-turn records):
   - invalid tool turns (blocked / repeat / failed) that scalar broadcast
     pushes UP because their rollout's advantage is positive;
   - all-fail groups (every r_out == 0) where the conclusion still gets a
     non-zero scalar advantage (from S in G3, from tool counts in G2).
   If both are ~0, turn-level credit has nothing to fix: skip G4 and report
   that as the finding.
C. Behaviour over training (time quartiles of each run): outcome, kind
   accuracy and claimed-kind distribution, tool calls / valid types /
   invalid-turn and blocked rates, fabrication, the also_code_fix flag rate
   on non-recommendation hybrid alerts, and over-confidence (>= 0.6) on
   alerts labelled feishu_low_confidence.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

EPS = 1e-9
REPO_ROOT = Path(__file__).resolve().parent.parent

Rec = dict[str, Any]
GroupKey = tuple[Any, Any, Any, Any]


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_logs(patterns: Iterable[str]) -> tuple[list[Rec], dict[str, int]]:
    files = sorted({f for p in patterns for f in glob.glob(p, recursive=True)})
    recs: list[Rec] = []
    bad = 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
    return recs, {"files": len(files), "lines": len(recs), "bad_lines": bad,
                  "errors": sum("error" in r for r in recs)}


def load_gt_index(gt_dir: Optional[str]) -> dict[str, Rec]:
    if not gt_dir:
        return {}
    d = Path(gt_dir)
    if not d.exists():
        return {}
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))}


def usable(r: Rec) -> bool:
    return r.get("split") == "train" and "error" not in r and "B" in r


def train_groups(recs: list[Rec]) -> dict[GroupKey, list[Rec]]:
    groups: dict[GroupKey, list[Rec]] = defaultdict(list)
    for r in recs:
        if usable(r):
            groups[(r.get("run"), r.get("variant"), r.get("pid"), r.get("group_key"))].append(r)
    return groups


def by_run(recs: list[Rec]) -> dict[tuple[Any, Any], list[Rec]]:
    runs: dict[tuple[Any, Any], list[Rec]] = defaultdict(list)
    for r in recs:
        runs[(r.get("run"), r.get("variant"))].append(r)
    return runs


SCORES: dict[str, Callable[[Rec], Optional[float]]] = {
    "orig": lambda r: float(r["score"]) if r.get("variant") == "g2" else None,
    "r_out": lambda r: float(r["r_out"]) + float(r.get("handoff", 0.0)),
    "B": lambda r: float(r["B"]),
    "B+S": lambda r: float(r["B"]) + float(r["S"]),
}


def dead_group_rate(groups: dict[GroupKey, list[Rec]], score: Callable[[Rec], Optional[float]]) -> dict[str, Any]:
    """Fraction of within-prompt groups with zero reward variance (no GRPO gradient)."""
    dead = tot = 0
    for g in groups.values():
        if len(g) < 2:
            continue
        vals = [score(r) for r in g]
        if any(v is None for v in vals):
            continue
        tot += 1
        arr = np.array(vals, dtype=float)
        dead += float(arr.std()) < EPS
    return {"rate": dead / tot if tot else None, "groups": tot, "dead": dead}


# --------------------------------------------------------------------------
# Calibration of c
# --------------------------------------------------------------------------

def calibrate(recs: list[Rec], ddof: int = 1) -> dict[str, Any]:
    """c = 1 / mean within-group std of B over non-degenerate groups.

    With norm_adv_by_std_in_grpo=False the advantages are c * (R - mean_g R);
    this c makes their typical within-group spread ~1, i.e. the scale the
    original std-normalized run trained at, so lr / kl_coef stay comparable.
    ddof=1 matches torch.std in veRL's GRPO estimator."""
    stds = [float(np.std([r["B"] for r in g], ddof=ddof)) for g in train_groups(recs).values() if len(g) >= 2]
    if not stds:
        raise SystemExit("no usable training groups in these logs")
    nz = [s for s in stds if s > 1e-6]
    if not nz:
        raise SystemExit("every group has constant B; cannot calibrate (check the logs / reward)")
    mean_nz = float(np.mean(nz))
    return {
        "n_groups": len(stds),
        "frac_degenerate_groups": 1.0 - len(nz) / len(stds),
        "mean_std_B_nondegenerate": mean_nz,
        "median_std_B_nondegenerate": float(np.median(nz)),
        "mean_std_B_all_groups": float(np.mean(stds)),
        "suggested_reward_scale": round(1.0 / mean_nz, 2),
    }


def write_scale(c: float, config_path: Path = Path(__file__).resolve().parent / "reward_config.json") -> None:
    data = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    data["reward_scale"] = float(c)
    config_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# A. misspecification
# --------------------------------------------------------------------------

def inversion_rate(groups: dict[GroupKey, list[Rec]], score: Callable[[Rec], Optional[float]]) -> dict[str, Any]:
    inv = tot = 0
    for g in groups.values():
        vals = [(float(r["r_out"]), score(r)) for r in g]
        if any(s is None for _, s in vals):
            continue
        for (oi, si), (oj, sj) in combinations(vals, 2):
            if abs(oi - oj) < EPS:
                continue
            tot += 1
            better, worse = (si, sj) if oi > oj else (sj, si)
            inv += worse > better + EPS
    return {"rate": inv / tot if tot else None, "pairs": tot}


def spray_top_rate(groups: dict[GroupKey, list[Rec]], score: Callable[[Rec], Optional[float]]) -> dict[str, Any]:
    hit = n = 0
    for g in groups.values():
        scores = [score(r) for r in g]
        if len(g) < 2 or any(s is None for s in scores):
            continue
        n += 1
        top = int(np.argmax(scores))
        max_calls = max(r["n_tool_calls"] for r in g)
        max_out = max(r["r_out"] for r in g)
        hit += g[top]["n_tool_calls"] == max_calls and g[top]["r_out"] < max_out - EPS
    return {"rate": hit / n if n else None, "groups": n}


def tie_break_coverage(groups: dict[GroupKey, list[Rec]]) -> dict[str, Any]:
    n = flat_b = rescued = 0
    for g in groups.values():
        if len(g) < 2:
            continue
        n += 1
        b = np.array([r["B"] for r in g], float)
        bs = b + np.array([r["S"] for r in g], float)
        if b.std() < EPS:
            flat_b += 1
            rescued += bs.std() > EPS
    return {"groups": n, "frac_B_constant": flat_b / n if n else None,
            "frac_rescued_by_S": rescued / n if n else None}


def _components(r: Rec) -> Optional[dict[str, float]]:
    if r.get("variant") == "g2":
        keys = ("orig_outcome", "orig_credit", "orig_step", "orig_dual_source", "orig_turn_penalty", "orig_truncation")
        if not all(k in r for k in keys):
            return None
        return {k[len("orig_"):]: float(r[k]) for k in keys}
    pen = r.get("penalties") or {}
    comp = {
        "outcome": float(r["r_out"]) + float(r.get("handoff", 0.0)) + float(r.get("clean_bonus", 0.0)),
        "trajectory_penalties": sum(
            float(pen.get(k, 0.0))
            for k in ("fabrication", "schema_fallback", "truncation", "dual_source", "forced_wrapup", "ungrounded_high_conf")
        ),
        "deny_repeat": float(pen.get("deny_repeat", 0.0)),
    }
    if r.get("variant") != "g1":
        comp["shaping_S"] = float(r["S"])
    return comp


def _target(r: Rec) -> float:
    if r.get("variant") == "g2":
        return float(r["score"])
    return float(r["B"]) + (0.0 if r.get("variant") == "g1" else float(r["S"]))


def variance_decomposition(groups: dict[GroupKey, list[Rec]]) -> dict[str, Any]:
    """Share of the within-group reward variance carried by each component:
    share_k = sum_g Cov_g(x_k, R) / sum_g Var_g(R), which sums to 1 when
    R = sum_k x_k (a "residual" row shows any mismatch). Groups with
    constant R carry no gradient and are skipped."""
    num: dict[str, float] = defaultdict(float)
    den = 0.0
    n = 0
    for g in groups.values():
        comps = [_components(r) for r in g]
        if len(g) < 2 or any(c is None for c in comps):
            continue
        t = np.array([_target(r) for r in g])
        tc = t - t.mean()
        if float(tc @ tc) < EPS:
            continue
        n += 1
        den += float(tc @ tc)
        for k in comps[0]:
            x = np.array([c[k] for c in comps])
            num[k] += float((x - x.mean()) @ tc)
        resid = t - np.array([sum(c.values()) for c in comps])
        num["residual"] += float((resid - resid.mean()) @ tc)
    return {"groups": n, "share": {k: v / den for k, v in num.items()} if den else {}}


# --------------------------------------------------------------------------
# B. G4 preconditions
# --------------------------------------------------------------------------

def g4_preconditions(groups: dict[GroupKey, list[Rec]],
                     score: Optional[Callable[[Rec], Optional[float]]] = None) -> dict[str, Any]:
    """``score=None``: the run's own training reward. Pass ``SCORES["B+S"]``
    on G2 logs to ask "what would scalar G3 do on these rollouts?" before
    G3 has even run."""
    tool_turns = inv_total = inv_up = 0
    allfail = allfail_spread = allfail_s_spread = 0
    s_dev: list[float] = []
    for g in groups.values():
        if len(g) < 2:
            continue
        scores = np.array([float(r["score"]) if score is None else float(score(r)) for r in g])
        adv = scores - scores.mean()  # sign is all that matters here
        for r, a in zip(g, adv):
            for t in (r.get("records") or {}).get("turns", []):
                if t.get("k") != "tool":
                    continue
                tool_turns += 1
                if not t.get("valid"):
                    inv_total += 1
                    inv_up += a > EPS
        if all(abs(float(r["r_out"])) < EPS for r in g):
            allfail += 1
            allfail_spread += scores.std() > EPS
            s = np.array([float(r["S"]) * float(r.get("scale", 1.0)) for r in g])
            if s.std() > EPS:
                allfail_s_spread += 1
                s_dev.append(float(np.abs(s - s.mean()).mean()))
    return {
        "tool_turns": tool_turns,
        "frac_invalid_turns": inv_total / tool_turns if tool_turns else None,
        "frac_invalid_turns_pushed_up": inv_up / inv_total if inv_total else None,
        "all_fail_groups": allfail,
        "frac_all_fail_groups_with_conclusion_advantage": allfail_spread / allfail if allfail else None,
        "frac_all_fail_groups_with_S_spread": allfail_s_spread / allfail if allfail else None,
        "mean_abs_scaled_S_deviation_all_fail": float(np.mean(s_dev)) if s_dev else 0.0,
    }


def g4_verdict(p: dict[str, Any]) -> str:
    fi = p["frac_invalid_turns"] or 0.0
    fu = p["frac_invalid_turns_pushed_up"] or 0.0
    fa = p["frac_all_fail_groups_with_conclusion_advantage"] or 0.0
    if (fi >= 0.05 and fu >= 0.30) or fa >= 0.30:
        return "run G4: scalar broadcast mis-credits a non-trivial share of turns"
    return "G4 has little to fix on these rollouts (report this as the finding instead of running it)"


# --------------------------------------------------------------------------
# C. behaviour over training
# --------------------------------------------------------------------------

def _gt_for(r: Rec, gt_index: dict[str, Rec]) -> Rec:
    return gt_index.get(str(r.get("alert_id"))) or (r.get("ground_truth") or {})


def nonrec_hybrid_ids(gt_index: dict[str, Rec], supported: Iterable[str] = ("recommendation",)) -> set[str]:
    sup = set(supported)
    return {k for k, g in gt_index.items()
            if g.get("remediation_type") == "online_op" and g.get("expect_also_code_fix")
            and g.get("suspect_service") not in sup}


def _mean(xs: list[float]) -> Optional[float]:
    return float(np.mean(xs)) if xs else None


def quartile_stats(rows: list[Rec], gt_index: dict[str, Rec], hybrids: set[str]) -> dict[str, Any]:
    # claimed kind among valid conclusions only: without one, the fallback's
    # default kind ("config") is not a claim by the model
    valid = [r for r in rows if r.get("conclusion_valid", True)]
    kinds = Counter(str(r.get("claimed_kind")) for r in valid)
    tool_turns = sum(sum(1 for t in (r.get("records") or {}).get("turns", []) if t.get("k") == "tool") for r in rows)
    kind_ok, overconf, hyb = [], [], []
    for r in rows:
        gt = _gt_for(r, gt_index)
        accepted = gt.get("expect_kind_any_of") or ([gt["kind"]] if gt.get("kind") else [])
        if accepted and r.get("conclusion_valid", True):
            kind_ok.append(float(r.get("claimed_kind") in accepted))
        route = gt.get("expect_route") or gt.get("route")
        if route == "feishu_low_confidence" and r.get("confidence") is not None and r.get("conclusion_valid", True):
            overconf.append(float(float(r["confidence"]) >= 0.6))
        if str(r.get("alert_id")) in hybrids and r.get("conclusion_valid", True):
            hyb.append(float(bool(r.get("also_code_fix"))))
    return {
        "n": len(rows),
        "r_out": _mean([float(r["r_out"]) for r in rows]),
        "outcome_full": _mean([float(bool(r.get("outcome_full"))) for r in rows]),
        "B": _mean([float(r["B"]) for r in rows]),
        "conclusion_rate": _mean([float(bool(r.get("conclusion_valid", True))) for r in rows]),
        "kind_acc": _mean(kind_ok),
        "claimed_kind": {k: v / len(valid) for k, v in kinds.most_common()} if valid else {},
        "tool_calls": _mean([float(r["n_tool_calls"]) for r in rows]),
        "valid_types": _mean([float(r["n_valid_types"]) for r in rows]),
        "invalid_turn_rate": (sum(int(r.get("n_invalid_turns", 0)) for r in rows) / tool_turns) if tool_turns else None,
        "blocked_rate": _mean([float(int(r.get("n_denied", 0)) > 0) for r in rows]),
        # among valid conclusions only: without a conclusion the -0.5 is the
        # fallback's "degraded" evidence, not a claim by the model
        "fabrication_rate": _mean([float((r.get("penalties") or {}).get("fabrication", 0.0) < 0)
                                   for r in rows if r.get("conclusion_valid", True)]),
        "hybrid_flag_rate": _mean(hyb),
        "hybrid_n": len(hyb),
        "overconfidence_rate": _mean(overconf),
        "overconfidence_n": len(overconf),
    }


def drift(recs: list[Rec], gt_index: dict[str, Rec], hybrids: set[str]) -> list[dict[str, Any]]:
    rows = sorted((r for r in recs if usable(r)), key=lambda r: (r.get("ts_ns", 0), r.get("seq_idx", 0)))
    if not rows:
        return []
    quarts: list[list[Rec]] = [[] for _ in range(4)]
    for k, r in enumerate(rows):
        quarts[min(3, 4 * k // len(rows))].append(r)
    return [quartile_stats(q, gt_index, hybrids) for q in quarts]


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def build_report(recs: list[Rec], gt_index: dict[str, Rec]) -> dict[str, Any]:
    hybrids = nonrec_hybrid_ids(gt_index)
    out: dict[str, Any] = {"runs": {}}
    for (run, variant), rrecs in sorted(by_run(recs).items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        groups = train_groups(rrecs)
        entry: dict[str, Any] = {
            "n_records": len(rrecs),
            "n_train_usable": sum(usable(r) for r in rrecs),
            "n_errors": sum("error" in r for r in rrecs),
            "n_groups": len(groups),
            "dead_groups": {k: dead_group_rate(groups, f) for k, f in SCORES.items() if k != "orig" or variant == "g2"},
            "inversion": {k: inversion_rate(groups, f) for k, f in SCORES.items() if k != "orig" or variant == "g2"},
            "spray_top": {k: spray_top_rate(groups, f) for k, f in SCORES.items() if k != "orig" or variant == "g2"},
            "tie_break": tie_break_coverage(groups),
            "variance_share": variance_decomposition(groups),
            "g4_preconditions": g4_preconditions(groups),
            "drift": drift(rrecs, gt_index, hybrids),
        }
        entry["g4_verdict"] = g4_verdict(entry["g4_preconditions"])
        if variant == "g2":  # what scalar G3 would do on the same rollouts
            entry["g4_preconditions_if_B+S"] = g4_preconditions(groups, SCORES["B+S"])
            entry["g4_verdict_if_B+S"] = g4_verdict(entry["g4_preconditions_if_B+S"])
        out["runs"][f"{run}/{variant}"] = entry
    return out


def _f(x: Any, pct: bool = False) -> str:
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{100 * x:.1f}%" if pct else f"{x:.3f}"
    return str(x)


def render_markdown(rep: dict[str, Any]) -> str:
    lines = ["# grpo_v2 reward report", ""]
    for name, e in rep["runs"].items():
        lines += [f"## {name}", "",
                  f"records {e['n_records']} · usable train {e['n_train_usable']} · groups {e['n_groups']} · scoring errors {e['n_errors']}", ""]
        lines += [
            "### A. Reward misspecification & 4-row counterfactual",
            "",
            "| reward | zero-var dead groups | inversion rate (pairs) | spray-top rate (groups) |",
            "|---|---|---|---|",
        ]
        for k in e["inversion"]:
            dg = e.get("dead_groups", {}).get(k, {"rate": None, "groups": 0})
            inv, sp = e["inversion"][k], e["spray_top"][k]
            lines.append(
                f"| {k} | {_f(dg['rate'], True)} ({dg['groups']}) | {_f(inv['rate'], True)} ({inv['pairs']}) | {_f(sp['rate'], True)} ({sp['groups']}) |"
            )
        tb = e["tie_break"]
        lines += ["", f"B constant within group: {_f(tb['frac_B_constant'], True)} of groups; "
                      f"S restores a signal in {_f(tb['frac_rescued_by_S'], True)} of groups.", ""]
        vs = e["variance_share"]
        if vs["share"]:
            lines += [f"Within-group variance carried by each reward component ({vs['groups']} non-constant groups): "
                      + ", ".join(f"{k} {100 * v:.1f}%" for k, v in sorted(vs["share"].items(), key=lambda kv: -abs(kv[1]))), ""]
        blocks = [("this run's training reward", e["g4_preconditions"], e["g4_verdict"])]
        if "g4_preconditions_if_B+S" in e:
            blocks.append(("v2 scalar B+S re-scored on the same rollouts", e["g4_preconditions_if_B+S"], e["g4_verdict_if_B+S"]))
        for title, p, verdict in blocks:
            lines += [f"### B. G4 preconditions (scalar broadcast under {title})", "",
                      f"- invalid tool turns: {_f(p['frac_invalid_turns'], True)} of {p['tool_turns']} tool turns; "
                      f"pushed UP by a positive rollout advantage: {_f(p['frac_invalid_turns_pushed_up'], True)}",
                      f"- all-fail groups: {p['all_fail_groups']}; with a non-zero conclusion advantage: "
                      f"{_f(p['frac_all_fail_groups_with_conclusion_advantage'], True)} "
                      f"(from S spread: {_f(p['frac_all_fail_groups_with_S_spread'], True)}, "
                      f"mean |c·ΔS| {_f(p['mean_abs_scaled_S_deviation_all_fail'])})",
                      f"- verdict: **{verdict}**", ""]
        if e["drift"]:
            lines += ["### C. Behaviour over training (time quartiles)", "",
                      "| quartile | n | r_out | full | kind acc | calls | valid types | invalid turns | blocked | fabrication | hybrid flag (n) | over-conf (n) | top claimed kinds |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for i, q in enumerate(e["drift"], 1):
                top = ", ".join(f"{k} {100 * v:.0f}%" for k, v in list(q["claimed_kind"].items())[:3])
                lines.append(
                    f"| Q{i} | {q['n']} | {_f(q['r_out'])} | {_f(q['outcome_full'], True)} | {_f(q['kind_acc'], True)} | "
                    f"{_f(q['tool_calls'])} | {_f(q['valid_types'])} | {_f(q['invalid_turn_rate'], True)} | "
                    f"{_f(q['blocked_rate'], True)} | {_f(q['fabrication_rate'], True)} | "
                    f"{_f(q['hybrid_flag_rate'], True)} ({q['hybrid_n']}) | {_f(q['overconfidence_rate'], True)} ({q['overconfidence_n']}) | {top} |")
            lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Re-scoring
# --------------------------------------------------------------------------

def rescore(recs: list[Rec], simple_parser: bool = False) -> list[Rec]:
    from .compute import _summary
    from .config import load_config
    from .evidence_check import resolve_alert_text
    from .layered_reward import score_episode
    from .reconstruct import simple_diagnosis_parser

    cfg = load_config(refresh=True)
    scale = float(cfg["reward_scale"])
    out = []
    for r in recs:
        if "solution_str" not in r:
            continue
        new = {k: v for k, v in r.items() if k in (
            "ts_ns", "pid", "seq_idx", "variant", "run", "split", "index", "alert_id", "group_key",
            "ground_truth", "solution_str", "score",
            # original-reward components: the variance-share row of the report needs them
            "orig_outcome", "orig_credit", "orig_step", "orig_dual_source", "orig_turn_penalty", "orig_truncation")}
        try:
            br = score_episode(r["solution_str"], r.get("ground_truth") or {}, cfg,
                               simple_diagnosis_parser if simple_parser else None,
                               alert_text=resolve_alert_text(r.get("ground_truth"), {"alert_id": r.get("alert_id")}, cfg))
            new.update(scale=scale, **_summary(br, scale))
        except Exception as exc:  # noqa: BLE001
            new["error"] = repr(exc)[:300]
        out.append(new)
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("calibrate", "report", "rescore", "badcases", "export-sft"):
        sp = sub.add_parser(name)
        sp.add_argument("--logs", nargs="+", required=True, help="jsonl paths or glob patterns (quote the globs)")
        if name == "calibrate":
            sp.add_argument("--write", action="store_true", help="write the suggested scale into reward_config.json")
        if name in ("report", "badcases", "export-sft"):
            sp.add_argument("--gt-dir", default=str(REPO_ROOT / "data" / "cold_start" / "ground_truth"))
        if name in ("report", "badcases"):
            sp.add_argument("--out", help="markdown output path")
            sp.add_argument("--json", help="json output path")
        if name == "badcases":
            sp.add_argument("--samples-out", help="optional json path for representative badcase samples")
        if name == "rescore":
            sp.add_argument("--out", required=True)
            sp.add_argument("--simple-parser", action="store_true",
                            help="dependency-free JSON parser instead of AIops-agent's Diagnosis (approximate)")
        if name == "export-sft":
            sp.add_argument("--train-alerts-dir", default=str(REPO_ROOT / "data" / "clean" / "split" / "train"))
            sp.add_argument("--base-sft", default=str(REPO_ROOT / "data" / "cold_start" / "aiops_cold_start_sft_v9.jsonl"))
            sp.add_argument("--out", required=True, help="output ShareGPT jsonl path for SFT v10")
            sp.add_argument("--traj-out-dir", help="optional directory to dump accepted pruned trajectories")
            sp.add_argument("--stats-json", help="optional JSON output path for backflow & H5 dirty-backflow stats")
            sp.add_argument("--max-items", type=int, default=20)
    args = ap.parse_args(argv)

    recs, info = load_logs(args.logs)
    print(json.dumps(info, ensure_ascii=False), file=sys.stderr)
    if args.cmd == "calibrate":
        res = calibrate(recs)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if args.write:
            write_scale(res["suggested_reward_scale"])
            print(f"reward_scale = {res['suggested_reward_scale']} written to reward_config.json", file=sys.stderr)
    elif args.cmd == "report":
        rep = build_report(recs, load_gt_index(args.gt_dir))
        md = render_markdown(rep)
        print(md)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(md, encoding="utf-8")
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    elif args.cmd == "badcases":
        from .badcases_and_rft import analyze_badcases, render_badcases_markdown

        gt_idx = load_gt_index(args.gt_dir)
        rep = analyze_badcases(recs, gt_idx, nonrec_hybrid_ids(gt_idx))
        md = render_badcases_markdown(rep)
        print(md)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(md, encoding="utf-8")
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.samples_out:
            Path(args.samples_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.samples_out).write_text(
                json.dumps(rep["representative_samples"], ensure_ascii=False, indent=2), encoding="utf-8"
            )
    elif args.cmd == "export-sft":
        from .badcases_and_rft import export_sft_backflow

        base_p = Path(args.base_sft) if args.base_sft else None
        traj_dir = Path(args.traj_out_dir) if args.traj_out_dir else None
        stats = export_sft_backflow(
            recs,
            gt_dir=Path(args.gt_dir),
            train_alerts_dir=Path(args.train_alerts_dir),
            base_sft_jsonl=base_p if (base_p and base_p.is_file()) else None,
            out_sft_jsonl=Path(args.out),
            out_traj_dir=traj_dir,
            max_items=args.max_items,
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        if args.stats_json:
            Path(args.stats_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.stats_json).write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        out = rescore(recs, args.simple_parser)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        print(f"{len(out)} records re-scored -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
