"""G4: turn-level credit assignment for multi-turn GRPO.

Problem with scalar broadcast (G3): veRL's GRPO estimator sums a rollout's
token rewards into one scalar, centers it within the group and gives the
same advantage to every response token. Two consequences in this project:

1. A hook-blocked (or repeated / failed) command inside a successful
   rollout inherits the rollout's positive advantage and gets reinforced.
2. In an all-wrong group, small shaping differences are also applied to the
   final diagnosis tokens, i.e. a wrong conclusion gets pushed up because
   the evidence gathering before it was slightly better.

Rule (per GRPO group, i = rollout, m = assistant turn = one run of
response_mask == 1):

    conclusion / truncated-final turn : A = T_i - mean_g(T)
    valid tool turn                   : A = T_i - mean_g(T) + (pos_im - mean_pos_g) if pos_im > 0
                                         A = T_i - mean_g(T)                        if pos_im == 0
                                         (+ pen_im if a parallel sibling call was blocked / repeated)
    invalid tool turn                 : A = pen_im   (blocked -0.15c, repeat -0.15c, failed 0)

- T: outcome + trajectory-level penalties + efficiency term (scaled by c).
- Outcome credit flows only through turns that causally contributed: a
  command the hook blocked never executed, a no-new-info repeat and a
  failed call changed nothing, so they receive no share of the outcome and
  only carry their own penalty (which is never centered: blocked is bad
  even if the whole group did it).
- Positive evidence credit is centered only among turns that actually added
  evidence (pos > 0). Turns with pos == 0 (flagd queries before the type
  exists in the vocabulary, remediation commands, post-saturation checks)
  are excluded from that mean, so they are never pushed down by it.
- This is a turn-level "local reward + terminal outcome" decomposition (the
  MT-GRPO family), NOT reward-to-go: it drops the effect an early turn has
  on later local rewards. It is biased but lower-variance; say so when asked.

Alignment: the number of mask runs must equal the number of turn records
(one trailing extra run, an assistant turn that decoded to nothing, is
treated as the conclusion). Anything else falls back to the scalar
mean-centered advantage for that rollout and is counted in the metrics.
"""
from __future__ import annotations

import functools
import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Optional, Sequence

import numpy as np

EPS = 1e-9


def mask_runs(mask_row: Any) -> list[tuple[int, int]]:
    """[start, end) index pairs of contiguous runs of 1 in a 1-D mask."""
    m = np.asarray(mask_row).astype(bool).astype(np.int8)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate(([0], m, [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def compute_turn_credit(
    response_mask: Any,
    uids: Sequence[Any],
    records: Sequence[Optional[dict[str, Any]]],
    scalar_scores: Any,
) -> tuple[np.ndarray, dict[str, float]]:
    """Numpy core. Returns (advantages[B, L], stats)."""
    mask = np.asarray(response_mask).astype(bool)
    n_samples, length = mask.shape
    adv = np.zeros((n_samples, length), dtype=np.float32)
    scores = np.asarray(scalar_scores, dtype=np.float64).reshape(-1)

    groups: dict[Any, list[int]] = defaultdict(list)
    for i, u in enumerate(uids):
        groups[u].append(i)

    st = defaultdict(float)
    st["n_samples"] = n_samples
    st["n_groups"] = len(groups)

    for idx in groups.values():
        recs = {i: records[i] for i in idx if records[i]}
        mean_score = float(scores[idx].mean())
        mean_t = float(np.mean([recs[i]["T"] for i in recs])) if recs else 0.0
        pos_vals = [
            float(t.get("pos", 0.0))
            for i in recs
            for t in recs[i].get("turns", [])
            if t.get("k") == "tool" and t.get("valid") and float(t.get("pos", 0.0)) > EPS
        ]
        mean_pos = float(np.mean(pos_vals)) if pos_vals else 0.0
        if recs and len(recs) == len(idx) and all(abs(float(recs[i].get("o", 0.0))) < EPS for i in recs):
            st["n_all_fail_groups"] += 1

        for i in idx:
            runs = mask_runs(mask[i])
            rec = recs.get(i)
            turns = list(rec.get("turns", [])) if rec else None
            if turns is not None and turns and len(runs) == len(turns) + 1 and turns[-1].get("k") != "concl":
                turns.append({"k": "concl"})
                st["n_tail_patched"] += 1
            if turns is None or len(runs) != len(turns):
                a = float(scores[i] - mean_score)
                for s, e in runs:
                    adv[i, s:e] = a
                st["n_fallback"] += 1
                continue
            term = float(rec["T"]) - mean_t
            for (s, e), t in zip(runs, turns):
                kind = t.get("k")
                if kind == "tool" and t.get("valid"):
                    p = float(t.get("pos", 0.0))
                    # pen is non-zero here only when a parallel sibling call in
                    # the same turn was blocked / repeated; it is never centered.
                    a = term + (p - mean_pos if p > EPS else 0.0) + float(t.get("pen", 0.0))
                    st["n_valid_turns"] += 1
                    if p > EPS:
                        st["n_evidence_turns"] += 1
                elif kind == "tool":
                    a = float(t.get("pen", 0.0))
                    st["n_invalid_turns"] += 1
                    if term > 0:
                        st["n_invalid_turns_in_positive_rollouts"] += 1
                else:  # "concl" / "trunc"
                    a = term
                adv[i, s:e] = a
                st["n_turns"] += 1

    st["frac_fallback"] = st["n_fallback"] / max(1.0, st["n_samples"])
    st["frac_invalid_turns"] = st["n_invalid_turns"] / max(1.0, st["n_turns"])
    adv *= mask  # zero on tool-response / padding tokens
    return adv, dict(st)


def _decode_records(raw: Sequence[Any]) -> list[Optional[dict[str, Any]]]:
    out: list[Optional[dict[str, Any]]] = []
    for r in raw:
        if isinstance(r, (bytes, bytearray)):
            r = r.decode("utf-8")
        if isinstance(r, dict):
            out.append(r)
        elif isinstance(r, str) and r:
            try:
                out.append(json.loads(r))
            except json.JSONDecodeError:
                out.append(None)
        else:
            out.append(None)
    return out


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):  # torch.Tensor
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def apply_turn_credit_to_batch(batch: Any, records_key: str = "turn_records", max_missing_frac: float = 0.5):
    """veRL hook: set ``advantages`` / ``returns`` on a DataProto batch.

    Needs ``batch.batch["response_mask"]``, ``batch.batch["token_level_rewards"]``,
    ``batch.non_tensor_batch["uid"]`` and ``batch.non_tensor_batch[records_key]``
    (the JSON strings compute_score_g4 returns, which veRL copies from
    ``reward_extra_infos_dict``). Returns ``(batch, metrics)``. Works on
    torch tensors (training) and on numpy arrays (tests).
    """
    nt = batch.non_tensor_batch
    if records_key not in nt:
        raise RuntimeError(
            f"'{records_key}' missing from batch.non_tensor_batch: make sure ray_trainer copies "
            "reward_extra_infos_dict into batch.non_tensor_batch (see README_接入说明.md, G4 section)."
        )
    records = _decode_records(list(nt[records_key]))
    missing = sum(r is None for r in records)
    if missing > max_missing_frac * max(1, len(records)):
        raise RuntimeError(
            f"turn records missing for {missing}/{len(records)} samples; refusing to train G4 on "
            "mostly-fallback advantages (it would silently become G3)."
        )
    mask_raw = batch.batch["response_mask"]
    adv_np, stats = compute_turn_credit(
        _to_numpy(mask_raw),
        list(nt["uid"]),
        records,
        _to_numpy(batch.batch["token_level_rewards"]).sum(axis=-1),
    )
    if hasattr(mask_raw, "detach"):
        import torch

        adv = torch.from_numpy(adv_np).to(device=mask_raw.device, dtype=torch.float32)
        batch.batch["advantages"] = adv
        batch.batch["returns"] = adv.clone()
    else:
        batch.batch["advantages"] = adv_np
        batch.batch["returns"] = adv_np.copy()
    stats["n_missing_records"] = float(missing)
    return batch, {f"turn_credit/{k}": float(v) for k, v in stats.items()}


# --------------------------------------------------------------------------
# Hooking into veRL without editing veRL's source
# --------------------------------------------------------------------------
#
# veRL's RayPPOTrainer.fit() calls the module-level function
# ``verl.trainer.ppo.ray_trainer.compute_advantage`` once per step, in the
# same driver process that runs the reward function (the default
# ``reward_model.launch_reward_fn_async=False``). Replacing that module
# attribute with a wrapper is enough: the wrapper runs the original
# estimator, then overwrites ``advantages`` / ``returns`` whenever the batch
# carries turn records. No veRL file is modified.

_G4_ACTIVE = False
_PATCHED = False
_STEP = 0


def mark_g4_active() -> None:
    """Called by every compute_score_g4 call."""
    global _G4_ACTIVE
    _G4_ACTIVE = True


def _emit(stats: dict[str, float]) -> None:
    global _STEP
    _STEP += 1
    try:
        from .config import load_config

        cfg = load_config()
        os.makedirs(cfg["log_dir"], exist_ok=True)
        path = os.path.join(cfg["log_dir"], f"turn_credit_{cfg.get('run_name', 'run')}_pid{os.getpid()}.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts_ns": time.time_ns(), "step": _STEP, **stats}) + "\n")
    except Exception as exc:  # noqa: BLE001 - logging must never break training
        print(f"[turn_credit] could not write stats: {exc!r}", file=sys.stderr)
    keys = ("turn_credit/frac_fallback", "turn_credit/frac_invalid_turns",
            "turn_credit/n_invalid_turns_in_positive_rollouts", "turn_credit/n_all_fail_groups")
    print("[turn_credit] step=%d " % _STEP + " ".join(f"{k.split('/')[1]}={stats.get(k, 0):.4g}" for k in keys), flush=True)


def install_verl_patch() -> bool:
    """Wrap ray_trainer.compute_advantage. Returns False when veRL is not
    importable (unit tests / offline use); raises when veRL is importable
    but its layout differs (then apply the manual patch in the README)."""
    global _PATCHED
    if _PATCHED:
        return True
    try:
        from verl.trainer.ppo import ray_trainer as rt  # type: ignore
    except Exception:  # noqa: BLE001
        return False
    orig = getattr(rt, "compute_advantage", None)
    if orig is None:
        raise RuntimeError(
            "verl.trainer.ppo.ray_trainer.compute_advantage not found: this veRL version is laid out "
            "differently. Apply the manual 3-line patch from README_接入说明.md (G4 section) instead."
        )
    if getattr(orig, "_aiops_turn_credit", False):
        _PATCHED = True
        return True

    @functools.wraps(orig)
    def compute_advantage_with_turn_credit(data, *args, **kwargs):
        out = orig(data, *args, **kwargs)
        if "turn_records" in out.non_tensor_batch:
            out, stats = apply_turn_credit_to_batch(out)
            _emit(stats)
        elif _G4_ACTIVE:
            raise RuntimeError(
                "compute_score_g4 produced turn records but they are not in batch.non_tensor_batch. "
                "This veRL version does not copy reward_extra_infos_dict into the batch; add the line "
                "from README_接入说明.md (G4 section) or G4 would silently train as G3."
            )
        return out

    compute_advantage_with_turn_credit._aiops_turn_credit = True  # type: ignore[attr-defined]
    rt.compute_advantage = compute_advantage_with_turn_credit
    _PATCHED = True
    print("[turn_credit] installed wrapper around verl.trainer.ppo.ray_trainer.compute_advantage", flush=True)
    return True
