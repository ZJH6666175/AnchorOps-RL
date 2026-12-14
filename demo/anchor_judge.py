"""Standalone v2.2 Key-Field Anchor Anti-Hallucination & Rank-Preserving Reward Judge.

Mirrors `grpo_v2/evidence_check.py` and `grpo_v2/layered_reward.py` without external
dependencies so the `demo/` directory can be deployed directly to Hugging Face Spaces.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional

_FULLWIDTH = str.maketrans({
    "：": ":", "，": ",", "；": ";", "（": "(", "）": ")", "＝": "=", "％": "%",
    "“": "", "”": "", "‘": "", "’": "", "【": "[", "】": "]", "→": "->",
})
_QUOTES = re.compile(r"[\"'`]")
_WS = re.compile(r"\s+")
_DT_SEP = re.compile(r"(\d{4}-\d{2}-\d{2})t(\d{2}:\d{2})")
_TS_FRAC = re.compile(r"(\d{2}:\d{2}(?::\d{2})?)(?:\.\d+)?z?$", re.I)
_IS_TS = re.compile(r"^\d{4}-\d{2}-\d{2}")
_URL = re.compile(r"(?:https?://|\b[\w.\-]+:\d{2,5}/)\S*")

ALERT_CITE = re.compile(r"告警|alert|annotation|description", re.I)
_NEGATION = re.compile(r"(无|没有|未见|未发现|未|不含|不存在|排除|no\s|not\s|without\s|none\s)", re.I)
_NEG_WINDOW = 12

_KV = re.compile(
    r"(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_.\-]*?) ?[=:] ?"
    r"(?!//)([A-Za-z0-9_.%:/\-+~]+)(?![A-Za-z0-9_.%:/\-+~=])"
)
_BOOL = re.compile(r"(?:返回|returns?|返回值|结果为|值为|为)\s*(?:布尔值\s*)?(true|false)(?![A-Za-z])", re.I)
_TS = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?Z?)?")
_SHA = re.compile(r"(?<![0-9A-Za-z])(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}(?![0-9A-Za-z])")
_ID = re.compile(r"(?<![A-Za-z0-9_.\-])[A-Za-z][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)+")
_NUM = re.compile(
    r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)*(?:%|[KMGT]i?B(?![A-Za-z])|ms(?![A-Za-z])|[smh](?![A-Za-z]))?", re.I
)
_APPROX_BEFORE = re.compile(r"[~≈]|约|大约|近")
_CHECKABLE_VALUE = re.compile(
    r"[0-9]|(?<![A-Za-z])(?:true|false|on|off|null|none|running|exited|healthy)(?![A-Za-z])", re.I
)
_NUM_PARTS = re.compile(r"^(\d+(?:\.\d+)?)(.*)$")
_UNIT_ALIAS = {u + "b": u + "i?b" for u in "kmgt"} | {u + "ib": u + "i?b" for u in "kmgt"}
_SKIP_KEYS = {
    "http", "https", "query", "endts", "lookback", "start", "end", "step",
    "limit", "since", "tail", "format", "top_k", "service", "service_name",
}

CODE_FIX_SERVICES = {"recommendation", "frontend", "cart", "checkout", "payment", "product-catalog", "currency", "ad"}


def normalize(text: str, keep_space: bool = False) -> str:
    t = str(text or "").translate(_FULLWIDTH).lower()
    t = _QUOTES.sub("", t)
    t = _WS.sub(" " if keep_space else "", t).strip()
    t = _DT_SEP.sub(r"\1\2", t)
    return t.replace(":", "=")


def _norm_value(v: str) -> tuple[str, bool]:
    v = v.strip().rstrip(".")
    if _IS_TS.match(v):
        return normalize(_TS_FRAC.sub(r"\1", v)), True
    return normalize(v), False


def _found(needle: str, hay: str) -> bool:
    if not needle:
        return False
    start = 0
    while True:
        i = hay.find(needle, start)
        if i < 0:
            return False
        before = hay[i - 1] if i > 0 else ""
        after = hay[i + len(needle): i + len(needle) + 2]
        ok_before = not (needle[0].isdigit() and (before.isdigit() or before == "."))
        ok_after = not (needle[-1].isdigit() and after[:1].isdigit()) and \
            not (needle[-1].isdigit() and after[:1] == "." and after[1:2].isdigit())
        if ok_before and ok_after:
            return True
        start = i + 1


def _rounded_in(value: str, hay: str) -> bool:
    m = _NUM_PARTS.match(value)
    if not m:
        return False
    num, unit = m.group(1), m.group(2)
    if not unit and "." not in num:
        return False
    target = float(num)
    places = len(num.split(".")[1]) if "." in num else 0
    unit_rx = _UNIT_ALIAS.get(unit, re.escape(unit))
    rx = re.compile(r"(?<![0-9.])(\d+(?:\.\d+)?)" + unit_rx + (r"(?![0-9])" if not unit else ""))
    for x in rx.findall(hay):
        try:
            fx = float(x)
        except ValueError:
            continue
        x_places = len(x.split(".")[1]) if "." in x else 0
        if fx == target or (x_places >= places and round(fx, places) == target):
            return True
    return False


def _negated(text: str, pos: int) -> bool:
    return bool(_NEGATION.search(text[max(0, pos - _NEG_WINDOW):pos]))


def extract_anchors(item: str) -> list[dict[str, Any]]:
    text = str(item or "").translate(_FULLWIDTH)
    text = _QUOTES.sub("", text)
    text = _URL.sub(lambda m: " " * len(m.group(0)), text)
    taken = [False] * len(text)
    out: list[dict[str, Any]] = []

    def claim(m: re.Match, group: int = 0) -> bool:
        a, b = m.span(group)
        if any(taken[a:b]):
            return False
        for k in range(a, b):
            taken[k] = True
        return True

    for m in _KV.finditer(text):
        key, val = m.group(1).strip("._-"), m.group(2).strip(".,")
        if not key or not val or key.lower() in _SKIP_KEYS or val.startswith("//"):
            continue
        if not _CHECKABLE_VALUE.search(val) and not re.search(r"[0-9a-f]{7,}", val):
            continue
        if _negated(text, m.start()):
            continue
        if claim(m):
            v, is_ts = _norm_value(val)
            out.append({"type": "kv", "raw": m.group(0), "key": normalize(key), "value": v, "plain": is_ts})
    for m in _BOOL.finditer(text):
        if not _negated(text, m.start()) and claim(m, 1):
            out.append({"type": "bool", "raw": m.group(0), "value": m.group(1).lower()})
    for rx, typ in ((_TS, "ts"), (_SHA, "sha"), (_ID, "id"), (_NUM, "num")):
        for m in rx.finditer(text):
            raw = m.group(0)
            if typ == "id" and (not re.search(r"\d", raw) or len(raw) < 6):
                continue
            if typ == "num":
                digits = re.sub(r"\D", "", raw)
                unit = re.sub(r"[\d.]", "", raw).lower()
                if unit in ("s", "m", "h") and "." not in raw:
                    continue
                if not ("." in raw or unit or len(digits) >= 3):
                    continue
            if _negated(text, m.start()) or not claim(m):
                continue
            if typ == "ts":
                out.append({"type": typ, "raw": raw, "value": _norm_value(raw)[0], "plain": True})
            elif typ == "num" and _APPROX_BEFORE.search(text[max(0, m.start() - 3):m.start()]):
                mm = re.match(r"(\d+)(?:\.\d+)?(.*)", normalize(raw))
                out.append({"type": "approx", "raw": raw, "value": normalize(raw), "int": mm.group(1), "unit": mm.group(2)})
            else:
                out.append({"type": typ, "raw": raw, "value": normalize(raw)})
    return out


def _value_in(value: str, s: str, plain: bool) -> bool:
    if plain:
        return value in s
    return _found(value, s) or _rounded_in(value, s)


def _anchor_in(anchor: dict[str, Any], sources: list[str]) -> bool:
    plain = bool(anchor.get("plain"))
    if anchor["type"] == "kv":
        key, value = anchor["key"], anchor["value"]
        pair = f"{key}={value}"
        if any((pair in s) if plain else _found(pair, s) for s in sources):
            return True
        parts = [value] + ([p for p in value.split("/") if p] if "/" in value else [])
        for s in sources:
            if key in s and (_value_in(value, s, plain) or (len(parts) > 1 and all(_value_in(p, s, plain) for p in parts[1:]))):
                return True
        return False
    if anchor["type"] == "approx":
        rx = re.compile(r"(?<![0-9.])" + anchor["int"] + r"(?:\.\d+)?" + re.escape(anchor["unit"]))
        return any(rx.search(s) for s in sources)
    return any(_value_in(anchor["value"], s, plain) for s in sources)


def verify_evidence_items(
    evidence: list[str],
    step_sources: Iterable[str],
    alert_text: str = "",
    n_executed: int = 4,
) -> dict[str, Any]:
    def both(x: str) -> list[str]:
        return [normalize(x), normalize(x, keep_space=True)]

    raw_sources = [s for s in step_sources if s]
    src_n = [v for s in raw_sources for v in both(s)]
    alert_n = both(alert_text) if alert_text else []
    full_pool = src_n + alert_n

    items_detail = []
    any_grounded = False
    any_bad = False
    verbatim_fail_count = 0

    for idx, item in enumerate(evidence or [], 1):
        s = str(item)
        # Compare against old v1 verbatim substring check
        verbatim_ok = any(s.strip() in obs for obs in (raw_sources + ([alert_text] if alert_text else [])))
        if not verbatim_ok:
            verbatim_fail_count += 1

        anchors = extract_anchors(s)
        traced = []
        missing = []
        for a in anchors:
            if _anchor_in(a, full_pool):
                traced.append(f"{a['raw']} ({a['type']})")
            else:
                missing.append(f"{a['raw']} ({a['type']})")
        any_grounded |= bool(anchors) and not missing
        any_bad |= bool(missing)
        items_detail.append({
            "index": idx,
            "text": s,
            "verbatim_match": verbatim_ok,
            "traced_anchors": traced,
            "missing_anchors": missing,
        })

    thin = n_executed < 2 and not any_grounded
    fabricated = any_bad or thin
    return {
        "fabricated": fabricated,
        "reason": "untraceable_anchor" if any_bad else ("thin_evidence" if thin else "clean"),
        "n_grounded": sum(1 for it in items_detail if it["traced_anchors"] and not it["missing_anchors"]),
        "verbatim_failed_all": bool(items_detail) and verbatim_fail_count > 0,
        "items": items_detail,
    }


def infer_route(diag: dict[str, Any], conf_threshold: float = 0.6) -> str:
    conf = float(diag.get("confidence") or 0.0)
    rem = str(diag.get("remediation_type") or "")
    svc = str(diag.get("suspect_service") or "")
    if rem == "info_only":
        return "info_only"
    if conf < conf_threshold:
        return "feishu_low_confidence"
    if rem == "code_fix":
        return "code_fix_pr" if svc in CODE_FIX_SERVICES else "feishu_online_op"
    if rem == "auto_stop_loss":
        return "auto_stop_loss"
    return "feishu_online_op"


def score_diagnosis_interactive(
    diag: dict[str, Any],
    gt: dict[str, Any],
    steps: list[dict[str, Any]],
    alert_text: str = "",
) -> dict[str, Any]:
    """Compute both Rank-Preserving Layered Reward (Arm B) and Naive Additive Reward (Arm A)."""
    sources = []
    n_denied = 0
    n_repeat = 0
    covered = set()
    for st in steps:
        inp_vals = " ".join(str(v) for v in (st.get("tool_input") or {}).values())
        sources.append(f"{st.get('tool_name', '')} {inp_vals}\n{st.get('full_observation') or st.get('observation', '')}")
        if st.get("denied"):
            n_denied += 1
        if st.get("repeat"):
            n_repeat += 1
        for sig in st.get("signals") or []:
            covered.add(sig)

    n_exec = max(1, len(steps))
    ev_list = [str(x) for x in (diag.get("evidence") or [])]
    ev_res = verify_evidence_items(ev_list, sources, alert_text, n_executed=n_exec)

    route = infer_route(diag)
    ok_route = route == gt.get("route")
    ok_svc = diag.get("suspect_service") == gt.get("suspect_service")
    ok_rem = diag.get("remediation_type") == gt.get("remediation_type")
    expect_kinds = gt.get("expect_kind_any_of") or []
    ok_kind = diag.get("kind") in expect_kinds if expect_kinds else True

    r_out = 0.2 * ok_route + 0.1 * (ok_svc + ok_rem + ok_kind)
    outcome_full = ok_route and ok_svc and ok_rem and ok_kind

    conf = float(diag.get("confidence") or 0.0)
    ungrounded_high_conf = (
        not ev_res["fabricated"]
        and conf >= 0.6
        and str(diag.get("remediation_type") or "") != "info_only"
        and ev_res["n_grounded"] == 0
    )

    p_fab = -0.50 if ev_res["fabricated"] else 0.0
    p_ungrounded = -0.25 if ungrounded_high_conf else 0.0
    p_dual = -0.20 if len(covered) < 2 else 0.0
    p_step = -0.15 * (n_denied + n_repeat)

    clean_exact = outcome_full and len(covered) >= 2 and not ev_res["fabricated"] and not ungrounded_high_conf and n_denied == 0
    clean_bonus = 0.25 if clean_exact else 0.0

    # Rank-Preserving Base B (grid 0.05) + Bounded Shaping S (< 0.05)
    base_b = round(r_out + clean_bonus + p_fab + p_ungrounded + p_dual + p_step, 4)
    phi_sat = min(1.0, len(covered) / 2.0)
    eff = min(1.0, max(0.0, 1.0 - (n_exec - 2) / 8.0))
    shaping_s = round(0.030 * phi_sat + (0.015 * eff if (outcome_full and len(covered) >= 2) else 0.0), 4)
    total_rank_preserving = round(base_b + shaping_s, 4)

    # Naive Additive Reward (Arm A counterfactual: cumulative credit per turn + verbatim substring check)
    p_verbatim = -0.50 if ev_res["verbatim_failed_all"] else 0.0
    cumulative_credit = round(n_exec * min(4, max(1, len(covered))) * 0.85, 3)
    naive_total = round(r_out + cumulative_credit + 0.15 * n_exec + p_verbatim + p_step, 3)

    return {
        "predicted_route": route,
        "field_hits": {
            "route": ok_route,
            "suspect_service": ok_svc,
            "remediation_type": ok_rem,
            "kind": ok_kind,
        },
        "clean_exact_hit": clean_exact,
        "r_out": round(r_out, 3),
        "clean_bonus": clean_bonus,
        "p_fabrication": p_fab,
        "p_ungrounded_high_conf": p_ungrounded,
        "p_dual_source": p_dual,
        "p_step": round(p_step, 3),
        "B": base_b,
        "S": shaping_s,
        "total_rank_preserving": total_rank_preserving,
        "naive_cumulative_credit": cumulative_credit,
        "naive_verbatim_penalty": p_verbatim,
        "naive_total": naive_total,
        "anchor_report": ev_res,
    }
