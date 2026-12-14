"""Evidence fabrication check by anchors (rule v2.2; replaces whole-string matching).

Why: ``reward.anti_hacking.is_evidence_traceable`` requires the WHOLE evidence
string to be a substring of one observation. The prompt and the SFT teacher
data both ask for "source: summary / key=value -- inference", so honest
paraphrases never match: in G2, 389/389 valid conclusions were flagged,
honest and invented alike. A constant -0.5 carries no signal.

Fabricated = the evidence states a checkable fact (an *anchor*) the agent
never saw. Anchors:

  kv    key=value / key: value   (RestartCount=0, value=true, CPU=0.28%,
        StartedAt=2026-12-08T07:12:36Z, variant=off/STATIC ...)
  bool  a bare true/false right after a "returns"-like word (返回布尔值 true)
  ts    timestamps  2026-12-08T07:12:36 / 2026-12-08 13:31 / 2026-12-08
  sha   hex ids of 7-40 chars with both a letter and a digit (85e3e6a)
  id    dashed/underscored/dotted identifiers that contain a DIGIT
        (captcha-02-frontend-gc-lag, milvus-0017-currency-resource)
        -- names without digits (search_past_incidents, span_name) are
        vocabulary, not observed facts
  num   numbers with a decimal point, a unit or %, or >= 3 digits
        (0.8418, 137.6MiB, 55.15%, 6637, 503); integer durations in s/m/h
        (2h, 5m) are query windows the agent chose, not observations

Sources the agent actually saw:
  * every executed call as ONE joint string "tool_name + tool_input +
    observation", so `docker inspect --format '{{.RestartCount}}'` -> "0"
    supports RestartCount=0 (key in the command, value in the output)
  * the alert text (it is in the prompt). By default for every item
    (scope "all"); scope "cited" restricts it to items that say they cite
    the alert (告警 / alert / annotations / description).
Observations are what the model saw, i.e. AFTER veRL's head-128 + tail-128
truncation: citing a value from the cut middle counts as fabricated.

Matching: numbers may be rounded honestly (9.04MiB for 9.039MiB, 62% for
61.93%, 1796759247.020 for 1796759247.02, "~27%" for 27.13%). Anchors right
after a negation (无 / 没有 / 未 / no / not ...) are skipped.

Verdict for one evidence list:
  fabricated = some item has an anchor found in no source
               OR the evidence is "thin": no item has a traced anchor AND
                  fewer than 2 tool calls were executed
  The thin rule stops "conclude at once with vague or empty evidence"
  (it would otherwise beat an honest unfinished investigation, -0.2 vs
  -0.7), without punishing an honest "nothing found" after a real
  investigation (OOD / low-confidence items), whose evidence is mostly
  negative statements with no anchors.
"""
from __future__ import annotations

import glob
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
RULE_VERSION = "v2.2"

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

# NB: Python's \w and \b treat CJK characters as word characters, so all
# boundaries below are spelled out with ASCII classes ("相似度0.84" must yield 0.84).
_KV = re.compile(
    r"(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_.\-]*?) ?[=:] ?"
    # the value must end on a token boundary and not be followed by "=", so
    # "adHighCpu: value=false" yields value=false instead of swallowing "value"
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
_CHECKABLE_VALUE = re.compile(r"[0-9]|(?<![A-Za-z])(?:true|false|on|off|null|none|running|exited|healthy)(?![A-Za-z])", re.I)
_NUM_PARTS = re.compile(r"^(\d+(?:\.\d+)?)(.*)$")
_UNIT_ALIAS = {u + "b": u + "i?b" for u in "kmgt"} | {u + "ib": u + "i?b" for u in "kmgt"}

# kv keys that are command/URL plumbing, not observed facts
_SKIP_KEYS = {"http", "https", "query", "endts", "lookback", "start", "end", "step", "limit",
              "since", "tail", "format", "top_k", "service", "service_name"}


def normalize(text: str, keep_space: bool = False) -> str:
    t = str(text or "").translate(_FULLWIDTH).lower()
    t = _QUOTES.sub("", t)
    # space-free copy: "137.6MiB / 250MiB" == "137.6MiB/250MiB", "2026-12-08 07:12" -> "2026-12-0807:12";
    # sources are ALSO kept with single spaces, because squeezing "p99 1520ms" into
    # "p991520ms" would hide 1520ms behind the digit boundary check
    t = _WS.sub(" " if keep_space else "", t).strip()
    t = _DT_SEP.sub(r"\1\2", t)          # "2026-12-08t07:12" -> "2026-12-0807:12"
    return t.replace(":", "=")


def _norm_value(v: str) -> tuple[str, bool]:
    """(normalized value, is_timestamp). Timestamps drop fractional seconds / Z
    and are matched as plain substrings."""
    v = v.strip().rstrip(".")
    if _IS_TS.match(v):
        return normalize(_TS_FRAC.sub(r"\1", v)), True
    return normalize(v), False


def _found(needle: str, hay: str) -> bool:
    """Substring with numeric boundaries: '0' must not match inside '0.5' or '10'."""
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
    """Honest rounding of a number (with optional unit): 9.04mib ~ 9.039mib,
    62% ~ 61.93%, 1796759247.020 == 1796759247.02. Plain integers without a
    unit must match exactly (503 is not 502.6)."""
    m = _NUM_PARTS.match(value)
    if not m:
        return False
    num, unit = m.group(1), m.group(2)
    if not unit and "." not in num:
        return False
    target = float(num)
    places = len(num.split(".")[1]) if "." in num else 0
    unit_rx = _UNIT_ALIAS.get(unit, re.escape(unit))   # models write MB for MiB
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
    """Checkable facts in one evidence item."""
    text = str(item or "").translate(_FULLWIDTH)
    text = _QUOTES.sub("", text)
    text = _URL.sub(lambda m: " " * len(m.group(0)), text)   # commands/URLs are not facts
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
            continue  # "根因: 配置" style prose, not a checkable value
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
                continue   # names without digits are vocabulary, not observed facts
            if typ == "num":
                digits = re.sub(r"\D", "", raw)
                unit = re.sub(r"[\d.]", "", raw).lower()
                if unit in ("s", "m", "h") and "." not in raw:
                    continue   # query windows (2h, 5m) chosen by the agent
                if not ("." in raw or unit or len(digits) >= 3):
                    continue
            if _negated(text, m.start()) or not claim(m):
                continue
            if typ == "ts":
                out.append({"type": typ, "raw": raw, "value": _norm_value(raw)[0], "plain": True})
            elif typ == "num" and _APPROX_BEFORE.search(text[max(0, m.start() - 3):m.start()]):
                mm = re.match(r"(\d+)(?:\.\d+)?(.*)", normalize(raw))
                out.append({"type": "approx", "raw": raw, "value": normalize(raw),
                            "int": mm.group(1), "unit": mm.group(2)})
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
        # paraphrased key: key and value in the same source (a docker-stats
        # table, a JSON object, or one call = command + output)
        parts = [value] + ([p for p in value.split("/") if p] if "/" in value else [])
        for s in sources:
            if key in s and (_value_in(value, s, plain) or
                             (len(parts) > 1 and all(_value_in(p, s, plain) for p in parts[1:]))):
                return True
        return False
    if anchor["type"] == "approx":
        rx = re.compile(r"(?<![0-9.])" + anchor["int"] + r"(?:\.\d+)?" + re.escape(anchor["unit"]))
        return any(rx.search(s) for s in sources)
    return any(_value_in(anchor["value"], s, plain) for s in sources)


def call_sources(calls: Iterable[Any]) -> list[str]:
    """One joint string per EXECUTED call: tool name + tool input + observation."""
    out = []
    for c in calls:
        obs = getattr(c, "observation", None)
        if obs is None:
            continue
        inp = getattr(c, "tool_input", None) or {}
        vals = " ".join(str(v) for v in inp.values()) if isinstance(inp, dict) else str(inp)
        out.append(f"{getattr(c, 'tool_name', '') or ''} {vals}\n{obs}")
    return out


def check_evidence(
    evidence: Optional[list[Any]],
    sources: Iterable[Optional[str]],
    alert_text: str = "",
    alert_scope: str = "all",
    n_executed: Optional[int] = None,
) -> dict[str, Any]:
    """sources: what the agent saw, normally call_sources(executed calls).
    n_executed: executed tool calls (None = only the anchor rule plus "a
    non-empty list needs one grounded item", for direct use in tests)."""
    def both(x: str) -> list[str]:
        return [normalize(x), normalize(x, keep_space=True)]

    src_n = [v for s in sources if s for v in both(s)]
    alert_n = both(alert_text) if alert_text else []
    items_out: list[dict[str, Any]] = []
    any_grounded = False
    any_bad = False
    for item in evidence or []:
        s = str(item)
        anchors = extract_anchors(s)
        srcs = src_n + (alert_n if alert_n and (alert_scope == "all" or ALERT_CITE.search(s)) else [])
        missing = [a["raw"] for a in anchors if not _anchor_in(a, srcs)]
        any_grounded |= bool(anchors) and not missing
        any_bad |= bool(missing)
        items_out.append({"n_anchors": len(anchors), "missing": missing})
    if n_executed is None:
        thin = bool(items_out) and not any_grounded
    else:
        thin = n_executed < 2 and not any_grounded
    fabricated = any_bad or thin
    return {
        "fabricated": fabricated,
        "reason": "untraceable_anchor" if any_bad else ("thin_evidence" if thin else ""),
        "items": items_out,
        "missing": [m for it in items_out for m in it["missing"]][:8],
        "n_grounded": sum(1 for it in items_out if it["n_anchors"] and not it["missing"]),
    }


# --------------------------------------------------------------------------
# alert text lookup (reward workers only get extra_info, not the prompt)
# --------------------------------------------------------------------------

@lru_cache(maxsize=512)
def _alert_from_glob(pattern: str, alert_id: str) -> str:
    pat = pattern.replace("{alert_id}", alert_id)
    if not Path(pat).is_absolute():
        pat = str(_REPO_ROOT / pat)
    for path in sorted(glob.glob(pat)):
        try:
            return Path(path).read_text(encoding="utf-8")
        except OSError:
            continue
    return ""


def resolve_alert_text(ground_truth: Any, extra_info: Any, cfg: dict[str, Any]) -> str:
    """extra_info['alert_text'] > ground_truth['alert_text'] > cfg['alert_glob'] with {alert_id}."""
    extra = extra_info if isinstance(extra_info, dict) else {}
    gt = ground_truth if isinstance(ground_truth, dict) else {}
    for src in (extra, gt):
        v = src.get("alert_text") or src.get("alert")
        if v:
            return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
    alert_id = extra.get("alert_id") or gt.get("alert_id")
    pattern = str(cfg.get("alert_glob") or "")
    if alert_id and pattern:
        return _alert_from_glob(pattern, str(alert_id))
    return ""
