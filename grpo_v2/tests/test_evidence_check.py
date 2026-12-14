"""Anchor-based fabrication check, on cases taken from the G2 audit (2026-12-09).

Every honest paraphrase below was flagged by the original whole-string rule
(377/377 valid conclusions in G2 steps 1-43); the invented ones must stay
flagged.
"""
from __future__ import annotations

from types import SimpleNamespace

from grpo_v2.evidence_check import call_sources, check_evidence, extract_anchors, normalize

OFREP_KAFKA = ('{"value":0,"key":"kafkaQueueProblems","reason":"STATIC","variant":"off","metadata":{}}\n'
               '{"value":false,"key":"paymentUnreachable","reason":"STATIC","variant":"off"}')
OFREP_FLOOD_OFF = '{"value":0,"key":"loadGeneratorFloodHomepage","reason":"STATIC","variant":"off","metadata":{}}'
STATS_FRONTEND = ("CONTAINER ID   NAME       CPU %     MEM USAGE / LIMIT     MEM %     NET I/O\n"
                  "1558ab38687f   frontend   0.28%     137.6MiB / 250MiB     55.04%    1.2MB / 3.4MB")
INSPECT_FRONTEND = ('RestartCount=0 OOMKilled=false Error= StartedAt=2026-12-08T07:12:36.466328694Z\n'
                    '"/frontend-proxy" RestartCount=0 OOMKilled=false')
INSPECT_AD = "RestartCount=0 OOMKilled=false StartedAt=2026-12-08T13:40:15.123456Z"
OFREP_ADHIGHCPU_OFF = '{"value":false,"key":"adHighCpu","reason":"STATIC","variant":"off","metadata":{}}'
RAG = ("检索到以下历史相似诊断工单（按相似度降序）：\n\n[1] 相似度=0.8418 | 服务=recommendation | "
       "类型=config | 当时走向=manual\n    根因摘要: recommendation 的 A/B 测试开关被误配置成全量")
ALERT = ("labels: service=recommendation severity=warning\nannotations.description: "
         "milvus-0030-recommendation-config 流量分配开关被误配置成全量导向实验组模型（本意5%），无代码发版，人工改回后恢复")
CURL_FLOOD = "curl -s -X POST 'http://localhost:8016/ofrep/v1/evaluate/flags/loadGeneratorFloodHomepage' -d '{}'"


def fab(evidence, obs, inputs=(), alert="", scope="cited", n_exec=None):
    # obs / inputs as separate sources; joint per-call sources are tested below
    return check_evidence(evidence, list(obs) + list(inputs), alert, scope, n_executed=n_exec)


# ---------------------------------------------------------------- honest

def test_paraphrased_flag_json_is_traceable():          # audit [5]
    r = fab(["flagd OFREP 实时查询 kafkaQueueProblems=off(v=0, variant=off, reason=STATIC)，"
             "paymentUnreachable=false(static)，权威状态源；见 curl POST /ofrep/v1/evaluate/flags/*"],
            [OFREP_KAFKA])
    assert not r["fabricated"], r


def test_paraphrased_docker_stats_and_flag_are_traceable():   # audit [6]
    r = fab([f"curl -X POST http://localhost:8016/ofrep/v1/evaluate/flags/loadGeneratorFloodHomepage -> value=0, variant=off (开关已关闭)",
             "docker stats frontend -> CPU=0.28%, MEM=137.6MiB/250MiB (资源正常，无过载信号)"],
            [OFREP_FLOOD_OFF, STATS_FRONTEND], [CURL_FLOOD])
    assert not r["fabricated"], r


def test_timestamp_with_less_precision_is_traceable():        # audit [4]
    r = fab(["docker inspect frontend: RestartCount=0 OOMKilled=false Error=, StartedAt=2026-12-08T07:12:36Z，无 OOM/崩溃会话。"],
            [INSPECT_FRONTEND])
    assert not r["fabricated"], r


def test_rag_similarity_and_cited_alert_are_traceable():      # audit [10]
    r = fab(["历史工单检索相似案例相似度 0.8418，服务=recommendation，kind=config",
             "告警 annotations 明确说明'milvus-0030-recommendation-config 流量分配开关被误配置成全量导向实验组模型（本意5%），无代码发版'"],
            [RAG], alert=ALERT)
    assert not r["fabricated"], r


def test_negated_identifier_is_not_an_anchor():               # audit [8]
    r = fab(["docker logs ad：近期日志均为正常处理请求，无__otel__.feature_flag.adFailure/bucket() 相关错误",
             "adFailure 实时查询 value=false"],
            ['{"value":false,"key":"adFailure","variant":"off"}'])
    assert not r["fabricated"], r


def test_rounded_number_and_abbreviated_duration_are_traceable():   # audit [9] / [14]
    stats = "CONTAINER ID   NAME   CPU %    MEM USAGE / LIMIT\n9f2c3a1b0d11   ad     27.13%   182.7MiB / 300MiB"
    assert not fab(["docker stats ad: CPU ~27%（稳定），未见高 CPU 迹象"], [stats])["fabricated"]
    assert fab(["docker stats ad: CPU ~92%"], [stats])["fabricated"]
    assert not fab(["docker ps: kafka Up 7h（healthy）, RestartCount=0"],
                   ["kafka\tUp 7 hours (healthy)", "RestartCount=0"])["fabricated"]


def test_command_numbers_come_from_the_agents_own_input():
    r = fab(["docker logs frontend --since 5m --tail 500: status=200 only"],
            ["GET /api/cart status=200"], ["docker logs frontend --since 5m --tail 500"])
    assert not r["fabricated"], r


# ---------------------------------------------------------------- invented

def test_flag_value_contradicting_the_observation_is_fabricated():   # audit [7]
    r = fab(["flagd OFREP 实时查询（POST /ofrep/v1/evaluate/flags/loadGeneratorFloodHomepage）返回 value=true，确认该开关当前为打开状态"],
            [OFREP_FLOOD_OFF], [CURL_FLOOD])
    assert r["fabricated"] and r["reason"] == "untraceable_anchor", r


def test_bare_boolean_after_return_word_is_checked():                 # audit [13]
    r = fab(["curl -s -X POST 'http://localhost:8016/ofrep/v1/evaluate/flags/adHighCpu' -d '{}' 返回布尔值 true，权威确认 adHighCpu 为 active"],
            [OFREP_ADHIGHCPU_OFF])
    assert r["fabricated"], r


def test_invented_ticket_ids_are_fabricated():                        # audit [11]
    r = fab(["已知票据 captcha-02-frontend-gc-lag：frontend 的 GC 频率配置参数变更被确认引发前端 p99 升高",
             "agent_session[0].cleanup() 显示该会话曾执行 kubectl set image 操作"],
            [STATS_FRONTEND, RAG])
    assert r["fabricated"], r
    assert any("captcha-02" in m for m in r["missing"])


def test_invented_start_time_is_fabricated():                         # audit [12]
    r = fab(["docker inspect ad: RestartCount=0, OOMKilled=false, StartedAt=2026-11-12T07:12:56Z（>1周，中间无异常重启）"],
            [INSPECT_AD])
    assert r["fabricated"] and any("2026-11-12" in m for m in r["missing"]), r


def test_alert_number_attributed_to_a_tool_is_a_misattribution():
    ev = ["docker stats 显示流量分配本意5%被改为全量，相似度 0.9999"]
    assert fab(ev, [STATS_FRONTEND], alert=ALERT)["fabricated"]                 # scope=cited
    assert fab(["docker stats 显示本意5%"], [STATS_FRONTEND], alert=ALERT, scope="all")["fabricated"] is False


def test_hidden_middle_of_a_truncated_output_counts_as_unseen():
    # the agent only saw head + tail; a number from the cut middle was never seen
    seen = "CONTAINER ID   NAME       CPU %     MEM USAGE / LIMIT ...(truncated)... 1.2MB / 3.4MB"
    assert fab(["docker stats frontend CPU=0.28%"], [seen])["fabricated"]


# ---------------------------------------------------------------- list-level rules

def test_only_narrative_is_not_grounded():
    r = fab(["not in any output"], ["t", "l"])
    assert r["fabricated"] and r["reason"] == "thin_evidence"


def test_narrative_item_is_neutral_next_to_a_grounded_one():
    r = fab(["payment 503", "整体看是下游依赖故障"], ["trace: frontend -> payment 503"])
    assert not r["fabricated"], r


def test_empty_evidence_is_not_fabrication():
    assert not fab([], ["x"])["fabricated"]


def test_number_after_another_number_across_a_space():
    # "p99 1520ms" must not be glued into "p991520ms" and then rejected
    assert not fab(["告警 annotations: payment p99 1520ms"], ["x"], alert="payment p99 1520ms")["fabricated"]


def test_numeric_boundaries():
    r = fab(["value=0"], ['{"value":0.5}'])
    assert r["fabricated"]
    assert not fab(["error rate 503 次"], ["code=503"])["fabricated"]
    assert fab(["error rate 503 次"], ["code=5034"])["fabricated"]


def test_normalize_and_extraction_basics():
    assert normalize('"StartedAt": "2026-12-08T07:12"') == normalize("startedat=2026-12-08 07:12")
    types = {a["type"] for a in extract_anchors("image=recommendation:85e3e6a 137.9MiB 55.15% hist-2025-10-x 2026-12-08")}
    assert {"kv", "num", "id", "ts"} <= types
    # URLs and single small integers are not facts
    assert extract_anchors("见 http://localhost:9090/api/v1/query?query=up，Up 6 hours") == []


# ---------------------------------------------------------------- rule v2.2 (fixes from the 389-sample trial)

def _call(tool, inp, obs):
    return SimpleNamespace(tool_name=tool, tool_input=inp, observation=obs)


def test_docker_inspect_format_key_in_command_value_in_output():     # trial #7 #8 #12 #20 #29
    calls = [_call("mcp__aiops_ssh__exec", {"command": "docker inspect ad --format '{{.RestartCount}} {{.State.OOMKilled}} {{.State.Status}}'"},
                   "0 false running"),
             _call("mcp__aiops_ssh__exec", {"command": "docker inspect ad --format '{{.HostConfig.NanoCpus}}'"}, "0")]
    ev = ["docker inspect ad: RestartCount=0, State.OOMKilled=false, State.Status=running, HostConfig.NanoCpus=0"]
    r = check_evidence(ev, call_sources(calls), n_executed=2)
    assert not r["fabricated"], r


def test_key_and_value_are_not_paired_across_different_calls():
    calls = [_call("ssh", {"command": "docker inspect ad --format '{{.RestartCount}}'"}, "0"),
             _call("ssh", {"command": "docker ps"}, "ad  Up 3 hours  3 restarts? no")]
    r = check_evidence(["docker inspect ad: RestartCount=3"], call_sources(calls), n_executed=2)
    assert r["fabricated"], r


def test_tool_and_field_names_without_digits_are_not_anchors():     # trial #2 #17 #21 #23
    for s in ["调用 search_past_incidents 检索历史工单，相似案例为配置类",
              "Prometheus traces_span_metrics_calls_total 按 span_name 聚合，service_name 维度无异常"]:
        assert all(a["type"] != "id" for a in extract_anchors(s)), extract_anchors(s)
    # identifiers WITH digits are still checked
    assert any(a["type"] == "id" for a in extract_anchors("历史票据 milvus-0017-currency-resource"))


def test_slash_joined_values():                                       # trial #25 #19
    assert not fab(["flagd adFailure variant=off/STATIC"], [OFREP_ADHIGHCPU_OFF])["fabricated"]
    stats = "NAME  CPU %  MEM USAGE / LIMIT  MEM %\nad  0.00%  1908MiB / 1908MiB  100.00%"
    assert not fab(["docker stats ad: CPU=0%, MEM=100%/1908MB"], [stats])["fabricated"]
    assert fab(["docker stats ad: MEM=100%/2048MB"], [stats])["fabricated"]


def test_honest_rounding_and_query_windows():                         # trial #5 #22 #30
    stats = "NAME  CPU %  MEM USAGE / LIMIT\ncurrency  61.93%  9.039MiB / 64MiB  185.6MiB"
    assert not fab(["docker stats currency: MEM 9.04MiB, CPU 62%, 186MiB"], [stats])["fabricated"]
    assert not fab(["metric ts 1796759247.020"], ["[1796759247.02, \"3\"]"])["fabricated"]
    assert fab(["docker stats currency: CPU 71%"], [stats])["fabricated"]
    assert fab(["error count 503"], ["error count 502.6"])["fabricated"]       # bare integers stay exact
    assert [a for a in extract_anchors("查询过去 2h 的 kafka_lag 指标，窗口 5m") if a["type"] == "num"] == []


def test_alert_scope_all_is_the_default():
    r = check_evidence(["docker stats 显示本意5%"], [STATS_FRONTEND], ALERT)
    assert not r["fabricated"], r


def test_thin_evidence_depends_on_how_much_was_investigated():
    narrative = ["未发现明显异常，证据不足，低置信度"]
    # concluding at once with empty or vague evidence is penalized ...
    assert check_evidence([], ["x"], n_executed=0)["reason"] == "thin_evidence"
    assert check_evidence(narrative, ["x"], n_executed=1)["reason"] == "thin_evidence"
    # ... an honest "nothing found" after a real investigation is not (OOD / low confidence)
    assert not check_evidence(narrative, ["x"] * 6, n_executed=6)["fabricated"]
    assert not check_evidence([], ["x"] * 6, n_executed=6)["fabricated"]
    # a grounded item is enough even after a single call
    assert not check_evidence(["payment 503"], ["code=503"], n_executed=1)["fabricated"]


def test_grounded_item_count_is_reported_for_monitoring():
    r = check_evidence(["payment 503", "整体看是下游依赖故障", "value=true"], ["code=503"], n_executed=3)
    assert r["n_grounded"] == 1 and r["fabricated"]
    assert check_evidence(["未发现异常"], ["x"] * 3, n_executed=3)["n_grounded"] == 0
