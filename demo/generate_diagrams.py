"""Generate crisp, GitHub-compatible SVG diagrams for AnchorOps-RL using standard RL/LLM terminology."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


SYSTEM_ARCH_SVG = r"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 660" width="1240" height="660" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'PingFang SC', 'Microsoft YaHei', sans-serif">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0B1120"/>
      <stop offset="100%" stop-color="#111827"/>
    </linearGradient>
    <linearGradient id="gpuCard" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#172554" stop-opacity="0.75"/>
      <stop offset="100%" stop-color="#0F172A" stop-opacity="0.9"/>
    </linearGradient>
    <linearGradient id="bridgeCard" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#1E1B4B" stop-opacity="0.75"/>
      <stop offset="100%" stop-color="#0F172A" stop-opacity="0.9"/>
    </linearGradient>
    <linearGradient id="envCard" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#064E3B" stop-opacity="0.65"/>
      <stop offset="100%" stop-color="#0F172A" stop-opacity="0.9"/>
    </linearGradient>
    <marker id="arrowBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#38BDF8"/>
    </marker>
    <marker id="arrowGreen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#34D399"/>
    </marker>
    <marker id="arrowAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#FBBF24"/>
    </marker>
  </defs>

  <!-- Main Canvas -->
  <rect width="1240" height="660" rx="16" fill="url(#bgGrad)" stroke="#1E293B" stroke-width="2"/>

  <!-- Header -->
  <text x="40" y="46" fill="#F8FAFC" font-size="22" font-weight="700">AnchorOps-RL: Single-A800 Agentic RL Architecture on a 28-Container Microservice Cluster</text>
  <text x="40" y="72" fill="#94A3B8" font-size="13.5">Qwen3.5-9B Multi-Turn Tool Agent · Rule-Based Verifiable Reward (RLVR) · Multi-Turn SFT → GRPO → Rejection Sampling (RFT)</text>

  <!-- Status Pills Top Right -->
  <rect x="855" y="24" width="174" height="28" rx="14" fill="#065F46" stroke="#10B981" stroke-width="1"/>
  <text x="942" y="42" fill="#ECFDF5" font-size="12" font-weight="600" text-anchor="middle">4-Field Pass@1: 23.0% → 55.3%</text>
  <rect x="1039" y="24" width="168" height="28" rx="14" fill="#1E3A8A" stroke="#3B82F6" stroke-width="1"/>
  <text x="1123" y="42" fill="#EFF6FF" font-size="12" font-weight="600" text-anchor="middle">Service: 84.9% · 0% Miss</text>

  <!-- ================= ZONE 1: SINGLE A800 GPU ================= -->
  <rect x="32" y="96" width="380" height="410" rx="14" fill="url(#gpuCard)" stroke="#3B82F6" stroke-width="1.5"/>
  <rect x="48" y="112" width="160" height="24" rx="6" fill="#1D4ED8"/>
  <text x="128" y="128" fill="#FFFFFF" font-size="12" font-weight="700" text-anchor="middle">GPU HOST · 1×A800 (80GB)</text>
  <text x="220" y="128" fill="#93C5FD" font-size="12" font-weight="600">veRL + vLLM Colocate</text>

  <!-- Policy Backbone -->
  <rect x="50" y="150" width="344" height="92" rx="10" fill="#0F172A" stroke="#334155" stroke-width="1.2"/>
  <text x="66" y="173" fill="#38BDF8" font-size="14" font-weight="700">Qwen3.5-9B Policy (Text-Only Backbone)</text>
  <text x="66" y="195" fill="#CBD5E1" font-size="12">• Remove ViT Visual Tower: saves ~6 GB VRAM</text>
  <text x="66" y="214" fill="#CBD5E1" font-size="12">• All 12 Linear Layers LoRA (r=16, α=32): 4 Full-Attn</text>
  <text x="76" y="231" fill="#94A3B8" font-size="11.5">+ 5 GatedDeltaNet Linear-Attn + 3 MLP projections</text>

  <!-- Multi-Turn Engine -->
  <rect x="50" y="256" width="344" height="106" rx="10" fill="#0F172A" stroke="#334155" stroke-width="1.2"/>
  <text x="66" y="279" fill="#60A5FA" font-size="14" font-weight="700">Colocated Multi-Turn Rollout &amp; FSDP2</text>
  <text x="66" y="301" fill="#CBD5E1" font-size="12">• vLLM tool_agent loop (max_len=16384, util=0.30)</text>
  <text x="66" y="320" fill="#CBD5E1" font-size="12">• FSDP2 bf16 param offload + remove_padding</text>
  <text x="66" y="339" fill="#CBD5E1" font-size="12">• Dedicated user-turn wrap-up message (90.3% valid)</text>

  <!-- Reward & Advantage -->
  <rect x="50" y="376" width="344" height="112" rx="10" fill="#172033" stroke="#F59E0B" stroke-width="1.3"/>
  <text x="66" y="399" fill="#FBBF24" font-size="14" font-weight="700">Verifiable Reward (GRPO) &amp; RFT Filtering</text>
  <text x="66" y="421" fill="#E2E8F0" font-size="12">• Outcome-dominated: R = O + clip(P, -c, c), 2c &lt; Δ</text>
  <text x="66" y="440" fill="#E2E8F0" font-size="12">• Tool-grounded key-field fact check (kv/num/ts/id)</text>
  <text x="66" y="459" fill="#E2E8F0" font-size="12">• RFT sampling: 3,696 RL rollouts → 64 verified traces</text>
  <text x="76" y="476" fill="#94A3B8" font-size="11.5">(0 hallucination, 0 unauthorized ops, 25 unseen alerts)</text>

  <!-- ================= ZONE 2: SAFETY & ISOLATION BRIDGE ================= -->
  <rect x="448" y="96" width="336" height="410" rx="14" fill="url(#bridgeCard)" stroke="#8B5CF6" stroke-width="1.5"/>
  <rect x="464" y="112" width="210" height="24" rx="6" fill="#6D28D9"/>
  <text x="569" y="128" fill="#FFFFFF" font-size="12" font-weight="700" text-anchor="middle">TOOL GUARD &amp; LOG ISOLATION</text>

  <!-- RealHookRoutedTool -->
  <rect x="466" y="150" width="300" height="106" rx="10" fill="#0F172A" stroke="#4C1D95" stroke-width="1.2"/>
  <text x="482" y="173" fill="#C4B5FD" font-size="14" font-weight="700">Production PreToolUse Safety Hook</text>
  <text x="482" y="195" fill="#CBD5E1" font-size="12">• Reuses online guard_diagnose_ops rules</text>
  <text x="482" y="214" fill="#CBD5E1" font-size="12">• Whitelists read-only Bash / Read / Grep / Glob</text>
  <text x="482" y="233" fill="#FCA5A5" font-size="12">• Blocks unsafe commands (-0.15 step penalty)</text>

  <!-- T0 Timestamp Isolation -->
  <rect x="466" y="270" width="300" height="108" rx="10" fill="#0F172A" stroke="#4C1D95" stroke-width="1.2"/>
  <text x="482" y="293" fill="#A78BFA" font-size="14" font-weight="700">Injection-Time (T0) Window Isolation</text>
  <text x="482" y="315" fill="#CBD5E1" font-size="12">• Shared fault injection per GRPO group (G=8)</text>
  <text x="482" y="334" fill="#CBD5E1" font-size="12">• Filters container logs &amp; traces to t ≥ T0</text>
  <text x="482" y="353" fill="#CBD5E1" font-size="12">• Prevents cross-alert leakage on shared pods</text>

  <!-- SSH + Warm RAG -->
  <rect x="466" y="392" width="300" height="96" rx="10" fill="#0F172A" stroke="#4C1D95" stroke-width="1.2"/>
  <text x="482" y="415" fill="#DDD6FE" font-size="14" font-weight="700">SSH Tunnel &amp; Incident RAG Service</text>
  <text x="482" y="437" fill="#CBD5E1" font-size="12">• Keepalive SSH execution to remote container host</text>
  <text x="482" y="456" fill="#CBD5E1" font-size="12">• Pre-warmed Milvus + BGE-m3 ticket search</text>
  <text x="482" y="473" fill="#94A3B8" font-size="11.5">RAG index isolated from held-out evaluation set</text>

  <!-- ================= ZONE 3: LIVE 28-CONTAINER TARGET ================= -->
  <rect x="820" y="96" width="388" height="410" rx="14" fill="url(#envCard)" stroke="#10B981" stroke-width="1.5"/>
  <rect x="836" y="112" width="246" height="24" rx="6" fill="#047857"/>
  <text x="959" y="128" fill="#FFFFFF" font-size="12" font-weight="700" text-anchor="middle">LIVE ENV · 28 DOCKER CONTAINERS</text>

  <!-- Microservices -->
  <rect x="838" y="150" width="352" height="114" rx="10" fill="#0F172A" stroke="#065F46" stroke-width="1.2"/>
  <text x="854" y="173" fill="#34D399" font-size="14" font-weight="700">OpenTelemetry Astronomy Shop</text>
  <text x="854" y="195" fill="#CBD5E1" font-size="12">• Services: frontend · cart · checkout · payment</text>
  <text x="854" y="214" fill="#CBD5E1" font-size="12">• Dependencies: kafka · product-catalog · currency · ad</text>
  <text x="854" y="233" fill="#CBD5E1" font-size="12">• Scenarios: flagd faults, resource bottlenecks,</text>
  <text x="864" y="250" fill="#94A3B8" font-size="11.5">config drift, code regressions, &amp; healthy/OOD controls</text>

  <!-- 6 Telemetry Signals -->
  <rect x="838" y="278" width="352" height="98" rx="10" fill="#0F172A" stroke="#065F46" stroke-width="1.2"/>
  <text x="854" y="301" fill="#6EE7B7" font-size="14" font-weight="700">Multi-Source Observability Signals</text>
  <text x="854" y="323" fill="#CBD5E1" font-size="12">• Container logs &amp; docker inspect / stats</text>
  <text x="854" y="342" fill="#CBD5E1" font-size="12">• Prometheus metrics &amp; Jaeger distributed traces</text>
  <text x="854" y="361" fill="#CBD5E1" font-size="12">• Git history &amp; historical incident tickets</text>

  <!-- Benchmark Box -->
  <rect x="838" y="390" width="352" height="98" rx="10" fill="#091E1A" stroke="#10B981" stroke-width="1.2"/>
  <text x="854" y="413" fill="#A7F3D0" font-size="14" font-weight="700">Held-Out Live Evaluation Set (31 Alerts)</text>
  <text x="854" y="435" fill="#E2E8F0" font-size="12">• 19 real fault scenarios + 12 healthy/OOD controls</text>
  <text x="854" y="454" fill="#E2E8F0" font-size="12">• × 8 live rollouts = 248 trajectories per model</text>
  <text x="854" y="473" fill="#94A3B8" font-size="11.5">• Paired Bootstrap 95% confidence intervals (2,000×)</text>

  <!--Arrows between zones -->
  <line x1="412" y1="295" x2="444" y2="295" stroke="#38BDF8" stroke-width="2.5" marker-end="url(#arrowBlue)"/>
  <line x1="446" y1="325" x2="414" y2="325" stroke="#34D399" stroke-width="2.5" marker-end="url(#arrowGreen)"/>
  <line x1="784" y1="295" x2="816" y2="295" stroke="#38BDF8" stroke-width="2.5" marker-end="url(#arrowBlue)"/>
  <line x1="818" y1="325" x2="786" y2="325" stroke="#34D399" stroke-width="2.5" marker-end="url(#arrowGreen)"/>

  <!-- ================= BOTTOM BAR: PRODUCTION TIERED ROUTING ================= -->
  <rect x="32" y="528" width="1176" height="106" rx="14" fill="#0F172A" stroke="#334155" stroke-width="1.5"/>
  <text x="52" y="554" fill="#F8FAFC" font-size="14.2" font-weight="700">Asymmetric Online Verifiable Gate ($0.004 / Alert, 1/190 Opus Cost · 48.8% Direct Tier-1 Closure · 0.0% Silent Missed Faults)</text>

  <!-- 4 Route Pills -->
  <rect x="52" y="568" width="268" height="50" rx="9" fill="#064E3B" stroke="#10B981" stroke-width="1.2"/>
  <text x="68" y="589" fill="#6EE7B7" font-size="13" font-weight="700">1. Automated Mitigation</text>
  <text x="68" y="608" fill="#D1FAE5" font-size="11.5">Whitelisted low-risk actions + health check</text>

  <rect x="338" y="568" width="278" height="50" rx="9" fill="#1E3A8A" stroke="#3B82F6" stroke-width="1.2"/>
  <text x="354" y="589" fill="#93C5FD" font-size="13" font-weight="700">2. Feishu Human Approval</text>
  <text x="354" y="608" fill="#DBEAFE" font-size="11.5">Stateful/high-risk ops (`feishu_online_op`)</text>

  <rect x="634" y="568" width="278" height="50" rx="9" fill="#4C1D95" stroke="#A78BFA" stroke-width="1.2"/>
  <text x="650" y="589" fill="#DDD6FE" font-size="13" font-weight="700">3. Code-Fix PR Handoff</text>
  <text x="650" y="608" fill="#EDE9FE" font-size="11.5">Passes repo / commit / file (`code_fix_pr`)</text>

  <rect x="930" y="568" width="258" height="50" rx="9" fill="#1E293B" stroke="#64748B" stroke-width="1.2"/>
  <text x="946" y="589" fill="#E2E8F0" font-size="13" font-weight="700">4. Report-Only / Escalation</text>
  <text x="946" y="608" fill="#94A3B8" font-size="11.5">Healthy/OOD alert or low-confidence fallback</text>

  <!-- Connector from Policy to Bottom Routing -->
  <path d="M 222 506 L 222 525" stroke="#FBBF24" stroke-width="2.5" marker-end="url(#arrowAmber)"/>
</svg>
"""


REWARD_PIPELINE_SVG = r"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 620" width="1240" height="620" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'PingFang SC', 'Microsoft YaHei', sans-serif">
  <defs>
    <linearGradient id="bg2" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0B1120"/>
      <stop offset="100%" stop-color="#111827"/>
    </linearGradient>
    <marker id="arrRight" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#60A5FA"/>
    </marker>
    <marker id="arrGold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#FBBF24"/>
    </marker>
  </defs>

  <rect width="1240" height="620" rx="16" fill="url(#bg2)" stroke="#1E293B" stroke-width="2"/>

  <!-- Title -->
  <text x="40" y="44" fill="#F8FAFC" font-size="21" font-weight="700">Reward Hacking Diagnosis (99.2% Process Variance) &amp; Three-Stage Post-Training Pipeline</text>
  <text x="40" y="68" fill="#94A3B8" font-size="13.5">Group Variance Decomposition Var(R) = Var(O) + Var(P) + 2Cov(O,P) &amp; Held-Out 31-Alert Evaluation Progression</text>

  <!-- ================= TOP LEFT: NAIVE DENSE GRPO (REWARD HACKING) ================= -->
  <rect x="36" y="92" width="568" height="232" rx="14" fill="#1F1218" stroke="#EF4444" stroke-width="1.5"/>
  <rect x="54" y="108" width="236" height="24" rx="6" fill="#991B1B"/>
  <text x="172" y="124" fill="#FEE2E2" font-size="12" font-weight="700" text-anchor="middle">UNCLIPPED ADDITIVE REWARD (R = O + P)</text>
  <text x="304" y="124" fill="#FCA5A5" font-size="12.5" font-weight="700">Route Acc: 44.8% → 37.1% (-7.7pp)</text>

  <text x="54" y="156" fill="#F8FAFC" font-size="13.5" font-weight="600">Within-Group Variance Share (Determines GRPO Advantage):</text>
  <!-- Stacked Bar: 99.2% Process vs 0.8% Outcome -->
  <rect x="54" y="168" width="520" height="26" rx="6" fill="#334155"/>
  <rect x="54" y="168" width="512" height="26" rx="6" fill="#DC2626"/>
  <rect x="566" y="168" width="8" height="26" rx="3" fill="#10B981"/>
  <text x="305" y="185" fill="#FFFFFF" font-size="12" font-weight="700" text-anchor="middle">Process Reward Variance: 99.2% (Dominates GRPO Gradient)</text>

  <text x="54" y="218" fill="#FECACA" font-size="12.5">• 47.4% of (correct, wrong) trajectory pairs had inverted total rewards!</text>
  <text x="54" y="239" fill="#CBD5E1" font-size="12">• Issue 1: Cumulative step credit snowballs over 10+ redundant tool calls</text>
  <text x="54" y="259" fill="#CBD5E1" font-size="12">• Issue 2: Exact substring matching falsely penalized paraphrased summaries</text>
  <text x="54" y="279" fill="#CBD5E1" font-size="12">• Issue 3: Policy outputs safe "info_only" on 44.1% of real faults to farm step score</text>
  <text x="54" y="303" fill="#F87171" font-size="12" font-weight="600">Example: 10-turn wrong trace (O=0, P=20 → R=20) beats 5-turn right trace (O=1, P=6 → R=7)</text>

  <!-- ================= TOP RIGHT: OUTCOME-DOMINATED BOUNDED GRPO ================= -->
  <rect x="636" y="92" width="568" height="232" rx="14" fill="#0D231E" stroke="#10B981" stroke-width="1.5"/>
  <rect x="654" y="108" width="256" height="24" rx="6" fill="#065F46"/>
  <text x="782" y="124" fill="#D1FAE5" font-size="12" font-weight="700" text-anchor="middle">OUTCOME-DOMINATED CLIPPED REWARD</text>
  <text x="922" y="124" fill="#6EE7B7" font-size="12.5" font-weight="700">+7.3pp Recovery (95% CI [+1.6, +13.7])</text>

  <!-- Math Formula Card -->
  <rect x="654" y="146" width="530" height="48" rx="8" fill="#091916" stroke="#059669" stroke-width="1.2"/>
  <text x="919" y="176" fill="#ECFDF5" font-size="15.5" font-weight="700" text-anchor="middle" font-family="'Cambria Math', 'Times New Roman', monospace">R = R_outcome + clip(R_process, -c, +c),    2c &lt; Δ_min(R_outcome)</text>

  <text x="654" y="218" fill="#A7F3D0" font-size="12.5" font-weight="600">• Outcome Priority: O_i &gt; O_j  ⇒  R_i &gt; R_j  (Process reward cannot override outcome)</text>
  <text x="654" y="239" fill="#CBD5E1" font-size="12">• Process score only breaks ties among trajectories with equal outcome accuracy</text>
  <text x="654" y="259" fill="#CBD5E1" font-size="12">• Key-Field Fact Check: verifies kv / metrics / timestamps / IDs against tool outputs</text>
  <text x="654" y="279" fill="#CBD5E1" font-size="12">• Separates fabricated evidence (-0.50) from unsupported high-confidence claims (-0.25)</text>
  <text x="654" y="303" fill="#34D399" font-size="12" font-weight="600">Result: Solves 8 previously 0-hit unseen alerts during RL exploration → Feeds RFT</text>

  <!-- Arrow from Left to Right -->
  <line x1="606" y1="208" x2="632" y2="208" stroke="#FBBF24" stroke-width="3" marker-end="url(#arrGold)"/>

  <!-- ================= BOTTOM: END-TO-END PIPELINE & 31-ALERT BENCHMARK ================= -->
  <rect x="36" y="346" width="1168" height="248" rx="14" fill="#0F172A" stroke="#334155" stroke-width="1.5"/>
  <text x="56" y="376" fill="#F8FAFC" font-size="16" font-weight="700">Post-Training Progression on 31-Alert Held-Out Set (248 Live Container Rollouts / Model)</text>
  <text x="56" y="396" fill="#94A3B8" font-size="12.5">Aligning multi-turn SFT conversation structure and distilling multi-sample RL exploration (Pass@8) into single-shot accuracy (Pass@1)</text>

  <!-- Stage Box 1: Zero-Shot Base -->
  <rect x="54" y="416" width="206" height="154" rx="10" fill="#1E293B" stroke="#475569" stroke-width="1.2"/>
  <text x="68" y="440" fill="#94A3B8" font-size="12" font-weight="700">0 · UNTRAINED BASE</text>
  <text x="68" y="460" fill="#F8FAFC" font-size="14" font-weight="700">Qwen3.5-9B Zero-Shot</text>
  <text x="68" y="486" fill="#CBD5E1" font-size="12">• 4-Field Pass@1: 23.0%</text>
  <text x="68" y="505" fill="#CBD5E1" font-size="12">• 4-Field Pass@8: 47.4%</text>
  <text x="68" y="524" fill="#CBD5E1" font-size="12">• Service / Route: 72.4% / 33.1%</text>
  <text x="68" y="543" fill="#FCA5A5" font-size="12">• Grounded 4F:    19.1%</text>
  <text x="68" y="560" fill="#64748B" font-size="11">Avg 13.10 tool calls</text>

  <!-- Stage Box 2: Cold-Start SFT -->
  <rect x="286" y="416" width="206" height="154" rx="10" fill="#172554" stroke="#3B82F6" stroke-width="1.2"/>
  <text x="300" y="440" fill="#93C5FD" font-size="12" font-weight="700">1 · STEP-SPLIT SFT</text>
  <text x="300" y="460" fill="#F8FAFC" font-size="14" font-weight="700">Cold-Start SFT (v1)</text>
  <text x="300" y="486" fill="#CBD5E1" font-size="12">• 4-Field Pass@1: 32.2% (+9.2)</text>
  <text x="300" y="505" fill="#CBD5E1" font-size="12">• 4-Field Pass@8: 63.2%</text>
  <text x="300" y="524" fill="#CBD5E1" font-size="12">• Service / Route: 75.7% / 44.8%</text>
  <text x="300" y="543" fill="#FCD34D" font-size="11.5">• 81.9% hit turn-limit prompt</text>
  <text x="300" y="560" fill="#93C5FD" font-size="11">63 teacher traces → 667 steps</text>

  <!-- Stage Box 3: Online GRPO Exploration -->
  <rect x="518" y="416" width="214" height="154" rx="10" fill="#2E1065" stroke="#8B5CF6" stroke-width="1.2"/>
  <text x="532" y="440" fill="#C4B5FD" font-size="12" font-weight="700">2 · ONLINE AGENTIC RL</text>
  <text x="532" y="460" fill="#F8FAFC" font-size="14" font-weight="700">veRL Multi-Turn GRPO</text>
  <text x="532" y="486" fill="#E2E8F0" font-size="12">• 41 alerts (28 without demos)</text>
  <text x="532" y="505" fill="#E2E8F0" font-size="12">• 3,696 live pod trajectories</text>
  <text x="532" y="524" fill="#A7F3D0" font-size="12">• Solves 35/41 train alerts</text>
  <text x="532" y="543" fill="#DDD6FE" font-size="11.5">• Rejection sampling filter:</text>
  <text x="532" y="560" fill="#C4B5FD" font-size="11">64 verified traces (25 unseen)</text>

  <!-- Stage Box 4: Native Multi-Turn SFT -->
  <rect x="758" y="416" width="196" height="154" rx="10" fill="#1E3A8A" stroke="#60A5FA" stroke-width="1.2"/>
  <text x="772" y="440" fill="#93C5FD" font-size="12" font-weight="700">3A · MULTI-TURN SFT</text>
  <text x="772" y="460" fill="#F8FAFC" font-size="14" font-weight="700">Native Multi-Turn SFT</text>
  <text x="772" y="486" fill="#CBD5E1" font-size="12">• 4-Field Pass@1: 48.7% (+16.4)</text>
  <text x="772" y="505" fill="#93C5FD" font-size="12" font-weight="700">• Route Acc: 59.7% (+14.9)</text>
  <text x="772" y="524" fill="#6EE7B7" font-size="12">• Self-stop rate: 62.1%</text>
  <text x="772" y="543" fill="#CBD5E1" font-size="11.5">• Grounded 4F: 35.5%</text>
  <text x="772" y="560" fill="#93C5FD" font-size="11">Same 63 traces, 16k context</text>

  <!-- Stage Box 5: Final RFT -->
  <rect x="980" y="412" width="206" height="162" rx="10" fill="#064E3B" stroke="#10B981" stroke-width="2"/>
  <text x="994" y="438" fill="#6EE7B7" font-size="12" font-weight="700">3B · FINAL RFT MODEL</text>
  <text x="994" y="458" fill="#FFFFFF" font-size="14.5" font-weight="700">Multi-Turn RFT (63 + 64)</text>
  <text x="994" y="484" fill="#ECFDF5" font-size="12.2" font-weight="700">• 4-Field Pass@1: 55.3% (+32.2)</text>
  <text x="994" y="503" fill="#ECFDF5" font-size="12.2" font-weight="700">• 4-Field Pass@8: 78.9%</text>
  <text x="994" y="522" fill="#D1FAE5" font-size="11.8">• Service: 84.9% · Kind: 92.8%</text>
  <text x="994" y="541" fill="#A7F3D0" font-size="11.8">• Grounded 4F: 44.1% (+25.0)</text>
  <text x="994" y="560" fill="#6EE7B7" font-size="11.2">Gated: 48.8% closed · 0% miss</text>

  <!-- Arrows connecting stages -->
  <line x1="260" y1="493" x2="282" y2="493" stroke="#60A5FA" stroke-width="2.2" marker-end="url(#arrRight)"/>
  <line x1="492" y1="493" x2="514" y2="493" stroke="#60A5FA" stroke-width="2.2" marker-end="url(#arrRight)"/>
  <line x1="732" y1="493" x2="754" y2="493" stroke="#60A5FA" stroke-width="2.2" marker-end="url(#arrRight)"/>
  <line x1="954" y1="493" x2="976" y2="493" stroke="#FBBF24" stroke-width="2.5" marker-end="url(#arrGold)"/>
</svg>
"""


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in (
        ("system_architecture.svg", SYSTEM_ARCH_SVG.strip()),
        ("reward_and_pipeline.svg", REWARD_PIPELINE_SVG.strip()),
    ):
        ET.fromstring(content)
        out = ASSETS_DIR / name
        out.write_text(content, encoding="utf-8")
        print(f"Generated & validated XML: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
