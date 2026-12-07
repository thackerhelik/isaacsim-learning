# Dual-Franka Multi-Agent Benchmark Report

- **Timestamp (UTC):** `2026-12-07 11:11:23 UTC`
- **Model:** `gpt-oss-120b`
- **Overall Pass Rate:** **8/8 (100.0%)**
- **Mean Latency:** `7.2 s`
- **Mean Placement Error (XY):** `1.4 mm`
- **Total LLM Calls:** `11` supervisor / `2` diagnostic specialist

| Run | ID | Scenario | Result | Latency (s) | Steps | Replans | Sup / Diag LLMs | Drop Err (mm) |
| :-: | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | T1 | Single-Arm Pick & Place | **PASS** | 7.16 | 3 | 0 | 1 / 0 | 1.4 |
| 1 | T2 | 7-Step Dual-Arm Handoff | **PASS** | 11.77 | 7 | 0 | 1 / 0 | 1.4 |
| 1 | T3 | Shared-Zone Mutual Exclusion | **PASS** | 3.31 | 2 | 0 | 1 / 0 | - |
| 1 | T4 | Jam Failover (Arm A -> Arm B) | **PASS** | 3.45 | 2 | 0 | 1 / 0 | - |
| 1 | T5 | Jam Deadlock, Pause & Resume | **PASS** | 12.17 | 7 | 0 | 2 / 0 | 1.4 |
| 1 | T6 | Diagnostic IK Deadlock (0 Waste) | **PASS** | 7.75 | 0 | 1 | 2 / 1 | - |
| 1 | T7 | Diagnostic IK Failover (A -> B) | **PASS** | 8.25 | 2 | 1 | 2 / 1 | - |
| 1 | T8 | No-Op Status Query | **PASS** | 3.74 | 0 | 0 | 1 / 0 | - |
