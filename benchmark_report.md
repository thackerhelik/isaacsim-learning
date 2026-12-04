# Dual-Franka Multi-Agent Benchmark Report

- **Timestamp (UTC):** `2026-12-04 15:13:17 UTC`
- **Model:** `gpt-oss-120b`
- **Overall Pass Rate:** **24/24 (100.0%)**
- **Mean Latency:** `13.72 s`
- **Mean Placement Error (XY):** `22.4 mm`
- **Total LLM Calls:** `33` supervisor / `6` diagnostic specialist

| Run | ID | Scenario | Result | Latency (s) | Steps | Replans | Sup / Diag LLMs | Drop Err (mm) |
| :-: | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | T1 | Single-Arm Pick & Place | **PASS** | 14.46 | 3 | 0 | 1 / 0 | 11.2 |
| 1 | T2 | 7-Step Dual-Arm Handoff | **PASS** | 24.06 | 7 | 0 | 1 / 0 | 30.8 |
| 1 | T3 | Shared-Zone Mutual Exclusion | **PASS** | 5.17 | 2 | 0 | 1 / 0 | - |
| 1 | T4 | Jam Failover (Arm A -> Arm B) | **PASS** | 6.20 | 2 | 0 | 1 / 0 | - |
| 1 | T5 | Jam Deadlock, Pause & Resume | **PASS** | 29.40 | 7 | 0 | 2 / 0 | 100.8 |
| 1 | T6 | Diagnostic IK Deadlock (0 Waste) | **PASS** | 10.19 | 0 | 1 | 2 / 1 | - |
| 1 | T7 | Diagnostic IK Failover (A -> B) | **PASS** | 14.84 | 2 | 1 | 2 / 1 | - |
| 1 | T8 | No-Op Status Query | **PASS** | 2.39 | 0 | 0 | 1 / 0 | - |
| 2 | T1 | Single-Arm Pick & Place | **PASS** | 12.85 | 3 | 0 | 1 / 0 | 10.0 |
| 2 | T2 | 7-Step Dual-Arm Handoff | **PASS** | 27.82 | 7 | 0 | 1 / 0 | 15.0 |
| 2 | T3 | Shared-Zone Mutual Exclusion | **PASS** | 4.78 | 2 | 0 | 1 / 0 | - |
| 2 | T4 | Jam Failover (Arm A -> Arm B) | **PASS** | 6.70 | 2 | 0 | 1 / 0 | - |
| 2 | T5 | Jam Deadlock, Pause & Resume | **PASS** | 26.97 | 7 | 0 | 2 / 0 | 3.6 |
| 2 | T6 | Diagnostic IK Deadlock (0 Waste) | **PASS** | 10.88 | 0 | 1 | 2 / 1 | - |
| 2 | T7 | Diagnostic IK Failover (A -> B) | **PASS** | 15.58 | 2 | 1 | 2 / 1 | - |
| 2 | T8 | No-Op Status Query | **PASS** | 3.23 | 0 | 0 | 1 / 0 | - |
| 3 | T1 | Single-Arm Pick & Place | **PASS** | 12.55 | 3 | 0 | 1 / 0 | 10.2 |
| 3 | T2 | 7-Step Dual-Arm Handoff | **PASS** | 27.03 | 7 | 0 | 1 / 0 | 11.7 |
| 3 | T3 | Shared-Zone Mutual Exclusion | **PASS** | 7.13 | 2 | 0 | 1 / 0 | - |
| 3 | T4 | Jam Failover (Arm A -> Arm B) | **PASS** | 8.95 | 2 | 0 | 1 / 0 | - |
| 3 | T5 | Jam Deadlock, Pause & Resume | **PASS** | 27.07 | 7 | 0 | 2 / 0 | 8.6 |
| 3 | T6 | Diagnostic IK Deadlock (0 Waste) | **PASS** | 11.64 | 0 | 1 | 2 / 1 | - |
| 3 | T7 | Diagnostic IK Failover (A -> B) | **PASS** | 17.48 | 2 | 1 | 2 / 1 | - |
| 3 | T8 | No-Op Status Query | **PASS** | 1.82 | 0 | 0 | 1 / 0 | - |
