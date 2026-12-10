# Multi-Arm 24-Block Assembly Workcell — Final Validation Report

- **Generated (UTC):** `2026-12-10T17:11:31Z`
- **Git Branch / Commit:** `main` @ `3684a3e`
- **Workcell:** 6-arm, 6-tier hexagonal assembly cell (`hex_arch24`, `hex_ziggurat24`)
- **Capabilities Validated:** Topology-agnostic routing with full-path congestion scoring, ring-buffer deadlock prevention (`max_in_flight = healthy_arms - 2`), live `max_reach` feasibility, `owner_swap` pad clearing, LLM-guided fault diagnosis, and persistent hardware-fault escalation.

## Executive Summary

| Metric | Result |
|---|---|
| **Total Validation Runs** | **17 / 17 completed (100.0%)** |
| **Autonomous Completion (Clean + Noisy Suites)** | **14 / 14 (100.0%)** |
| **Total Transient Faults Absorbed Autonomously** | **656** (0 operator interventions) |
| **Terminal Hard-Fault Recovery Suite** | **3 / 3 completed** (1 intervention each) |

## 1. Clean & Transient Fault Suites (`hex_arch24`, `hex_ziggurat24`)

| Suite | Blueprint | Runs | Completed | Autonomous | Avg Waves (Range) | Avg Actions | Avg Faults (Total) | Mean XY Error | Avg Wall Time | Source |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| Clean (0.0 / 0.0 / 0.0) | `hex_arch24` | 1 | 1/1 (100.0%) | 1/1 (100.0%) | 54.0 (54-54) | 157.0 | 0.0 (0) | 0.67 mm | 163.7 s | `hex24_postpatch_clean.csv` |
| Clean (0.0 / 0.0 / 0.0) | `hex_ziggurat24` | 1 | 1/1 (100.0%) | 1/1 (100.0%) | 60.0 (60-60) | 162.0 | 0.0 (0) | 0.65 mm | 168.9 s | `hex24_postpatch_clean.csv` |
| Standard Noisy (0.12 / 0.12 / 0.08) | `hex_arch24` | 3 | 3/3 (100.0%) | 3/3 (100.0%) | 83.7 (82-87) | 201.3 | 32.7 (98) | 2.87 mm | 264.5 s | `hex24_final_std.csv` |
| Standard Noisy (0.12 / 0.12 / 0.08) | `hex_ziggurat24` | 3 | 3/3 (100.0%) | 3/3 (100.0%) | 85.7 (72-107) | 216.3 | 40.3 (121) | 3.15 mm | 292.4 s | `hex24_final_std.csv` |
| Harsh Noisy (0.20 / 0.20 / 0.15) | `hex_arch24` | 3 | 3/3 (100.0%) | 3/3 (100.0%) | 118.0 (62-166) | 279.7 | 78.0 (234) | 3.19 mm | 410.9 s | `hex24_postpatch_harsh.csv` |
| Harsh Noisy (0.20 / 0.20 / 0.15) | `hex_ziggurat24` | 3 | 3/3 (100.0%) | 3/3 (100.0%) | 106.3 (79-128) | 265.3 | 67.7 (203) | 3.40 mm | 376.9 s | `hex24_postpatch_harsh.csv` |

## 2. Terminal Hard-Fault Recovery Suite (`hex24_hard_faults.csv`)

| Scenario | Final Slots | Autonomous Progress Pre-Escalation | Interventions | Repair Executed | Waves | Mean XY Error | Wall Time |
|---|---:|---:|---:|---|---:|---:|---:|
| `mid_motion_jam_arm3` | **24 / 24** | 11 / 24 | 1 | `unjam:arm_3` | 66 | 0.67 mm | 175.3 s |
| `placement_drift_arm2` | **24 / 24** | 21 / 24 | 1 | `recalibrate:arm_2` | 67 | 0.67 mm | 182.3 s |
| `reach_degradation_arm4` | **24 / 24** | 11 / 24 | 1 | `restore_reach:arm_4` | 76 | 0.67 mm | 183.6 s |

## 3. Episode-Level Results Appendix

| Suite | Blueprint | Seed | Status | Autonomous | Waves | Actions | Faults | Mean XY Error | Wall Time |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| Clean (0.0 / 0.0 / 0.0) | `hex_arch24` | 0 | completed | True | 54 | 157 | 0 | 0.67 mm | 163.7 s |
| Clean (0.0 / 0.0 / 0.0) | `hex_ziggurat24` | 0 | completed | True | 60 | 162 | 0 | 0.65 mm | 168.9 s |
| Standard Noisy (0.12 / 0.12 / 0.08) | `hex_arch24` | 42 | completed | True | 87 | 197 | 30 | 3.25 mm | 255.8 s |
| Standard Noisy (0.12 / 0.12 / 0.08) | `hex_arch24` | 43 | completed | True | 82 | 205 | 33 | 2.05 mm | 269.4 s |
| Standard Noisy (0.12 / 0.12 / 0.08) | `hex_arch24` | 44 | completed | True | 82 | 202 | 35 | 3.32 mm | 268.3 s |
| Standard Noisy (0.12 / 0.12 / 0.08) | `hex_ziggurat24` | 42 | completed | True | 72 | 194 | 29 | 2.75 mm | 246.2 s |
| Standard Noisy (0.12 / 0.12 / 0.08) | `hex_ziggurat24` | 43 | completed | True | 78 | 205 | 44 | 2.81 mm | 276.1 s |
| Standard Noisy (0.12 / 0.12 / 0.08) | `hex_ziggurat24` | 44 | completed | True | 107 | 250 | 48 | 3.89 mm | 354.7 s |
| Harsh Noisy (0.20 / 0.20 / 0.15) | `hex_arch24` | 42 | completed | True | 62 | 202 | 40 | 4.12 mm | 241.6 s |
| Harsh Noisy (0.20 / 0.20 / 0.15) | `hex_arch24` | 43 | completed | True | 166 | 359 | 110 | 3.64 mm | 563.1 s |
| Harsh Noisy (0.20 / 0.20 / 0.15) | `hex_arch24` | 44 | completed | True | 126 | 278 | 84 | 1.82 mm | 427.9 s |
| Harsh Noisy (0.20 / 0.20 / 0.15) | `hex_ziggurat24` | 42 | completed | True | 79 | 219 | 52 | 3.09 mm | 293.9 s |
| Harsh Noisy (0.20 / 0.20 / 0.15) | `hex_ziggurat24` | 43 | completed | True | 128 | 305 | 83 | 3.80 mm | 447.0 s |
| Harsh Noisy (0.20 / 0.20 / 0.15) | `hex_ziggurat24` | 44 | completed | True | 112 | 272 | 68 | 3.32 mm | 389.8 s |
