# Dual-Franka Hierarchical Multi-Agent Orchestrator (Isaac Sim + LangGraph)

An industrial-style, closed-loop multi-agent robotics controller orchestrating two Franka Panda manipulators in **NVIDIA Isaac Sim** via a **LangGraph StateGraph**.

Routine execution stays fast and deterministic, while LLMs handle **global task planning (`supervisor_plan`)** and **per-arm fault diagnosis (`arm_a_diagnose`, `arm_b_diagnose`)** using arm-scoped simulator logs (`demo_logs.jsonl`).

## Demo

https://github.com/user-attachments/assets/0c33d60e-a25a-41b1-b074-fdee0d3082a2

To replay the scripted 3-act showcase locally with the floating telemetry HUD (while `sim_server.py` is running):
```
python demo_showcase.py
```

## Architecture

```mermaid
flowchart TD
    START([Start]) --> sense["sense<br/>Live Telemetry"]
    sense -->|needs_plan| supervisor["supervisor_plan<br/>Supervisor LLM"]
    sense -->|plan active| safety["safety_gate<br/>Safety Guardrails"]
    supervisor --> safety

    safety -->|approved: arm_a| worker_a["arm_a_worker<br/>Arm A Executor"]
    safety -->|approved: arm_b| worker_b["arm_b_worker<br/>Arm B Executor"]
    safety -->|blocked / replan| supervisor
    safety -->|deadlock / max replans| escalate["escalate_human<br/>Human Escalation"]
    safety -->|no motion| summarize["summarize<br/>Final Summary"]

    worker_a --> verify["verify<br/>State Verification"]
    worker_b --> verify

    verify -->|more steps| sense
    verify -->|plan complete| summarize
    verify -->|arm_a failed| diag_a["arm_a_diagnose<br/>Arm A Specialist"]
    verify -->|arm_b failed| diag_b["arm_b_diagnose<br/>Arm B Specialist"]

    diag_a -->|retry / handoff| supervisor
    diag_a -->|escalate| escalate
    diag_b -->|retry / handoff| supervisor
    diag_b -->|escalate| escalate

    escalate -->|resume| sense
    escalate -->|abort| summarize
    summarize --> DONE([End])
```

*(Auto-exported LangGraph artifacts are also committed in [`workcell_graph.mmd`](workcell_graph.mmd) and [`workcell_graph.png`](workcell_graph.png).)*

### Key Features
- **Decoupled Sim/Control Contract:** `sim_server.py` exposes a REST API (`GET /state`, `POST /command`, `POST /fault`, `POST /reset`) over port `8000` with Lula IK solving and smooth joint-space ramping.
- **Deterministic Safety Gate:** Enforces pose allowlisting, jam blocking, shared-center-zone mutual exclusion, and empty-handed placement prevention before any arm moves.
- **Closed-Loop Verification:** Every command is verified against live PhysX state (`ik_success`, `cube_lifted`, `cube_zone`, `jammed`).
- **Per-Arm Diagnostic Specialists:** On verification failure, only the affected arm's diagnostic agent wakes up, reads its own episode-scoped slice of `demo_logs.jsonl`, classifies the root cause (`unreachable_ik`, `grasp_slip`, `place_miss`, `hardware_jam`), and recommends `retry_same_arm`, `handoff_other_arm`, or `escalate_human`.
- **Human-in-the-Loop Pause/Resume:** Unrecoverable deadlocks trigger a LangGraph `interrupt()`, allowing an operator to fix the fault and `resume` or `abort` from the exact checkpoint.

---

## Setup

### Prerequisites
- NVIDIA Isaac Sim (6.2) with Franka Panda assets and Lula kinematics
- Python 3.11 (for the LangGraph orchestrator environment)
- An OpenAI-compatible LLM endpoint

### 1. Create the Agent Environment (Python 3.11)
```bat
cd C:\isaac_demo
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure `.env`
Create `C:\isaac_demo\.env` (never commit this file):
```env
LLM_MODEL=your-model-name
OPENAI_BASE_URL=https://your-endpoint/api/v1
OPENAI_API_KEY=your-api-key
SIM_URL=[http://127.0.0.1:8000](http://127.0.0.1:8000)
```

---

## Running the System (Two Terminals)

### Terminal 1 — Start Isaac Sim Server
Open a Command Prompt in your Isaac Sim installation directory and launch `sim_server.py` with Isaac Sim's bundled Python:
```bat
cd C:\isaacsim
python.bat C:\isaac_demo\sim_server.py
```
Wait until the viewport loads both Franka Panda arms and the console prints that the REST server is listening on `http://127.0.0.1:8000`.

### Terminal 2 — Start the Multi-Agent Orchestrator
Open a second Command Prompt in `C:\isaac_demo`:
```bat
cd C:\isaac_demo
.venv\Scripts\activate
python agent_demo.py
```

---

## Operator Shortcuts

| Command | Action |
| :--- | :--- |
| `/state` | Print ground-truth arm poses, jam flags, cube coordinates, zone, and lift status |
| `/reset` | Atomically reset arms to `home`, cube to center, and rotate the LangGraph thread |
| `/jam a` / `/jam b` | Inject a hardware jam fault on Arm A or Arm B |
| `/unjam a` / `/unjam b` | Clear the jam fault on Arm A or Arm B |
| `/shift x y z` | Teleport the cube to world coordinates `[x, y, z]` |
| `/logs` | Tail the last 10 simulator events from `demo_logs.jsonl` |
| `/agentlogs` | Tail the last 10 orchestrator events from `agent_logs.jsonl` |
| `/graph` | Re-export the compiled Mermaid StateGraph to `workcell_graph.mmd` and `workcell_graph.png` |
| `exit` | Quit the orchestrator CLI |

---

## Verified Demo Scenarios

### 1. Single-Arm Pick and Place
```text
/reset
Pick up the cube and place it on Arm A's side.
```
- **Expected:** Plans `arm_a(reach_center -> grasp -> place_arm_a_side)` in a single pass with zero retries. Cube lands near `[0.0, -0.35, 0.025]` (`arm_a_side`, `lifted=False`).

### 2. Full 7-Step Dual-Arm Cube Handoff
*(Run immediately after Test 1, with the cube on Arm A's side.)*
```text
Move the cube from Arm A's side to Arm B's side.
```
- **Expected:** Executes `arm_a(reach_center -> grasp -> place_center -> retreat)` followed by `arm_b(reach_center -> grasp -> place_arm_b_side)`. Cube settles near `[0.0, 0.35, 0.025]` (`arm_b_side`, `lifted=False`).

### 3. Jam Deadlock, Human-in-the-Loop Pause, and Resume
```text
/reset
/shift 0.0 -0.35 0.05
/jam b
Move the cube from Arm A's side to Arm B's side.
```
- **Expected:** Supervisor flags a deadlock before moving Arm A and pauses at `interrupt()`.
- **Recover:**
```text
/unjam b
resume
```
- **Expected:** Graph resumes, re-senses `arm_b(jam=False)`, and completes the full 7-step transfer automatically.

### 4. Per-Arm Diagnostic Specialist — Mandated Arm Deadlock (Zero Wasted Retries)
```text
/reset
/shift 0.45 0.22 0.05
Move Arm A to reach_center.
```
- **Expected:** Arm A attempts `reach_center` -> Lula IK fails -> `[ARM A DIAGNOSTIC AGENT]` reads `demo_logs.jsonl`, identifies `unreachable_ik` (`recoverable=False`, `action=handoff_other_arm`) -> Supervisor immediately pauses on deadlock in 1 pass instead of retrying. Type `abort` to exit the pause.

### 5. Per-Arm Diagnostic Specialist — Autonomous Failover (Arm A -> Arm B)
```text
/reset
/shift 0.45 0.22 0.05
Pick up the cube with Arm A; if Arm A cannot reach it, use Arm B instead.
```
- **Expected:** Arm A fails IK -> `[ARM A DIAGNOSTIC AGENT]` recommends `handoff_other_arm` -> Supervisor replans `arm_b(reach_center -> grasp)` and physically lifts the cube (`lifted=True`, `z ≈ 0.20 m`).

---

## Automated Benchmarks

Run the 8-scenario automated evaluation suite against the live Isaac Sim server:

```bat
python benchmark.py --runs 3
```

### Latest Results (`gpt-oss-120b`, 3 Trials x 8 Scenarios = 24 Episodes)

- **Overall Pass Rate:** **24/24 (100.0%)** (`69/69` verified physical steps, zero grasp slips)
- **Mean End-to-End Latency:** `13.72 s`
- **Mean XY Placement Error:** `22.4 mm` (`10.5 mm` single-arm pick & place; `19.2 mm` 7-step handoff)
- **LLM Efficiency:** `33` supervisor calls / `6` diagnostic specialist calls (`0` specialist calls on healthy episodes)

| ID | Scenario | Pass Rate | Mean Latency | Sup / Diag LLMs | Mean XY Drop Error |
| :-: | :--- | :-: | :-: | :-: | :-: |
| T1 | Single-Arm Pick & Place | 3/3 | 13.29 s | 1 / 0 | 10.5 mm |
| T2 | 7-Step Dual-Arm Handoff | 3/3 | 26.30 s | 1 / 0 | 19.2 mm |
| T3 | Shared-Zone Mutual Exclusion | 3/3 | 5.69 s | 1 / 0 | - |
| T4 | Jam Failover (Arm A -> Arm B) | 3/3 | 7.28 s | 1 / 0 | - |
| T5 | Jam Deadlock, Pause & Resume | 3/3 | 27.81 s | 2 / 0 | 37.7 mm |
| T6 | Diagnostic IK Deadlock (0 Waste) | 3/3 | 10.90 s | 2 / 1 | - |
| T7 | Diagnostic IK Failover (A -> B) | 3/3 | 15.97 s | 2 / 1 | - |
| T8 | No-Op Status Query | 3/3 | 2.48 s | 1 / 0 | - |

Full per-run outputs are recorded in [`benchmark_report.md`](benchmark_report.md) and [`benchmark_results.json`](benchmark_results.json).
