# Dual-Franka Hierarchical Multi-Agent Orchestrator (Isaac Sim + LangGraph)

An industrial-style, closed-loop multi-agent robotics controller orchestrating two Franka Panda manipulators in **NVIDIA Isaac Sim** via a **LangGraph StateGraph**.

Routine execution stays fast and deterministic, while LLMs handle **global task planning (`supervisor_plan`)** and **per-arm fault diagnosis (`arm_a_diagnose`, `arm_b_diagnose`)** using arm-scoped simulator logs (`demo_logs.jsonl`).

## Architecture

```mermaid
flowchart TD
    START([Start]) --> sense[sense<br/>Fetch live telemetry]
    sense -->|needs_plan| supervisor[supervisor_plan<br/>Global Supervisor LLM]
    sense -->|plan active| safety[safety_gate<br/>Allowlist, Jam, Mutual Exclusion, Hold Check]
    supervisor --> safety

    safety -->|approved: arm_a| worker_a[arm_a_worker<br/>Deterministic Executor]
    safety -->|approved: arm_b| worker_b[arm_b_worker<br/>Deterministic Executor]
    safety -->|blocked / replan| supervisor
    safety -->|deadlock / max replans| escalate[escalate_human<br/>LangGraph interrupt]
    safety -->|no motion| summarize[summarize]

    worker_a --> verify[verify<br/>Verify pose, IK, lift, drop zone]
    worker_b --> verify

    verify -->|more steps| sense
    verify -->|plan complete| summarize
    verify -->|arm_a failed| diag_a[arm_a_diagnose<br/>Arm A Specialist LLM]
    verify -->|arm_b failed| diag_b[arm_b_diagnose<br/>Arm B Specialist LLM]

    diag_a -->|retry / handoff| supervisor
    diag_a -->|escalate| escalate
    diag_b -->|retry / handoff| supervisor
    diag_b -->|escalate| escalate

    escalate -->|resume| sense
    escalate -->|abort| summarize
    summarize --> DONE([End])
```

*(The raw compiled LangGraph export is also committed in [`workcell_graph.mmd`](workcell_graph.mmd).)*

### Key Features
* **Decoupled Sim/Control Contract:** `sim_server.py` exposes a REST API (`GET /state`, `POST /command`, `POST /fault`, `POST /reset`) over port `8000` with Lula IK solving and smooth joint-space ramping.
* **Deterministic Safety Gate:** Enforces pose allowlisting, jam blocking, shared-center-zone mutual exclusion, and empty-handed placement prevention before any arm moves.
* **Closed-Loop Verification:** Every command is verified against live PhysX state (`ik_success`, `cube_lifted`, `cube_zone`, `jammed`).
* **Per-Arm Diagnostic Specialists:** On verification failure, only the affected arm's diagnostic agent wakes up, reads its own filtered slice of `demo_logs.jsonl`, classifies the root cause (`unreachable_ik`, `grasp_slip`, `place_miss`, `hardware_jam`), and recommends `retry_same_arm`, `handoff_other_arm`, or `escalate_human`.
* **Human-in-the-Loop Pause/Resume:** Unrecoverable deadlocks trigger a LangGraph `interrupt()`, allowing an operator to fix the fault and `resume` or `abort` from the exact checkpoint.

---

## Setup

### Prerequisites
* NVIDIA Isaac Sim (6.2) with Franka Panda assets and Lula kinematics
* Python 3.11 (for the LangGraph orchestrator environment)
* An OpenAI-compatible LLM endpoint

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
| `/graph` | Re-export the compiled Mermaid StateGraph to `workcell_graph.mmd` |
| `exit` | Quit the orchestrator CLI |

---

## Verified Demo Scenarios

### 1. Single-Arm Pick and Place
```text
/reset
Pick up the cube and place it on Arm A's side.
```
* **Expected:** Plans `arm_a(reach_center -> grasp -> place_arm_a_side)` in a single pass with zero retries. Cube lands near `[0.0, -0.35, 0.025]` (`arm_a_side`, `lifted=False`).

### 2. Full 7-Step Dual-Arm Cube Handoff
*(Run immediately after Test 1, with the cube on Arm A's side.)*
```text
Move the cube from Arm A's side to Arm B's side.
```
* **Expected:** Executes `arm_a(reach_center -> grasp -> place_center -> retreat)` followed by `arm_b(reach_center -> grasp -> place_arm_b_side)`. Cube settles near `[0.0, 0.35, 0.025]` (`arm_b_side`, `lifted=False`).

### 3. Jam Deadlock, Human-in-the-Loop Pause, and Resume
```text
/reset
/shift 0.0 -0.35 0.05
/jam b
Move the cube from Arm A's side to Arm B's side.
```
* **Expected:** Supervisor flags a deadlock before moving Arm A and pauses at `interrupt()`.
* **Recover:**
```text
/unjam b
resume
```
* **Expected:** Graph resumes, re-senses `arm_b(jam=False)`, and completes the full 7-step transfer automatically.

### 4. Per-Arm Diagnostic Specialist — Mandated Arm Deadlock (Zero Wasted Retries)
```text
/reset
/shift 0.45 0.22 0.05
Move Arm A to reach_center.
```
* **Expected:** Arm A attempts `reach_center` -> Lula IK fails -> `[ARM A DIAGNOSTIC AGENT]` reads `demo_logs.jsonl`, identifies `unreachable_ik` (`recoverable=False`, `action=handoff_other_arm`) -> Supervisor immediately pauses on deadlock in 1 pass instead of retrying. Type `abort` to exit the pause.

### 5. Per-Arm Diagnostic Specialist — Autonomous Failover (Arm A -> Arm B)
```text
/reset
/shift 0.45 0.22 0.05
Pick up the cube with Arm A; if Arm A cannot reach it, use Arm B instead.
```
* **Expected:** Arm A fails IK -> `[ARM A DIAGNOSTIC AGENT]` recommends `handoff_other_arm` -> Supervisor replans `arm_b(reach_center -> grasp)` and physically lifts the cube (`lifted=True`, `z ≈ 0.20 m`).