# Hierarchical Multi-Agent Robotic Assembly (MuJoCo / Isaac Sim + LangGraph)

An industrial-style, closed-loop multi-agent robotics orchestrator built with **LangGraph** and physics simulation (**MuJoCo** & **NVIDIA Isaac Sim**).

Deterministic routing, collision-aware parallel wave execution, and closed-form 3D analytical IK keep routine manipulation fast and predictable, while LLM agents handle **global task planning (`supervisor_plan`)** and **parallel per-arm fault diagnosis (`arm_diagnose`)** grounded in live workcell telemetry and structured event logs.

---

## Table of Contents
1. [4-Arm Cooperative Assembly Workcell (Current — MuJoCo + LangGraph)](#1-4-arm-cooperative-assembly-workcell-current--mujoco--langgraph)
   - [Architecture](#architecture)
   - [Repository Structure](#repository-structure)
   - [Setup & Environment](#setup--environment)
   - [Running the 4-Arm System](#running-the-4-arm-system)
   - [Stress Testing & Live Fault Injection](#stress-testing--live-fault-injection)
   - [4-Arm Assembly Benchmark Results](#4-arm-assembly-benchmark-results)
2. [Dual-Franka Workcell Foundation (Isaac Sim + LangGraph)](#2-dual-franka-workcell-foundation-isaac-sim--langgraph)
   - [Demo & Architecture](#demo--architecture)
   - [Running the Dual-Franka System](#running-the-dual-franka-system)
   - [Dual-Franka Benchmark Results](#dual-franka-benchmark-results)

---

## 1. 4-Arm Cooperative Assembly Workcell (Current — MuJoCo + LangGraph)

A 4-arm cooperative assembly system (`arm_1`–`arm_4`) that constructs multi-layer block blueprints (`base4`, `stairs6`, `tower8`) across owned build zones and shared transfer pads (`pad_n`, `pad_s`), recovering autonomously from transient grasps slips, gripper stalls, and block perturbations—and escalating hard mechanical jams to a human operator via LangGraph `interrupt()`.

### Architecture

```mermaid
flowchart TD
    START([Start]) --> sense["sense<br/>Live Workcell Telemetry"]
    sense -->|complete or max_waves| summarize["summarize<br/>Final Report"]
    sense -->|active blueprint| supervisor["supervisor_plan<br/>Parallel Wave Planner"]

    supervisor --> execute["execute_wave<br/>Parallel Arm Execution"]
    execute --> verify["verify_wave<br/>Physical State Verification"]

    verify -->|deadlock| escalate["escalate_human<br/>HITL interrupt()"]
    verify -->|faults detected| diag["arm_diagnose (Parallel Send)<br/>Telemetry-Grounded Specialists"]
    verify -->|all ok & complete| summarize
    verify -->|all ok & remaining| sense

    diag --> merge["merge_diag<br/>Update Routing Advisory"]
    merge -->|deadlock| escalate
    merge -->|recoverable| sense

    escalate -->|resume| sense
    escalate -->|abort| summarize
    summarize --> DONE([End])
```

#### Key Capabilities
- **3D Analytical IK & Full Trajectory Reachability (`assembly_sim_server.py`):** Closed-form elbow-up top-down IK (`_solve_ik_top_down`) paired with full 3D waypoint checks (`_can_pick_block` across hover, pick, lift, and place poses) prevents infinite retry loops on out-of-reach or perturbed blocks.
- **Deterministic Multi-Hop Routing (`compute_routing_advisory`):** Automatically plans shortest-path block transfers across arms and shared transfer pads (`pad_n`, `pad_s`) while respecting zone ownership and mutual exclusion.
- **Parallel Wave Execution & Verification:** Dispatches conflict-free actions (`pick`, `handoff`, `place`, `retreat`) simultaneously across arms and verifies physical slot occupancy, gripper state, and placement error after every wave.
- **Telemetry-Grounded Per-Arm Diagnostics (`assembly_agents.py`):** Fans out parallel diagnostic workers on wave failures, grounding root-cause classification (`grasp_slip`, `gripper_stall`, `place_miss`, `ik_failed`, `jam_arm`) against ground-truth telemetry (`max_reach`, `placement_drift`, `jammed`) to eliminate false deadlocks.
- **Human-in-the-Loop (HITL) Deadlock Escalation:** Detects topological deadlocks (e.g., a jammed arm blocking its exclusive build column) and pauses via LangGraph `interrupt()` until an operator clears the fault and resumes execution.

---

### Repository Structure

```text
├── assembly_sim_server.py   # MuJoCo 4-arm physics server, 3D analytical IK, and REST API
├── assembly_agents.py       # Parallel LangGraph planner, routing advisory, diagnostics, and HITL
├── assembly_demo.py         # Live telemetry HUD (--mode hud) and stress benchmark (--mode benchmark)
├── plot_benchmark.py        # 4-panel Matplotlib benchmark chart generator
├── blueprints/
│   ├── base4.json           # 4-block single-layer foundation blueprint
│   ├── stairs6.json         # 6-block stepped 2-layer blueprint
│   └── tower8.json          # 8-block multi-tier tower blueprint
├── sim_server.py            # Dual-Franka Isaac Sim REST server (v1 prototype)
├── agent_demo.py            # Dual-Franka LangGraph CLI orchestrator (v1 prototype)
├── demo_showcase.py         # Scripted 3-act Dual-Franka showcase with HUD
└── benchmark.py             # Dual-Franka 8-scenario evaluation suite
```

---

### Setup & Environment

#### 1. Create the Virtual Environment (Python 3.11)
```bat
cd C:\isaac_demo
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install mujoco matplotlib
```

#### 2. Configure `.env`
Create `C:\isaac_demo\.env` (excluded via `.gitignore`):
```env
LLM_MODEL=your-model-name
OPENAI_BASE_URL=https://your-endpoint/api/v1
OPENAI_API_KEY=your-api-key
SIM_URL=[http://127.0.0.1:8000](http://127.0.0.1:8000)
```

---

### Running the 4-Arm System

The 4-arm assembly system runs across two terminals inside your `.venv` environment.

#### Terminal 1 — Start the MuJoCo Simulation Server
```bat
cd C:\isaac_demo
.venv\Scripts\activate
python assembly_sim_server.py
```
Wait until the console confirms the HTTP server is listening on `http://127.0.0.1:8000`.

#### Terminal 2 — Launch Live HUD or Automated Benchmark

**Option A: Interactive Live Telemetry HUD**
```bat
cd C:\isaac_demo
.venv\Scripts\activate
python assembly_demo.py --mode hud --blueprint blueprints/base4.json
```
*(Swap `--blueprint` with `blueprints/stairs6.json` or `blueprints/tower8.json`.)*

**Option B: Run the 12-Episode Benchmark Suite & Plot Results**
```bat
cd C:\isaac_demo
.venv\Scripts\activate
python assembly_demo.py --mode benchmark --blueprints blueprints/base4.json blueprints/stairs6.json blueprints/tower8.json --seeds 42 43 44 --auto-unjam --out benchmark_hitl
python plot_benchmark.py --csv benchmark_hitl.csv --out benchmark_100pct.png
```

#### Benchmark CLI Flags
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--mode` | `hud` | Run mode: `hud` or `benchmark` |
| `--blueprint` | `blueprints/base4.json` | Target blueprint for `hud` mode |
| `--blueprints` | `base4.json stairs6.json` | List of blueprints for `benchmark` mode |
| `--seeds` | `42 43 44` | Random seeds for noisy stochastic episodes |
| `--no-clean` | `False` | Skip clean baseline episodes in benchmark mode |
| `--slip` | `0.12` | Probability of `grasp_slip` during arm motion |
| `--stall` | `0.12` | Probability of `gripper_stall` when closing fingers |
| `--perturb` | `0.08` | Probability of `block_perturbation` impulse |
| `--auto-unjam` | `False` | Simulate operator `unjam_arm` + resume on `interrupt()` |
| `--out` | `benchmark_results` | Output file prefix for `.csv` and `.json` exports |

---

### Stress Testing & Live Fault Injection

#### High-Noise Stress Test (2x+ Fault Density)
Run noisy episodes with elevated slip/stall/perturbation probabilities (`MAX_WAVES = 80`, `recursion_limit = 650`):
```bat
python assembly_demo.py --mode benchmark --no-clean --blueprints blueprints/stairs6.json blueprints/tower8.json --seeds 42 43 44 45 46 --slip 0.25 --stall 0.25 --perturb 0.15 --auto-unjam --out stress_high_noise
```

#### Live Fault Injection via REST API (`/fault`)
While any episode is running, you can inject or clear faults from a separate terminal:
```bat
:: Inject a hard mechanical jam on arm_1
python -c "import urllib.request, json; req=urllib.request.Request('[http://127.0.0.1:8000/fault](http://127.0.0.1:8000/fault)', data=json.dumps({'type':'jam_arm','arm':'arm_1'}).encode(), headers={'Content-Type':'application/json'}); print(urllib.request.urlopen(req).read().decode())"

:: Clear the mechanical jam on arm_1
python -c "import urllib.request, json; req=urllib.request.Request('[http://127.0.0.1:8000/fault](http://127.0.0.1:8000/fault)', data=json.dumps({'type':'unjam_arm','arm':'arm_1'}).encode(), headers={'Content-Type':'application/json'}); print(urllib.request.urlopen(req).read().decode())"
```
Supported `/fault` types: `jam_arm`, `unjam_arm`, `grasp_slip`, `block_perturbation`, and `reach_degradation`.

---

### 4-Arm Assembly Benchmark Results

Across **12 episodes** (`base4`, `stairs6`, `tower8` — clean baseline + noisy seeds `42, 43, 44` at `slip=0.12`, `stall=0.12`, `perturb=0.08`), the controller achieved **100.0% completion** and **100.0% autonomous recovery** (`0.00` operator interventions):

| Blueprint | Completion (Clean / Noisy) | Mean Waves (Clean / Noisy) | Avg Faults Recovered (Noisy) | Mean Wall-Clock (Clean / Noisy) | Mean XY Error (Clean / Noisy) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`base4`** | 100% / 100% | 13.0 / 19.0 | 6.3 | 31.0s / 51.0s | 0.53 mm / 2.50 mm |
| **`stairs6`** | 100% / 100% | 18.0 / 25.7 | 7.3 | 38.4s / 64.5s | 0.48 mm / 1.21 mm |
| **`tower8`** | 100% / 100% | 21.0 / 30.7 | 13.0 | 50.5s / 94.4s | 0.49 mm / 1.88 mm |

- **Deterministic HITL Jam Verification:** Verified end-to-end topological deadlock detection when `arm_1` (sole owner of `sw_L1`) suffers a hard `jam_arm` fault—pausing at `interrupt()`, clearing via `/fault` (`unjam_arm`), and completing assembly (`100.0%` completion, `1.00` operator intervention).

---

## 2. Dual-Franka Workcell Foundation (Isaac Sim + LangGraph)

The initial dual-manipulator prototype orchestrating two Franka Panda arms in **NVIDIA Isaac Sim (6.2)** with Lula kinematics, deterministic safety gating, per-arm diagnostic specialists, and interactive CLI operator shortcuts.

### Demo & Architecture

https://github.com/user-attachments/assets/0c33d60e-a25a-41b1-b074-fdee0d3082a2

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

*(Compiled graph artifacts are saved in [`workcell_graph.mmd`](workcell_graph.mmd) and [`workcell_graph.png`](workcell_graph.png).)*

---

### Running the Dual-Franka System

#### Terminal 1 — Start Isaac Sim Server
```bat
cd C:\isaacsim
python.bat C:\isaac_demo\sim_server.py
```

#### Terminal 2 — Start the Orchestrator CLI or Showcase
```bat
cd C:\isaac_demo
.venv\Scripts\activate
python agent_demo.py
```
To replay the scripted 3-act showcase with the floating telemetry HUD:
```bat
python demo_showcase.py
```

#### Interactive CLI Operator Shortcuts (`agent_demo.py`)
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

### Dual-Franka Benchmark Results

```bat
python benchmark.py --runs 3
```

**Results (`gpt-oss-120b`, 3 Trials x 8 Scenarios = 24 Episodes): 24/24 (100.0%) Pass Rate** (`69/69` verified physical steps, `13.72 s` mean latency, `22.4 mm` mean XY placement error).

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