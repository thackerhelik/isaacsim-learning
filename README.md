# Hierarchical Multi-Agent Robotic Assembly (MuJoCo / Isaac Sim + LangGraph)

An industrial-style, closed-loop multi-agent robotics orchestrator built with **LangGraph** and physics simulation (**MuJoCo** & **NVIDIA Isaac Sim**).

Deterministic topology-agnostic routing, congestion-aware parallel wave execution, and closed-form 3D analytical IK keep routine manipulation fast and predictable, while LLM agents handle **global task planning (`supervisor_plan`)** and **parallel per-arm fault diagnosis (`arm_diagnose`)** grounded in live workcell telemetry and structured event logs.

---

## Table of Contents
1. [Multi-Arm Cooperative Assembly Workcell (6-Arm 24-Block & 4-Arm — MuJoCo + LangGraph)](#1-multi-arm-cooperative-assembly-workcell-6-arm-24-block--4-arm--mujoco--langgraph)
  - [Architecture](#architecture)
  - [Repository Structure](#repository-structure)
  - [Setup & Environment](#setup--environment)
  - [Running the Multi-Arm System](#running-the-multi-arm-system)
  - [Stress Testing & Hard-Fault Validation](#stress-testing--hard-fault-validation)
  - [6-Arm 24-Block Validation Results](#6-arm-24-block-validation-results)
  - [4-Arm Baseline Benchmark Results](#4-arm-baseline-benchmark-results)
2. [Dual-Franka Workcell Foundation (Isaac Sim + LangGraph)](#2-dual-franka-workcell-foundation-isaac-sim--langgraph)
  - [Demo & Architecture](#demo--architecture)
  - [Running the Dual-Franka System](#running-the-dual-franka-system)
  - [Dual-Franka Benchmark Results](#dual-franka-benchmark-results)

---

## 1. Multi-Arm Cooperative Assembly Workcell (6-Arm 24-Block & 4-Arm — MuJoCo + LangGraph)

A topology-agnostic cooperative assembly orchestrator scaling from 4-arm cells (`base4`, `stairs6`, `tower8`) to **6-arm, 6-tier hexagonal 24-block DAG workcells** (`hex_arch24`, `hex_ziggurat24`). Arms relay parts across shared transfer pads (`pad_12`–`pad_61` / `pad_n`, `pad_s`), recover autonomously from transient grasp slips, gripper stalls, and block perturbations, gracefully drain reachable work under terminal hardware failures (`mid_motion_jam`, `placement_drift`, `reach_degradation`), and escalate true topological deadlocks to a human operator via LangGraph `interrupt()`.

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