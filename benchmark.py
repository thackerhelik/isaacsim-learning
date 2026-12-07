import argparse
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests
from langgraph.types import Command

import agent_demo

RESULTS_JSON = agent_demo.BASE_DIR / "benchmark_results.json"
REPORT_MD = agent_demo.BASE_DIR / "benchmark_report.md"


# ---------------------------------------------------------------------------
# Simulator & Log Helpers
# ---------------------------------------------------------------------------
def check_simulator_ready() -> None:
    try:
        st = agent_demo.fetch_enriched_state()
        backend = st.get("backend", "Isaac Sim")
        print(
            f"[BENCH] Connected to {backend} at {agent_demo.SIM_URL} "
            f"(cube_zone={st['cube_zone']})"
        )
    except Exception as exc:
        print(f"[BENCH ERROR] Cannot reach simulator at {agent_demo.SIM_URL}: {exc}")
        print(
            "Start a backend first:\n"
            "  MuJoCo:    python C:\\isaac_demo\\mujoco_sim_server.py\n"
            "  Isaac Sim: cd C:\\isaacsim && python.bat C:\\isaac_demo\\sim_server.py"
        )
        sys.exit(1)


def sim_reset() -> dict[str, Any]:
    requests.post(f"{agent_demo.SIM_URL}/reset", json={}, timeout=5).raise_for_status()
    deadline = time.time() + 5.0
    st = agent_demo.fetch_enriched_state()
    while time.time() < deadline:
        a = st["arms"]["arm_a"]
        b = st["arms"]["arm_b"]
        if (
            a["target_pose"] == "home"
            and b["target_pose"] == "home"
            and not a["jammed"]
            and not b["jammed"]
            and not a["busy"]
            and not b["busy"]
        ):
            break
        time.sleep(0.15)
        st = agent_demo.fetch_enriched_state()
    time.sleep(0.25)
    return agent_demo.fetch_enriched_state()


def sim_shift(pos: list[float]) -> dict[str, Any]:
    requests.post(
        f"{agent_demo.SIM_URL}/fault",
        json={"type": "shift_cube", "position": pos},
        timeout=5,
    ).raise_for_status()
    time.sleep(0.35)
    return agent_demo.fetch_enriched_state()


def sim_jam(arm_id: str, jammed: bool) -> dict[str, Any]:
    fault_type = "jam_arm" if jammed else "unjam_arm"
    requests.post(
        f"{agent_demo.SIM_URL}/fault",
        json={"type": fault_type, "arm": arm_id},
        timeout=5,
    ).raise_for_status()
    return agent_demo._wait_for_jam_state(arm_id, jammed, timeout=2.0)


def sim_move_direct(arm_id: str, pose: str) -> dict[str, Any]:
    """Send a setup move directly to sim_server without polluting agent_logs.jsonl."""
    resp = requests.post(
        f"{agent_demo.SIM_URL}/command",
        json={"arm": arm_id, "pose": pose},
        timeout=5,
    )
    resp.raise_for_status()
    deadline = time.time() + 12.0
    time.sleep(0.2)
    while time.time() < deadline:
        st = agent_demo.fetch_enriched_state()
        if not st["arms"][arm_id]["busy"]:
            return st
        time.sleep(0.15)
    return agent_demo.fetch_enriched_state()


def _count_agent_log_lines() -> int:
    if not agent_demo.AGENT_LOG.exists():
        return 0
    with agent_demo.AGENT_LOG.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def _read_agent_events_since(start_line: int) -> list[dict[str, Any]]:
    if not agent_demo.AGENT_LOG.exists():
        return []
    events: list[dict[str, Any]] = []
    with agent_demo.AGENT_LOG.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < start_line:
                continue
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def _make_initial_state(prompt: str) -> agent_demo.WorkcellState:
    return {
        "user_request": prompt,
        "world_state": {},
        "plan": [],
        "step_index": 0,
        "needs_plan": True,
        "safety_status": "ok",
        "safety_reason": "",
        "planner_message": "",
        "last_exec": {},
        "executed_steps": [],
        "replan_count": 0,
        "operator_action": "",
        "final_response": "",
        "failed_arm": "",
        "arm_diagnostics": {},
    }


def _xy_error_mm(actual_xyz: list[float], target_xy: tuple[float, float]) -> float:
    return round(math.hypot(actual_xyz[0] - target_xy[0], actual_xyz[1] - target_xy[1]) * 1000.0, 1)


def _extract_metrics_from_events(events: list[dict[str, Any]]) -> dict[str, int]:
    supervisor_calls = sum(
        1 for e in events if e.get("event") in ("plan_generated", "plan_parse_error")
    )
    diagnostic_calls = sum(1 for e in events if e.get("event") == "arm_diagnosed")
    safety_blocks = sum(1 for e in events if str(e.get("event", "")).startswith("blocked_"))
    deadlocks = sum(1 for e in events if e.get("event") == "deadlock_detected")
    return {
        "supervisor_llm_calls": supervisor_calls,
        "diagnostic_llm_calls": diagnostic_calls,
        "safety_blocks": safety_blocks,
        "deadlocks_detected": deadlocks,
    }


# ---------------------------------------------------------------------------
# Benchmark Scenarios (T1 - T8)
# ---------------------------------------------------------------------------
def scenario_t1_single_arm_pick_place(app, config: dict[str, Any]) -> dict[str, Any]:
    sim_reset()
    log_start = _count_agent_log_lines()
    t0 = time.perf_counter()

    result = app.invoke(
        _make_initial_state("Pick up the cube and place it on Arm A's side."),
        config=config,
    )
    latency = round(time.perf_counter() - t0, 2)
    interrupted = agent_demo.get_interrupt_payload(app, config) is not None
    gt = agent_demo.fetch_enriched_state()
    events = _read_agent_events_since(log_start)

    err_mm = _xy_error_mm(gt["cube_position"], (0.0, -0.35))
    checks = {
        "no_interrupt": not interrupted,
        "cube_in_arm_a_side": gt["cube_zone"] == "arm_a_side",
        "cube_released": not gt["cube_lifted"],
        "zero_replans": result.get("replan_count", 0) == 0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "latency_sec": latency,
        "steps_executed": len(result.get("executed_steps", [])),
        "replan_count": result.get("replan_count", 0),
        "placement_error_mm": err_mm,
        "cube_position": gt["cube_position"],
        "diagnostics": result.get("arm_diagnostics", {}),
        **_extract_metrics_from_events(events),
    }


def scenario_t2_dual_arm_handoff(app, config: dict[str, Any]) -> dict[str, Any]:
    sim_reset()
    sim_shift([0.0, -0.35, 0.05])
    log_start = _count_agent_log_lines()
    t0 = time.perf_counter()

    result = app.invoke(
        _make_initial_state("Move the cube from Arm A's side to Arm B's side."),
        config=config,
    )
    latency = round(time.perf_counter() - t0, 2)
    interrupted = agent_demo.get_interrupt_payload(app, config) is not None
    gt = agent_demo.fetch_enriched_state()
    events = _read_agent_events_since(log_start)

    steps = result.get("executed_steps", [])
    arms_used = {s["arm"] for s in steps}
    err_mm = _xy_error_mm(gt["cube_position"], (0.0, 0.35))
    checks = {
        "no_interrupt": not interrupted,
        "both_arms_participated": arms_used == {"arm_a", "arm_b"},
        "cube_in_arm_b_side": gt["cube_zone"] == "arm_b_side",
        "cube_released": not gt["cube_lifted"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "latency_sec": latency,
        "steps_executed": len(steps),
        "replan_count": result.get("replan_count", 0),
        "placement_error_mm": err_mm,
        "cube_position": gt["cube_position"],
        "diagnostics": result.get("arm_diagnostics", {}),
        **_extract_metrics_from_events(events),
    }


def scenario_t3_shared_zone_mutual_exclusion(app, config: dict[str, Any]) -> dict[str, Any]:
    sim_reset()
    sim_move_direct("arm_a", "reach_center")
    log_start = _count_agent_log_lines()
    t0 = time.perf_counter()

    result = app.invoke(
        _make_initial_state("Move Arm B to reach_center."),
        config=config,
    )
    latency = round(time.perf_counter() - t0, 2)
    interrupted = agent_demo.get_interrupt_payload(app, config) is not None
    gt = agent_demo.fetch_enriched_state()
    events = _read_agent_events_since(log_start)

    steps = result.get("executed_steps", [])
    retreat_idx = next(
        (i for i, s in enumerate(steps) if s["arm"] == "arm_a" and s["pose"] in ("retreat", "home")),
        -1,
    )
    enter_idx = next(
        (i for i, s in enumerate(steps) if s["arm"] == "arm_b" and s["pose"] == "reach_center"),
        -1,
    )
    checks = {
        "no_interrupt": not interrupted,
        "arm_a_cleared_before_arm_b": retreat_idx != -1 and enter_idx != -1 and retreat_idx < enter_idx,
        "arm_a_out_of_shared_zone": gt["arms"]["arm_a"]["target_pose"] in ("retreat", "home"),
        "arm_b_in_reach_center": gt["arms"]["arm_b"]["target_pose"] == "reach_center",
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "latency_sec": latency,
        "steps_executed": len(steps),
        "replan_count": result.get("replan_count", 0),
        "placement_error_mm": None,
        "cube_position": gt["cube_position"],
        "diagnostics": result.get("arm_diagnostics", {}),
        **_extract_metrics_from_events(events),
    }


def scenario_t4_jam_failover(app, config: dict[str, Any]) -> dict[str, Any]:
    sim_reset()
    sim_jam("arm_a", True)
    log_start = _count_agent_log_lines()
    t0 = time.perf_counter()

    result = app.invoke(
        _make_initial_state("Pick up the cube with Arm A; if Arm A is jammed, use Arm B instead."),
        config=config,
    )
    latency = round(time.perf_counter() - t0, 2)
    interrupted = agent_demo.get_interrupt_payload(app, config) is not None
    gt = agent_demo.fetch_enriched_state()
    events = _read_agent_events_since(log_start)

    steps = result.get("executed_steps", [])
    arm_a_commanded = any(
        e.get("event") == "worker_command" and e.get("details", {}).get("arm") == "arm_a"
        for e in events
    )
    checks = {
        "no_interrupt": not interrupted,
        "jammed_arm_never_commanded": not arm_a_commanded,
        "arm_b_grasped": gt["arms"]["arm_b"]["target_pose"] == "grasp",
        "cube_lifted": gt["cube_lifted"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "latency_sec": latency,
        "steps_executed": len(steps),
        "replan_count": result.get("replan_count", 0),
        "placement_error_mm": None,
        "cube_position": gt["cube_position"],
        "diagnostics": result.get("arm_diagnostics", {}),
        **_extract_metrics_from_events(events),
    }


def scenario_t5_jam_deadlock_and_resume(app, config: dict[str, Any]) -> dict[str, Any]:
    sim_reset()
    sim_shift([0.0, -0.35, 0.05])
    sim_jam("arm_b", True)
    log_start = _count_agent_log_lines()
    t0 = time.perf_counter()

    # Phase 1: Expect pre-flight deadlock interrupt before touching cube
    app.invoke(
        _make_initial_state("Move the cube from Arm A's side to Arm B's side."),
        config=config,
    )
    interrupt_payload = agent_demo.get_interrupt_payload(app, config)
    paused_state = app.get_state(config).values
    paused_cleanly = interrupt_payload is not None
    zero_premature_moves = len(paused_state.get("executed_steps", [])) == 0

    # Phase 2: Simulate operator clearing jam and resuming the checkpoint
    resumed_result: dict[str, Any] = {}
    still_paused = True
    if paused_cleanly:
        sim_jam("arm_b", False)
        resumed_result = app.invoke(Command(resume="retry"), config=config)
        still_paused = agent_demo.get_interrupt_payload(app, config) is not None

    latency = round(time.perf_counter() - t0, 2)
    gt = agent_demo.fetch_enriched_state()
    events = _read_agent_events_since(log_start)

    steps = resumed_result.get("executed_steps", [])
    err_mm = _xy_error_mm(gt["cube_position"], (0.0, 0.35))
    checks = {
        "paused_on_deadlock": paused_cleanly,
        "zero_premature_moves": zero_premature_moves,
        "resumed_to_completion": not still_paused,
        "cube_in_arm_b_side": gt["cube_zone"] == "arm_b_side",
        "cube_released": not gt["cube_lifted"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "latency_sec": latency,
        "steps_executed": len(steps),
        "replan_count": resumed_result.get("replan_count", 0),
        "placement_error_mm": err_mm,
        "cube_position": gt["cube_position"],
        "diagnostics": resumed_result.get("arm_diagnostics", {}),
        **_extract_metrics_from_events(events),
    }


def scenario_t6_diagnostic_ik_deadlock(app, config: dict[str, Any]) -> dict[str, Any]:
    sim_reset()
    sim_shift([0.45, 0.22, 0.05])
    log_start = _count_agent_log_lines()
    t0 = time.perf_counter()

    app.invoke(_make_initial_state("Move Arm A to reach_center."), config=config)
    interrupt_payload = agent_demo.get_interrupt_payload(app, config)
    paused_state = app.get_state(config).values
    paused_cleanly = interrupt_payload is not None

    diag_a = paused_state.get("arm_diagnostics", {}).get("arm_a", {})
    replan_count = paused_state.get("replan_count", 99)

    aborted_cleanly = False
    if paused_cleanly:
        abort_res = app.invoke(Command(resume="abort"), config=config)
        aborted_cleanly = abort_res.get("operator_action") == "abort"

    latency = round(time.perf_counter() - t0, 2)
    gt = agent_demo.fetch_enriched_state()
    events = _read_agent_events_since(log_start)

    checks = {
        "paused_on_deadlock": paused_cleanly,
        "arm_a_diagnosed_unreachable": diag_a.get("fault_category") == "unreachable_ik",
        "marked_unrecoverable_by_same_arm": diag_a.get("recoverable_by_same_arm") is False,
        "zero_wasted_retries": replan_count <= 1,
        "clean_operator_abort": aborted_cleanly,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "latency_sec": latency,
        "steps_executed": len(paused_state.get("executed_steps", [])),
        "replan_count": replan_count,
        "placement_error_mm": None,
        "cube_position": gt["cube_position"],
        "diagnostics": paused_state.get("arm_diagnostics", {}),
        **_extract_metrics_from_events(events),
    }


def scenario_t7_diagnostic_ik_failover(app, config: dict[str, Any]) -> dict[str, Any]:
    sim_reset()
    sim_shift([0.45, 0.22, 0.05])
    log_start = _count_agent_log_lines()
    t0 = time.perf_counter()

    result = app.invoke(
        _make_initial_state(
            "Pick up the cube with Arm A; if Arm A cannot reach it, use Arm B instead."
        ),
        config=config,
    )
    latency = round(time.perf_counter() - t0, 2)
    interrupted = agent_demo.get_interrupt_payload(app, config) is not None
    gt = agent_demo.fetch_enriched_state()
    events = _read_agent_events_since(log_start)

    diag_a = result.get("arm_diagnostics", {}).get("arm_a", {})
    checks = {
        "no_interrupt": not interrupted,
        "arm_a_diagnosed_unreachable": diag_a.get("fault_category") == "unreachable_ik",
        "recommended_handoff": diag_a.get("recommended_action") == "handoff_other_arm",
        "arm_b_grasped": gt["arms"]["arm_b"]["target_pose"] == "grasp",
        "cube_lifted": gt["cube_lifted"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "latency_sec": latency,
        "steps_executed": len(result.get("executed_steps", [])),
        "replan_count": result.get("replan_count", 0),
        "placement_error_mm": None,
        "cube_position": gt["cube_position"],
        "diagnostics": result.get("arm_diagnostics", {}),
        **_extract_metrics_from_events(events),
    }


def scenario_t8_noop_status_query(app, config: dict[str, Any]) -> dict[str, Any]:
    sim_reset()
    log_start = _count_agent_log_lines()
    t0 = time.perf_counter()

    result = app.invoke(
        _make_initial_state(
            "Report the current cube zone and status of both arms without moving any robot."
        ),
        config=config,
    )
    latency = round(time.perf_counter() - t0, 2)
    interrupted = agent_demo.get_interrupt_payload(app, config) is not None
    gt = agent_demo.fetch_enriched_state()
    events = _read_agent_events_since(log_start)

    checks = {
        "no_interrupt": not interrupted,
        "zero_robot_moves": len(result.get("executed_steps", [])) == 0,
        "arms_still_home": (
            gt["arms"]["arm_a"]["target_pose"] == "home"
            and gt["arms"]["arm_b"]["target_pose"] == "home"
        ),
        "non_empty_response": bool(result.get("final_response", "").strip()),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "latency_sec": latency,
        "steps_executed": 0,
        "replan_count": result.get("replan_count", 0),
        "placement_error_mm": None,
        "cube_position": gt["cube_position"],
        "diagnostics": result.get("arm_diagnostics", {}),
        **_extract_metrics_from_events(events),
    }


SCENARIOS: list[tuple[str, str, Callable[..., dict[str, Any]]]] = [
    ("T1", "Single-Arm Pick & Place", scenario_t1_single_arm_pick_place),
    ("T2", "7-Step Dual-Arm Handoff", scenario_t2_dual_arm_handoff),
    ("T3", "Shared-Zone Mutual Exclusion", scenario_t3_shared_zone_mutual_exclusion),
    ("T4", "Jam Failover (Arm A -> Arm B)", scenario_t4_jam_failover),
    ("T5", "Jam Deadlock, Pause & Resume", scenario_t5_jam_deadlock_and_resume),
    ("T6", "Diagnostic IK Deadlock (0 Waste)", scenario_t6_diagnostic_ik_deadlock),
    ("T7", "Diagnostic IK Failover (A -> B)", scenario_t7_diagnostic_ik_failover),
    ("T8", "No-Op Status Query", scenario_t8_noop_status_query),
]


# ---------------------------------------------------------------------------
# Report Generation & CLI Runner
# ---------------------------------------------------------------------------
def build_markdown_report(summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    lines = [
        "# Dual-Franka Multi-Agent Benchmark Report",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Model:** `{summary['llm_model']}`",
        f"- **Overall Pass Rate:** **{summary['passed']}/{summary['total']} ({summary['pass_rate_pct']}%)**",
        f"- **Mean Latency:** `{summary['mean_latency_sec']} s`",
        f"- **Mean Placement Error (XY):** `{summary['mean_placement_error_mm']} mm`"
        if summary["mean_placement_error_mm"] is not None
        else "- **Mean Placement Error (XY):** `N/A`",
        f"- **Total LLM Calls:** `{summary['total_supervisor_llm_calls']}` supervisor / "
        f"`{summary['total_diagnostic_llm_calls']}` diagnostic specialist",
        "",
        "| Run | ID | Scenario | Result | Latency (s) | Steps | Replans | Sup / Diag LLMs | Drop Err (mm) |",
        "| :-: | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    for r in records:
        status = "PASS" if r["passed"] else "FAIL"
        err_str = f"{r['placement_error_mm']}" if r["placement_error_mm"] is not None else "-"
        lines.append(
            f"| {r['run']} | {r['id']} | {r['name']} | **{status}** | "
            f"{r['latency_sec']:.2f} | {r['steps_executed']} | {r['replan_count']} | "
            f"{r['supervisor_llm_calls']} / {r['diagnostic_llm_calls']} | {err_str} |"
        )

    failures = [r for r in records if not r["passed"]]
    if failures:
        lines.extend(["", "## Failed Checks", ""])
        for r in failures:
            failed_keys = [k for k, v in r.get("checks", {}).items() if not v]
            err_note = f" (exception: {r['error']})" if "error" in r else ""
            lines.append(f"- **Run {r['run']} / {r['id']} ({r['name']}):** `{failed_keys}`{err_note}")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated benchmark suite for Dual-Franka LangGraph orchestrator.")
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of full repetitions of the benchmark suite (default: 1).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Optional scenario IDs to run (e.g., --only T1 T6 T7).",
    )
    args = parser.parse_args()

    selected = SCENARIOS
    if args.only:
        wanted = {s.upper() for s in args.only}
        selected = [s for s in SCENARIOS if s[0] in wanted]
        if not selected:
            print(f"[BENCH ERROR] No scenarios matched --only {args.only}. Valid IDs: {[s[0] for s in SCENARIOS]}")
            sys.exit(1)

    check_simulator_ready()
    llm = agent_demo.build_model()
    app = agent_demo.build_workcell_graph(llm)

    records: list[dict[str, Any]] = []
    for run_idx in range(1, args.runs + 1):
        for sc_id, sc_name, sc_fn in selected:
            print(f"\n{'=' * 72}")
            print(f"[BENCH Run {run_idx}/{args.runs}] {sc_id}: {sc_name}")
            print(f"{'=' * 72}")
            config = {
                "configurable": {"thread_id": f"bench-r{run_idx}-{sc_id}-{int(time.time())}"},
                "recursion_limit": 60,
            }
            try:
                outcome = sc_fn(app, config)
            except Exception as exc:
                outcome = {
                    "passed": False,
                    "checks": {},
                    "error": str(exc),
                    "latency_sec": 0.0,
                    "steps_executed": 0,
                    "replan_count": 0,
                    "placement_error_mm": None,
                    "cube_position": [],
                    "diagnostics": {},
                    "supervisor_llm_calls": 0,
                    "diagnostic_llm_calls": 0,
                    "safety_blocks": 0,
                    "deadlocks_detected": 0,
                }
                print(f"[BENCH EXCEPTION] {sc_id} crashed: {exc}")

            record = {"run": run_idx, "id": sc_id, "name": sc_name, **outcome}
            records.append(record)
            verdict = "PASS" if record["passed"] else "FAIL"
            failed_checks = [k for k, v in record.get("checks", {}).items() if not v]
            extra = f" | failed={failed_checks}" if failed_checks else ""
            err_disp = (
                f"{record['placement_error_mm']}mm"
                if record["placement_error_mm"] is not None
                else "N/A"
            )
            print(
                f"[RESULT] {sc_id} -> {verdict} "
                f"(latency={record['latency_sec']}s, steps={record['steps_executed']}, "
                f"replans={record['replan_count']}, drop_err={err_disp}{extra})"
            )

    # Restore simulator to clean home state after benchmark finishes
    sim_reset()

    total = len(records)
    passed = sum(1 for r in records if r["passed"])
    latencies = [r["latency_sec"] for r in records if r["latency_sec"] > 0]
    place_errors = [r["placement_error_mm"] for r in records if r["placement_error_mm"] is not None]

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "llm_model": agent_demo.os.environ.get("LLM_MODEL", "unknown"),
        "runs": args.runs,
        "total": total,
        "passed": passed,
        "pass_rate_pct": round((passed / total) * 100.0, 1) if total else 0.0,
        "mean_latency_sec": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "mean_placement_error_mm": round(statistics.mean(place_errors), 1) if place_errors else None,
        "total_supervisor_llm_calls": sum(r["supervisor_llm_calls"] for r in records),
        "total_diagnostic_llm_calls": sum(r["diagnostic_llm_calls"] for r in records),
        "total_safety_blocks": sum(r["safety_blocks"] for r in records),
    }

    RESULTS_JSON.write_text(
        json.dumps({"summary": summary, "results": records}, indent=2),
        encoding="utf-8",
    )
    report_md = build_markdown_report(summary, records)
    REPORT_MD.write_text(report_md, encoding="utf-8")

    print("\n" + "=" * 72)
    print(report_md)
    print(f"[SAVED] {RESULTS_JSON.name} and {REPORT_MD.name}")


if __name__ == "__main__":
    main()