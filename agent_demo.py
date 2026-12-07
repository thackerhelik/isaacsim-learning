import json
import os
import re
import time
from pathlib import Path
from typing import Any, Literal, TypedDict

import requests
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

SIM_URL = os.getenv("SIM_URL", "http://127.0.0.1:8000")
AGENT_LOG = BASE_DIR / "agent_logs.jsonl"
SIM_LOG = BASE_DIR / "demo_logs.jsonl"
MERMAID_FILE = BASE_DIR / "workcell_graph.mmd"
MERMAID_PNG = BASE_DIR / "workcell_graph.png"

VALID_POSES = (
    "home",
    "reach_center",
    "grasp",
    "retreat",
    "place_center",
    "place_arm_a_side",
    "place_arm_b_side",
)
SHARED_POSES = ("reach_center", "grasp", "place_center")
PLACE_EXPECTED_ZONE = {
    "place_center": "center_shared_zone",
    "place_arm_a_side": "arm_a_side",
    "place_arm_b_side": "arm_b_side",
}
MAX_REPLANS = 2


# ---------------------------------------------------------------------------
# Telemetry & Simulator Helpers
# ---------------------------------------------------------------------------
def log_agent_event(event: str, details: dict[str, Any]) -> None:
    record = {"ts": round(time.time(), 2), "event": event, "details": details}
    with AGENT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def read_arm_sim_logs(arm_id: str, limit: int = 12) -> list[dict[str, Any]]:
    """Return only recent simulator events for this arm since the last sim_reset."""
    if not SIM_LOG.exists():
        return []
    events: list[dict[str, Any]] = []
    try:
        with SIM_LOG.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("event") == "sim_reset":
                    events = [rec]
                    continue
                details = rec.get("details", {})
                if details.get("arm") == arm_id or rec.get("event") == "fault_injected":
                    if rec.get("event") == "fault_injected":
                        if details.get("type") != "shift_cube" and details.get("arm") != arm_id:
                            continue
                    events.append(rec)
    except OSError:
        return []
    return events[-limit:]


def classify_cube_zone(pos: list[float]) -> str:
    if len(pos) < 2:
        return "unknown"
    y = pos[1]
    if y < -0.25:
        return "arm_a_side"
    if y > 0.25:
        return "arm_b_side"
    return "center_shared_zone"


def _extract_cube_pos(raw: dict[str, Any]) -> list[float]:
    for key in ("cube_pos", "cube_position", "cube"):
        val = raw.get(key)
        if isinstance(val, dict):
            val = val.get("pos") or val.get("position")
        if isinstance(val, (list, tuple)) and len(val) >= 3:
            return [round(float(v), 3) for v in val[:3]]
    print(f"[WARN] Could not find cube position in /state keys: {list(raw.keys())}")
    return [0.0, 0.0, 0.0]


def fetch_enriched_state() -> dict[str, Any]:
    resp = requests.get(f"{SIM_URL}/state", timeout=5)
    resp.raise_for_status()
    raw = resp.json()

    arms_raw = raw.get("arms", {})
    arms_clean: dict[str, dict[str, Any]] = {}
    for arm_id in ("arm_a", "arm_b"):
        info = arms_raw.get(arm_id, {})
        arms_clean[arm_id] = {
            "target_pose": info.get("target_pose") or info.get("pose", "unknown"),
            "jammed": bool(info.get("jammed", False)),
            "busy": bool(info.get("busy", False)),
            "ik_success": bool(info.get("ik_success", True)),
            "last_error": str(info.get("last_error", "")),
        }

    cube_pos = _extract_cube_pos(raw)
    return {
        "backend": raw.get("backend", "Isaac Sim"),
        "arms": arms_clean,
        "cube_position": cube_pos,
        "cube_zone": classify_cube_zone(cube_pos),
        "cube_lifted": bool(raw.get("cube_lifted", cube_pos[2] >= 0.09)),
    }


def _wait_for_jam_state(
    arm_id: str, expected_jammed: bool, timeout: float = 1.5
) -> dict[str, Any]:
    deadline = time.time() + timeout
    st = fetch_enriched_state()
    while st["arms"][arm_id]["jammed"] != expected_jammed and time.time() < deadline:
        time.sleep(0.1)
        st = fetch_enriched_state()
    return st


def print_ground_truth(state: dict[str, Any] | None = None) -> None:
    try:
        st = state or fetch_enriched_state()
        a = st["arms"]["arm_a"]
        b = st["arms"]["arm_b"]
        print(
            f"[GROUND TRUTH] arm_a={a['target_pose']} (jammed={a['jammed']}) | "
            f"arm_b={b['target_pose']} (jammed={b['jammed']}) | "
            f"cube={st['cube_position']} ({st['cube_zone']}, lifted={st['cube_lifted']})"
        )
    except Exception as exc:
        print(f"[GROUND TRUTH ERROR] Could not reach simulator: {exc}")


# ---------------------------------------------------------------------------
# Graph State & Structured Contracts
# ---------------------------------------------------------------------------
PoseName = Literal[
    "home",
    "reach_center",
    "grasp",
    "retreat",
    "place_center",
    "place_arm_a_side",
    "place_arm_b_side",
]


class PlanStep(TypedDict):
    arm: Literal["arm_a", "arm_b"]
    pose: PoseName


class WorkcellState(TypedDict):
    user_request: str
    world_state: dict[str, Any]
    plan: list[PlanStep]
    step_index: int
    needs_plan: bool
    safety_status: Literal["ok", "replan", "deadlock", "diagnose"]
    safety_reason: str
    planner_message: str
    last_exec: dict[str, Any]
    executed_steps: list[dict[str, Any]]
    replan_count: int
    operator_action: str
    final_response: str
    failed_arm: str
    arm_diagnostics: dict[str, dict[str, Any]]


class PlannerStepModel(BaseModel):
    arm: Literal["arm_a", "arm_b"]
    pose: PoseName


class ArmDiagnosisModel(BaseModel):
    fault_category: Literal[
        "unreachable_ik",
        "grasp_slip",
        "place_miss",
        "hardware_jam",
        "unknown",
    ]
    recurring_fault_count: int = Field(default=1, ge=0)
    recoverable_by_same_arm: bool
    recommended_action: Literal[
        "retry_same_arm",
        "handoff_other_arm",
        "escalate_human",
    ]
    summary: str


class PlannerOutput(BaseModel):
    plan: list[PlannerStepModel] = Field(default_factory=list)
    deadlock: bool = False
    reason: str = ""
    message: str = ""


# ---------------------------------------------------------------------------
# LLM Client & JSON Parsing
# ---------------------------------------------------------------------------
def build_model() -> ChatOpenAI:
    model_name = os.environ["LLM_MODEL"]
    base_url = os.environ["OPENAI_BASE_URL"]
    api_key = os.environ["OPENAI_API_KEY"]
    print(f"[INIT] Using {model_name} via {base_url}")
    return ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key=api_key,
        temperature=0.0,
    )


def _extract_json_block(text: str) -> str:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if brace_match:
        return brace_match.group(0)
    return cleaned


def _parse_planner_output(text: str) -> PlannerOutput:
    data = json.loads(_extract_json_block(text))
    return PlannerOutput.model_validate(data)


PLANNER_SYSTEM_PROMPT = """You are the high-level robotics supervisor for a dual-Franka workcell (arm_a and arm_b).
Valid poses ONLY: "home", "reach_center", "grasp", "retreat", "place_center", "place_arm_a_side", "place_arm_b_side".
Shared center zone poses: "reach_center", "grasp", "place_center".

Strict Rules:
1. Scope: Plan ONLY the pose(s) required for the operator's request. If asked only to hover/move to center, plan ONLY "reach_center". If asked to pick up, chain "reach_center" then "grasp".
2. Reachability & Dual-Arm Handoffs:
   - arm_a can reach "arm_a_side" and "center_shared_zone" (NEVER "arm_b_side").
   - arm_b can reach "arm_b_side" and "center_shared_zone" (NEVER "arm_a_side").
   - To transfer the cube from arm_a_side to arm_b_side, plan a full handoff via the center:
     arm_a(reach_center -> grasp -> place_center -> retreat) then arm_b(reach_center -> grasp -> place_arm_b_side).
   - Mirror the sequence to transfer from arm_b_side to arm_a_side.
   - If an arm is ALREADY holding the cube (target_pose == "grasp" and cube_lifted == true), do NOT re-grasp; plan only the placement/handoff steps.
   - NEVER insert "retreat" or "home" between "grasp" and a "place_*" step for the same arm — both poses open the gripper fingers and will drop the cube.
   - NEVER plan a "place_*" step unless the cube is currently held (cube_lifted == true) OR a "grasp" step precedes it in the same plan. If a prior placement failed and cube_lifted == false, you MUST plan "reach_center" -> "grasp" again before "place_*".
3. Shared-Zone Safety: Only ONE arm may occupy "reach_center", "grasp", or "place_center" at a time. If the other arm is already in a shared pose and is NOT jammed, include a "retreat" step for that arm BEFORE moving the target arm into the shared zone.
4. Jams & Failover: NEVER command a jammed arm (jammed=true). If the requested arm is jammed and the operator explicitly allows recovery/failover with the other arm, plan using the healthy arm.
5. Deadlock Detection: Set "deadlock": true and "plan": [] if (a) a required arm is jammed with no permitted failover, (b) the other arm is jammed inside the shared zone blocking required entry, or (c) the requested arm cannot physically reach the cube's side. Explain clearly in "reason".
6. Spatial Awareness: If the operator does not specify which arm to use for a pickup, use cube_zone ("arm_a_side" -> arm_a, "arm_b_side" -> arm_b, "center_shared_zone" -> healthy available arm).
7. No-Op / Status Queries: If no robot movement is needed, return "plan": [], "deadlock": false, and answer concisely in "message".
8. Specialist Arm Diagnostics: If arm_diagnostics contains a report from arm_a or arm_b, treat its root-cause analysis as authoritative. If recoverable_by_same_arm is false, NEVER retry the exact same failing step on that arm — either fail over to the healthy arm (if the operator allowed failover or did not mandate a specific arm) or immediately set deadlock=true with the specialist's summary as the reason.

Respond with ONLY a single JSON object matching this exact schema:
{
  "plan": [{"arm": "arm_a", "pose": "reach_center"}],
  "deadlock": false,
  "reason": "",
  "message": ""
}"""


ARM_DIAGNOSTIC_SYSTEM_PROMPT = """You are the dedicated local Diagnostic Agent for a single Franka Panda robot arm inside a dual-arm workcell.
You ONLY analyze your own arm's recent simulator logs and telemetry, then report a concise structured root-cause diagnosis to the global Supervisor.

Physical facts:
- arm_a base is at [0.0, -0.65, 0.0] (max reach ~0.855 m; can reach arm_a_side and center_shared_zone, NEVER arm_b_side).
- arm_b base is at [0.0, +0.65, 0.0] (max reach ~0.855 m; can reach arm_b_side and center_shared_zone, NEVER arm_a_side).

Decision rules for recommended_action:
1. "unreachable_ik": If logs show ik_failed because the cube/target is outside this arm's workspace -> recoverable_by_same_arm=false, recommended_action="handoff_other_arm".
2. "hardware_jam": If this arm is currently jammed -> recoverable_by_same_arm=false, recommended_action="escalate_human".
3. "grasp_slip" or "place_miss": If this is the first occurrence -> recoverable_by_same_arm=true, recommended_action="retry_same_arm". If logs show 2 or more consecutive slips/misses since the last sim_reset -> recoverable_by_same_arm=false, recommended_action="escalate_human".
4. "unknown": Use best judgment from logs.

Respond with ONLY a single JSON object matching this exact schema:
{
  "fault_category": "unreachable_ik",
  "recurring_fault_count": 1,
  "recoverable_by_same_arm": false,
  "recommended_action": "handoff_other_arm",
  "summary": "Concise 1-2 sentence root-cause report for the supervisor."
}"""


# ---------------------------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------------------------
def sense_node(state: WorkcellState) -> dict[str, Any]:
    world = fetch_enriched_state()
    print(
        f"[SENSE] arm_a={world['arms']['arm_a']['target_pose']}"
        f"(jam={world['arms']['arm_a']['jammed']}) | "
        f"arm_b={world['arms']['arm_b']['target_pose']}"
        f"(jam={world['arms']['arm_b']['jammed']}) | "
        f"cube_zone={world['cube_zone']}"
    )
    return {"world_state": world}


def make_supervisor_plan_node(llm: ChatOpenAI):
    def supervisor_plan_node(state: WorkcellState) -> dict[str, Any]:
        payload = {
            "user_request": state["user_request"],
            "world_state": state["world_state"],
            "already_executed": state["executed_steps"],
            "prior_safety_feedback": state["safety_reason"],
            "arm_diagnostics": state.get("arm_diagnostics", {}),
        }
        messages = [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(content=json.dumps(payload, indent=2)),
        ]
        response = llm.invoke(messages)
        raw_text = response.content if isinstance(response.content, str) else str(response.content)

        try:
            parsed = _parse_planner_output(raw_text)
        except Exception as exc:
            reason = f"Planner returned invalid JSON plan: {exc}"
            log_agent_event("plan_parse_error", {"error": str(exc), "raw": raw_text[:300]})
            return {
                "plan": [],
                "step_index": 0,
                "needs_plan": True,
                "safety_status": "replan",
                "safety_reason": reason,
                "replan_count": state["replan_count"] + 1,
            }

        steps: list[PlanStep] = [{"arm": s.arm, "pose": s.pose} for s in parsed.plan]
        log_agent_event(
            "plan_generated",
            {
                "steps": steps,
                "deadlock": parsed.deadlock,
                "reason": parsed.reason,
                "replan_count": state["replan_count"],
            },
        )

        if parsed.deadlock:
            print(f"[PLAN] Deadlock flagged: {parsed.reason}")
            return {
                "plan": [],
                "step_index": 0,
                "needs_plan": False,
                "safety_status": "deadlock",
                "safety_reason": parsed.reason or "Unrecoverable workcell deadlock detected.",
                "planner_message": parsed.message,
            }

        step_summary = ", ".join(f"{s['arm']}->{s['pose']}" for s in steps) or "(no motion)"
        print(f"[PLAN] Steps: {step_summary}")
        return {
            "plan": steps,
            "step_index": 0,
            "needs_plan": False,
            "safety_status": "ok",
            "safety_reason": "",
            "planner_message": parsed.message,
        }

    return supervisor_plan_node


def safety_gate_node(state: WorkcellState) -> dict[str, Any]:
    # Preserve deadlocks or parse-error replans already flagged by the planner
    if state["safety_status"] == "deadlock":
        log_agent_event("deadlock_detected", {"reason": state["safety_reason"]})
        return {}
    if state["safety_status"] == "replan":
        return {}

    plan = state["plan"]
    idx = state["step_index"]
    if not plan or idx >= len(plan):
        return {"safety_status": "ok", "safety_reason": ""}

    step = plan[idx]
    arm_id = step["arm"]
    pose = step["pose"]
    other_id = "arm_b" if arm_id == "arm_a" else "arm_a"

    world = state["world_state"]
    arms = world["arms"]
    arm_info = arms[arm_id]
    other_info = arms[other_id]

    # Guardrail 1: Valid pose allowlist
    if pose not in VALID_POSES:
        reason = f"INVALID POSE: '{pose}' is not in {VALID_POSES}."
        print(f"[SAFETY GATE] BLOCKED -> {reason}")
        log_agent_event("blocked_invalid_pose", {"arm": arm_id, "pose": pose})
        return {
            "safety_status": "replan",
            "safety_reason": reason,
            "needs_plan": True,
            "replan_count": state["replan_count"] + 1,
        }

    # Guardrail 2: Target arm jammed
    if arm_info["jammed"]:
        reason = f"JAM BLOCKED: {arm_id} is currently jammed and cannot move to '{pose}'."
        print(f"[SAFETY GATE] BLOCKED -> {reason}")
        log_agent_event("blocked_jammed", {"arm": arm_id, "pose": pose})
        return {
            "safety_status": "replan",
            "safety_reason": reason,
            "needs_plan": True,
            "replan_count": state["replan_count"] + 1,
        }

    # Guardrail 3: Shared-zone mutual exclusion
    if pose in SHARED_POSES and other_info["target_pose"] in SHARED_POSES:
        if other_info["jammed"]:
            reason = (
                f"DEADLOCK: Cannot move {arm_id} to '{pose}' because {other_id} "
                f"is jammed inside the shared zone at '{other_info['target_pose']}'."
            )
            print(f"[SAFETY GATE] DEADLOCK -> {reason}")
            log_agent_event(
                "deadlock_detected",
                {"arm": arm_id, "pose": pose, "blocking_arm": other_id},
            )
            return {
                "safety_status": "deadlock",
                "safety_reason": reason,
            }

        reason = (
            f"COLLISION BLOCKED: {other_id} occupies the shared zone at "
            f"'{other_info['target_pose']}'. Retreat {other_id} before moving {arm_id} to '{pose}'."
        )
        print(f"[SAFETY GATE] BLOCKED -> {reason}")
        log_agent_event(
            "blocked_collision",
            {"arm": arm_id, "pose": pose, "other_arm": other_id, "other_pose": other_info["target_pose"]},
        )
        return {
            "safety_status": "replan",
            "safety_reason": reason,
            "needs_plan": True,
            "replan_count": state["replan_count"] + 1,
        }

    # Guardrail 4: Prevent empty-handed placement
    if pose in PLACE_EXPECTED_ZONE and (
        not world.get("cube_lifted", False) or arm_info["target_pose"] != "grasp"
    ):
        reason = (
            f"EMPTY-HANDED PLACE BLOCKED: Cannot execute '{pose}' with {arm_id} because it is not "
            f"holding the cube (pose={arm_info['target_pose']}, cube_lifted={world.get('cube_lifted', False)}, "
            f"zone={world['cube_zone']}). Re-grasp first."
        )
        print(f"[SAFETY GATE] BLOCKED -> {reason}")
        log_agent_event("blocked_empty_place", {"arm": arm_id, "pose": pose, "reason": reason})
        return {
            "safety_status": "replan",
            "safety_reason": reason,
            "needs_plan": True,
            "replan_count": state["replan_count"] + 1,
        }

    # Guardrail 5: Block repeated attempts on an arm diagnosed as non-recoverable
    diag = (state.get("arm_diagnostics") or {}).get(arm_id)
    if (
        diag
        and diag.get("recoverable_by_same_arm") is False
        and pose in ("reach_center", "grasp")
    ):
        reason = (
            f"DEADLOCK: Blocked repeated '{pose}' on {arm_id} because its diagnostic specialist "
            f"already marked '{diag.get('fault_category')}' as non-recoverable on the same arm."
        )
        print(f"[SAFETY GATE] DEADLOCK -> {reason}")
        log_agent_event(
            "deadlock_detected",
            {
                "arm": arm_id,
                "pose": pose,
                "fault_category": diag.get("fault_category"),
            },
        )
        return {
            "safety_status": "deadlock",
            "safety_reason": reason,
        }

    print(f"[SAFETY GATE] APPROVED -> {arm_id} -> {pose}")
    return {"safety_status": "ok", "safety_reason": ""}


def _execute_arm_command(arm_id: Literal["arm_a", "arm_b"], pose: str) -> dict[str, Any]:
    label = "ARM A" if arm_id == "arm_a" else "ARM B"
    print(f"[{label} WORKER] Executing POST /command ({arm_id} -> {pose})")
    resp = requests.post(
        f"{SIM_URL}/command",
        json={"arm": arm_id, "pose": pose},
        timeout=5,
    )
    accepted = resp.status_code in (200, 202)
    try:
        body = resp.json()
    except ValueError:
        body = {"raw": resp.text}

    log_agent_event(
        "worker_command",
        {"arm": arm_id, "pose": pose, "status_code": resp.status_code, "accepted": accepted},
    )

    if accepted:
        deadline = time.time() + 15.0
        time.sleep(0.15)
        while time.time() < deadline:
            st = fetch_enriched_state()
            if not st["arms"][arm_id]["busy"]:
                break
            time.sleep(0.05)

    return {
        "arm": arm_id,
        "pose": pose,
        "accepted": accepted,
        "status_code": resp.status_code,
        "response": body,
    }


def make_arm_diagnose_node(arm_id: Literal["arm_a", "arm_b"], llm: ChatOpenAI):
    def arm_diagnose_node(state: WorkcellState) -> dict[str, Any]:
        world = state["world_state"]
        arm_logs = read_arm_sim_logs(arm_id, limit=12)

        payload = {
            "arm_id": arm_id,
            "operator_request": state.get("user_request", ""),
            "verification_failure": state.get("safety_reason", ""),
            "arm_telemetry": world["arms"][arm_id],
            "cube_position": world["cube_position"],
            "cube_zone": world["cube_zone"],
            "cube_lifted": world.get("cube_lifted", False),
            "recent_arm_logs": arm_logs,
        }

        try:
            resp = llm.invoke(
                [
                    SystemMessage(content=ARM_DIAGNOSTIC_SYSTEM_PROMPT),
                    HumanMessage(content=json.dumps(payload)),
                ]
            )
            raw_text = resp.content if isinstance(resp.content, str) else str(resp.content)
            diag = ArmDiagnosisModel.model_validate(json.loads(_extract_json_block(raw_text)))
            diag_dict = diag.model_dump()
        except Exception as exc:
            reason_lower = state.get("safety_reason", "").lower()
            if "ik failed" in reason_lower:
                cat, rec_same, action = "unreachable_ik", False, "handoff_other_arm"
            elif world["arms"][arm_id]["jammed"]:
                cat, rec_same, action = "hardware_jam", False, "escalate_human"
            elif "grasp slipped" in reason_lower:
                cat, rec_same, action = "grasp_slip", True, "retry_same_arm"
            elif "place failed" in reason_lower:
                cat, rec_same, action = "place_miss", True, "retry_same_arm"
            else:
                cat, rec_same, action = "unknown", False, "escalate_human"
            diag_dict = {
                "fault_category": cat,
                "recurring_fault_count": 1,
                "recoverable_by_same_arm": rec_same,
                "recommended_action": action,
                "summary": f"Fallback diagnosis ({exc}): {state.get('safety_reason', '')}",
            }

        tag = "ARM A DIAGNOSTIC AGENT" if arm_id == "arm_a" else "ARM B DIAGNOSTIC AGENT"
        print(
            f"[{tag}] category={diag_dict['fault_category']} | "
            f"recoverable={diag_dict['recoverable_by_same_arm']} | "
            f"action={diag_dict['recommended_action']}"
        )
        print(f"[{tag}] Report -> {diag_dict['summary']}")

        log_agent_event("arm_diagnosed", {"arm": arm_id, **diag_dict})

        updated_diags = {**state.get("arm_diagnostics", {}), arm_id: diag_dict}
        enriched_reason = (
            f"[{arm_id} diagnostic report: {diag_dict['fault_category']}, "
            f"recommended={diag_dict['recommended_action']}] {diag_dict['summary']}"
        )

        next_status: Literal["deadlock", "replan"] = (
            "deadlock" if diag_dict["recommended_action"] == "escalate_human" else "replan"
        )
        return {
            "arm_diagnostics": updated_diags,
            "failed_arm": "",
            "safety_status": next_status,
            "safety_reason": enriched_reason,
            "needs_plan": True,
        }

    return arm_diagnose_node


def arm_a_worker_node(state: WorkcellState) -> dict[str, Any]:
    step = state["plan"][state["step_index"]]
    if step["arm"] != "arm_a":
        raise RuntimeError(f"Scope violation: arm_a_worker received command for {step['arm']}")
    return {"last_exec": _execute_arm_command("arm_a", step["pose"])}


def arm_b_worker_node(state: WorkcellState) -> dict[str, Any]:
    step = state["plan"][state["step_index"]]
    if step["arm"] != "arm_b":
        raise RuntimeError(f"Scope violation: arm_b_worker received command for {step['arm']}")
    return {"last_exec": _execute_arm_command("arm_b", step["pose"])}


def verify_node(state: WorkcellState) -> dict[str, Any]:
    exec_info = state["last_exec"]
    arm_id = exec_info["arm"]
    expected_pose = exec_info["pose"]

    fresh_world = fetch_enriched_state()
    actual_pose = fresh_world["arms"][arm_id]["target_pose"]
    arm_jammed = fresh_world["arms"][arm_id]["jammed"]
    ik_ok = fresh_world["arms"][arm_id]["ik_success"]
    cube_lifted = fresh_world["cube_lifted"]

    expected_place_zone = PLACE_EXPECTED_ZONE.get(expected_pose)
    grasp_ok = (expected_pose != "grasp") or cube_lifted
    place_ok = (expected_place_zone is None) or (
        (not cube_lifted) and fresh_world["cube_zone"] == expected_place_zone
    )
    ok = (
        bool(exec_info["accepted"])
        and (actual_pose == expected_pose)
        and not arm_jammed
        and ik_ok
        and grasp_ok
        and place_ok
    )
    log_agent_event(
        "step_verified",
        {
            "arm": arm_id,
            "expected_pose": expected_pose,
            "actual_pose": actual_pose,
            "jammed": arm_jammed,
            "ik_success": ik_ok,
            "cube_lifted": cube_lifted,
            "cube_zone": fresh_world["cube_zone"],
            "ok": ok,
        },
    )

    if not ok:
        if not ik_ok:
            sim_err = fresh_world["arms"][arm_id].get("last_error", "")
            reason = sim_err or (
                f"IK FAILED: Target for '{expected_pose}' (cube at {fresh_world['cube_position']}) "
                f"is out of reach for {arm_id}."
            )
        elif not grasp_ok:
            reason = (
                f"GRASP SLIPPED: {arm_id} completed grasp motion but cube remained "
                f"at z={fresh_world['cube_position'][2]} (lifted=False)."
            )
        elif not place_ok:
            reason = (
                f"PLACE FAILED: Expected cube released in '{expected_place_zone}', "
                f"got zone='{fresh_world['cube_zone']}', lifted={cube_lifted}."
            )
        else:
            reason = (
                f"VERIFICATION FAILED: {arm_id} requested '{expected_pose}' "
                f"(accepted={exec_info['accepted']}), actual='{actual_pose}', jammed={arm_jammed}."
            )
        print(f"[VERIFY] FAILED -> {reason}")
        return {
            "world_state": fresh_world,
            "safety_status": "diagnose",
            "safety_reason": reason,
            "failed_arm": arm_id,
            "needs_plan": True,
            "replan_count": state["replan_count"] + 1,
            "last_exec": {},
        }

    print(f"[VERIFY] Confirmed {arm_id} reached '{actual_pose}'.")
    updated_steps = [
        *state["executed_steps"],
        {"arm": arm_id, "pose": actual_pose, "verified": True},
    ]
    return {
        "world_state": fresh_world,
        "executed_steps": updated_steps,
        "step_index": state["step_index"] + 1,
        "safety_status": "ok",
        "safety_reason": "",
        "failed_arm": "",
        "last_exec": {},
    }


def escalate_human_node(state: WorkcellState) -> dict[str, Any]:
    reason = state["safety_reason"] or "Workcell deadlock requires operator intervention."

    # Pause graph execution and persist state until operator resumes or aborts
    decision = interrupt(
        {
            "reason": reason,
            "user_request": state["user_request"],
            "world_state": state["world_state"],
        }
    )

    decision_str = str(decision).strip().lower()
    log_agent_event("operator_resumed", {"decision": decision_str})

    if decision_str == "retry":
        print("[ESCALATE] Operator resumed task -> re-sensing workcell.")
        return {
            "operator_action": "retry",
            "needs_plan": True,
            "plan": [],
            "step_index": 0,
            "replan_count": 0,
            "safety_status": "ok",
            "safety_reason": "Operator cleared the fault and resumed the suspended task.",
            "failed_arm": "",
            "arm_diagnostics": {},
        }

    print("[ESCALATE] Operator aborted suspended task.")
    return {
        "operator_action": "abort",
        "safety_reason": f"Task aborted by operator after escalation: {reason}",
    }


def summarize_node(state: WorkcellState) -> dict[str, Any]:
    world = state["world_state"]
    a = world["arms"]["arm_a"]
    b = world["arms"]["arm_b"]

    if state["operator_action"] == "abort":
        summary = state["safety_reason"]
    elif state["executed_steps"]:
        step_text = " -> ".join(f"{s['arm']}({s['pose']})" for s in state["executed_steps"])
        summary = (
            f"Completed verified sequence: {step_text}. "
            f"Current state: arm_a={a['target_pose']} (jammed={a['jammed']}), "
            f"arm_b={b['target_pose']} (jammed={b['jammed']})."
        )
    elif state["planner_message"]:
        summary = state["planner_message"]
    else:
        summary = (
            f"No arm motion executed. Current state: arm_a={a['target_pose']} "
            f"(jammed={a['jammed']}), arm_b={b['target_pose']} (jammed={b['jammed']})."
        )

    return {"final_response": summary}


# ---------------------------------------------------------------------------
# Conditional Edge Routers
# ---------------------------------------------------------------------------
def route_after_sense(state: WorkcellState) -> Literal["supervisor_plan", "safety_gate"]:
    return "supervisor_plan" if state["needs_plan"] else "safety_gate"


def route_after_safety(
    state: WorkcellState,
) -> Literal["arm_a_worker", "arm_b_worker", "supervisor_plan", "escalate_human", "summarize"]:
    if state["safety_status"] == "deadlock":
        return "escalate_human"
    if state["safety_status"] == "replan":
        if state["replan_count"] <= MAX_REPLANS:
            return "supervisor_plan"
        return "escalate_human"

    plan = state["plan"]
    idx = state["step_index"]
    if not plan or idx >= len(plan):
        return "summarize"

    target_arm = plan[idx]["arm"]
    return "arm_a_worker" if target_arm == "arm_a" else "arm_b_worker"


def route_after_verify(
    state: WorkcellState,
) -> Literal["sense", "arm_a_diagnose", "arm_b_diagnose", "supervisor_plan", "summarize"]:
    if state["safety_status"] == "diagnose":
        failed = state.get("failed_arm", "")
        if failed == "arm_a":
            return "arm_a_diagnose"
        if failed == "arm_b":
            return "arm_b_diagnose"
        return "supervisor_plan"
    if state["step_index"] < len(state["plan"]):
        return "sense"
    return "summarize"


def route_after_diagnosis(
    state: WorkcellState,
) -> Literal["supervisor_plan", "escalate_human"]:
    if state["safety_status"] == "deadlock" or state["replan_count"] > MAX_REPLANS:
        return "escalate_human"
    return "supervisor_plan"


def route_after_escalation(state: WorkcellState) -> Literal["sense", "summarize"]:
    return "sense" if state["operator_action"] == "retry" else "summarize"


# ---------------------------------------------------------------------------
# Graph Assembly & Mermaid Export
# ---------------------------------------------------------------------------
def build_workcell_graph(llm: ChatOpenAI):
    graph = StateGraph(WorkcellState)

    graph.add_node("sense", sense_node)
    graph.add_node("supervisor_plan", make_supervisor_plan_node(llm))
    graph.add_node("safety_gate", safety_gate_node)
    graph.add_node("arm_a_worker", arm_a_worker_node)
    graph.add_node("arm_b_worker", arm_b_worker_node)
    graph.add_node("arm_a_diagnose", make_arm_diagnose_node("arm_a", llm))
    graph.add_node("arm_b_diagnose", make_arm_diagnose_node("arm_b", llm))
    graph.add_node("verify", verify_node)
    graph.add_node("escalate_human", escalate_human_node)
    graph.add_node("summarize", summarize_node)

    graph.add_edge(START, "sense")
    graph.add_conditional_edges(
        "sense",
        route_after_sense,
        {"supervisor_plan": "supervisor_plan", "safety_gate": "safety_gate"},
    )
    graph.add_edge("supervisor_plan", "safety_gate")
    graph.add_conditional_edges(
        "safety_gate",
        route_after_safety,
        {
            "arm_a_worker": "arm_a_worker",
            "arm_b_worker": "arm_b_worker",
            "supervisor_plan": "supervisor_plan",
            "escalate_human": "escalate_human",
            "summarize": "summarize",
        },
    )
    graph.add_edge("arm_a_worker", "verify")
    graph.add_edge("arm_b_worker", "verify")
    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        {
            "sense": "sense",
            "arm_a_diagnose": "arm_a_diagnose",
            "arm_b_diagnose": "arm_b_diagnose",
            "supervisor_plan": "supervisor_plan",
            "summarize": "summarize",
        },
    )
    for diag_node in ("arm_a_diagnose", "arm_b_diagnose"):
        graph.add_conditional_edges(
            diag_node,
            route_after_diagnosis,
            {
                "supervisor_plan": "supervisor_plan",
                "escalate_human": "escalate_human",
            },
        )
    graph.add_conditional_edges(
        "escalate_human",
        route_after_escalation,
        {"sense": "sense", "summarize": "summarize"},
    )
    graph.add_edge("summarize", END)

    return graph.compile(checkpointer=InMemorySaver())


def export_mermaid_diagram(app) -> str:
    graph = app.get_graph()
    mermaid = graph.draw_mermaid()
    MERMAID_FILE.write_text(mermaid, encoding="utf-8")
    try:
        MERMAID_PNG.write_bytes(graph.draw_mermaid_png())
    except Exception as exc:
        print(f"[WARN] Could not export {MERMAID_PNG.name}: {exc}")
    return mermaid


def get_interrupt_payload(app, config: dict[str, Any]) -> dict[str, Any] | None:
    snapshot = app.get_state(config)
    if not snapshot.next:
        return None
    for task in snapshot.tasks:
        interrupts = getattr(task, "interrupts", None)
        if interrupts:
            value = interrupts[0].value
            return value if isinstance(value, dict) else {"reason": str(value)}
    return {"reason": "Graph paused awaiting operator input."}


# ---------------------------------------------------------------------------
# Operator Shortcuts & Terminal Loop
# ---------------------------------------------------------------------------
def handle_shortcut(cmd: str, app) -> str:
    parts = cmd.strip().lower().split()
    if not parts:
        return "handled"

    if parts[0] == "/state":
        print_ground_truth()
        return "handled"

    if parts[0] == "/reset":
        requests.post(f"{SIM_URL}/reset", json={}, timeout=5)
        time.sleep(0.3)
        print("[RESET] Simulator reset to home + center cube, rotated graph thread.")
        print_ground_truth()
        return "reset"

    if parts[0] in ("/jam", "/unjam") and len(parts) == 2 and parts[1] in ("a", "b"):
        arm_id = f"arm_{parts[1]}"
        expected_jammed = parts[0] == "/jam"
        fault_type = "jam_arm" if expected_jammed else "unjam_arm"
        requests.post(f"{SIM_URL}/fault", json={"type": fault_type, "arm": arm_id}, timeout=5)
        st = _wait_for_jam_state(arm_id, expected_jammed)
        print(f"[FAULT] Sent {fault_type} -> {arm_id}")
        print_ground_truth(st)
        return "handled"

    if parts[0] == "/shift" and len(parts) == 4:
        pos = [float(parts[1]), float(parts[2]), float(parts[3])]
        requests.post(f"{SIM_URL}/fault", json={"type": "shift_cube", "position": pos}, timeout=5)
        time.sleep(0.2)
        print(f"[FAULT] Shifted cube -> {pos}")
        print_ground_truth()
        return "handled"

    if parts[0] == "/logs":
        print(f"--- Recent Isaac Sim Logs ({SIM_LOG.name}) ---")
        if SIM_LOG.exists():
            lines = SIM_LOG.read_text(encoding="utf-8").splitlines()
            for line in lines[-10:]:
                print(f"  {line}")
        else:
            print("  (no logs yet)")
        return "handled"

    if parts[0] == "/agentlogs":
        print(f"--- Recent Agent Logs ({AGENT_LOG.name}) ---")
        if AGENT_LOG.exists():
            lines = AGENT_LOG.read_text(encoding="utf-8").splitlines()
            for line in lines[-10:]:
                print(f"  {line}")
        else:
            print("  (no logs yet)")
        return "handled"

    if parts[0] == "/graph":
        mermaid = export_mermaid_diagram(app)
        print(f"--- Mermaid Graph (saved to {MERMAID_FILE.name}) ---")
        print(mermaid)
        return "handled"

    print(
        "[HELP] Shortcuts: /state | /reset | /jam a|b | /unjam a|b | "
        "/shift x y z | /logs | /agentlogs | /graph | exit"
    )
    return "handled"


def main() -> None:
    llm = build_model()
    app = build_workcell_graph(llm)
    export_mermaid_diagram(app)
    print(f"[INIT] Explicit StateGraph compiled. Mermaid diagram saved to {MERMAID_FILE}")
    print(
        "Shortcuts: /state | /reset | /jam a|b | /unjam a|b | "
        "/shift x y z | /logs | /agentlogs | /graph | exit\n"
    )

    episode = 1
    paused = False

    while True:
        config = {
            "configurable": {"thread_id": f"workcell-ep-{episode}"},
            "recursion_limit": 60,
        }
        prompt_label = "\nPaused (type 'resume', 'abort', or /cmd) > " if paused else "\nYou > "

        try:
            user_input = input(prompt_label).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break

        if user_input.startswith("/"):
            try:
                outcome = handle_shortcut(user_input, app)
                if outcome == "reset":
                    episode += 1
                    if paused:
                        print("[RESET] Cleared paused deadlock task.")
                    paused = False
            except Exception as exc:
                print(f"[SHORTCUT ERROR] {exc}")
            continue

        try:
            if paused:
                choice = user_input.lower()
                if choice in ("resume", "retry", "r"):
                    result = app.invoke(Command(resume="retry"), config=config)
                elif choice in ("abort", "cancel", "a"):
                    result = app.invoke(Command(resume="abort"), config=config)
                else:
                    print("[PAUSED] Run a shortcut (e.g. /unjam b), then type 'resume' or 'abort'.")
                    continue
            else:
                initial_state: WorkcellState = {
                    "user_request": user_input,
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
                result = app.invoke(initial_state, config=config)

            interrupt_payload = get_interrupt_payload(app, config)
            if interrupt_payload is not None:
                paused = True
                log_agent_event(
                    "escalated_human",
                    {
                        "reason": interrupt_payload.get("reason", ""),
                        "user_request": interrupt_payload.get("user_request", ""),
                    },
                )
                print("\n[PAUSED - OPERATOR INTERVENTION REQUIRED]")
                print(f"  Reason : {interrupt_payload.get('reason')}")
                print(f"  Pending: {interrupt_payload.get('user_request')}")
                print("  Action : Fix the fault (e.g. '/unjam b'), then type 'resume' or 'abort'.")
                print_ground_truth()
            else:
                paused = False
                print(f"\n[SUPERVISOR FINAL] {result.get('final_response', '')}")
                print_ground_truth(result.get("world_state"))
                episode += 1

        except Exception as exc:
            print(f"[GRAPH ERROR] {exc}")


if __name__ == "__main__":
    main()