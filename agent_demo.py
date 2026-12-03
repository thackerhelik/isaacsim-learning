import inspect
import json
import os
import time
import requests
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

try:
    from langgraph.checkpoint.memory import InMemorySaver as Checkpointer
except ImportError:
    from langgraph.checkpoint.memory import MemorySaver as Checkpointer

try:
    from langchain.agents import create_agent as _agent_factory
    _PROMPT_ARG = "system_prompt"
except ImportError:
    from langgraph.prebuilt import create_react_agent as _agent_factory
    _sig = inspect.signature(_agent_factory).parameters
    _PROMPT_ARG = "prompt" if "prompt" in _sig else "state_modifier"


def make_agent(model, tools, system_prompt, checkpointer=None):
    kwargs = {_PROMPT_ARG: system_prompt}
    if checkpointer is not None:
        kwargs["checkpointer"] = checkpointer
    return _agent_factory(model=model, tools=tools, **kwargs)


SIM_URL = "http://127.0.0.1:8000"
DEMO_DIR = "/mnt/c/isaac_demo" if os.name == "posix" else r"C:\isaac_demo"
SIM_LOG = os.path.join(DEMO_DIR, "demo_logs.jsonl")
AGENT_LOG = os.path.join(DEMO_DIR, "agent_logs.jsonl")
VALID_POSES = ("home", "reach_center", "grasp", "retreat")
SHARED_POSES = ("reach_center", "grasp")


def build_model():
    model_name = os.environ["LLM_MODEL"]
    base_url = os.environ["OPENAI_BASE_URL"]
    api_key = os.environ["OPENAI_API_KEY"]
    print(f"[INIT] Using {model_name} via {base_url}")
    return ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key=api_key,
        temperature=0,
    )


def msg_text(msg) -> str:
    text = getattr(msg, "text", None)
    if text:
        return text
    content = getattr(msg, "content", "")
    return content if isinstance(content, str) else json.dumps(content)


def log_agent(actor: str, action: str, details: dict):
    record = {"ts": round(time.time(), 2), "actor": actor, "action": action, "details": details}
    with open(AGENT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _get_state() -> dict:
    return requests.get(f"{SIM_URL}/state", timeout=5).json()


def _enriched_state() -> dict:
    """Fetch live Isaac Sim state and compute explicit workspace zone to prevent sign errors."""
    s = _get_state()
    y = s["cube_pos"][1]
    if y > 0.15:
        zone = "arm_b_side (positive y — Arm B's side)"
    elif y < -0.15:
        zone = "arm_a_side (negative y — Arm A's side)"
    else:
        zone = "center_shared_zone"
    s["cube_zone"] = zone
    return s


def _command_arm(arm_id: str, pose: str) -> str:
    if pose not in VALID_POSES:
        return json.dumps({"ok": False, "error": f"Invalid pose '{pose}'. Use one of {VALID_POSES}."})

    state = _get_state()

    # Guardrail 1: Block commands to a jammed arm
    if state["arms"][arm_id]["jammed"]:
        log_agent(arm_id, "blocked_jammed", {"pose": pose})
        return json.dumps({
            "ok": False,
            "error": f"{arm_id} is JAMMED at '{state['arms'][arm_id]['target_pose']}' and cannot move to '{pose}'.",
            "arm_state": state["arms"][arm_id],
        })

    # Guardrail 2: Hard collision interlock on the shared center zone
    other_arm = "arm_b" if arm_id == "arm_a" else "arm_a"
    other_pose = state["arms"][other_arm]["target_pose"]
    if pose in SHARED_POSES and other_pose in SHARED_POSES:
        log_agent(arm_id, "blocked_collision", {"pose": pose, "other_arm": other_arm, "other_pose": other_pose})
        return json.dumps({
            "ok": False,
            "error": (
                f"COLLISION BLOCKED: {other_arm} currently occupies '{other_pose}' in the shared zone. "
                f"Move {other_arm} to 'home' or 'retreat' before sending {arm_id} to '{pose}'."
            ),
            "other_arm_state": state["arms"][other_arm],
        })

    resp = requests.post(f"{SIM_URL}/command", json={"arm": arm_id, "pose": pose}, timeout=5)
    body = resp.json()
    if not body.get("accepted", False):
        return json.dumps({"ok": False, "error": body.get("error", "Command rejected")})

    # Wait briefly for the arm to animate in Isaac Sim before reading updated telemetry
    time.sleep(2.0)
    updated = _enriched_state()
    log_agent(arm_id, "moved", {"pose": pose, "cube_pos": updated["cube_pos"]})
    return json.dumps({
        "ok": True,
        "arm": arm_id,
        "pose": pose,
        "arm_state": updated["arms"][arm_id],
        "cube_pos": updated["cube_pos"],
        "cube_zone": updated["cube_zone"],
    })


# --- Scoped tools for Arm A ---
@tool
def get_arm_a_status() -> str:
    """Read Arm A's current joint angles, target pose, and whether it is jammed."""
    print("  [ARM A TOOL] -> get_arm_a_status()")
    return json.dumps(_get_state()["arms"]["arm_a"])


@tool
def move_arm_a(pose: str) -> str:
    """Move Arm A to one of: 'home', 'reach_center', 'grasp', or 'retreat'."""
    print(f"  [ARM A TOOL] -> move_arm_a('{pose}')")
    return _command_arm("arm_a", pose)


# --- Scoped tools for Arm B ---
@tool
def get_arm_b_status() -> str:
    """Read Arm B's current joint angles, target pose, and whether it is jammed."""
    print("  [ARM B TOOL] -> get_arm_b_status()")
    return json.dumps(_get_state()["arms"]["arm_b"])


@tool
def move_arm_b(pose: str) -> str:
    """Move Arm B to one of: 'home', 'reach_center', 'grasp', or 'retreat'."""
    print(f"  [ARM B TOOL] -> move_arm_b('{pose}')")
    return _command_arm("arm_b", pose)


model = build_model()

# --- Specialized Worker Agents ---
arm_a_agent = make_agent(
    model=model,
    tools=[get_arm_a_status, move_arm_a],
    system_prompt=(
        "You are the dedicated controller for Arm A (positioned at y = -0.65). "
        "Execute every requested pose in order using move_arm_a. "
        "If Arm A is jammed or a collision guardrail blocks the move, immediately report the exact error without retrying. "
        "Never claim a pose was reached unless move_arm_a returned ok=true for that exact pose."
    ),
)

arm_b_agent = make_agent(
    model=model,
    tools=[get_arm_b_status, move_arm_b],
    system_prompt=(
        "You are the dedicated controller for Arm B (positioned at y = +0.65). "
        "Execute every requested pose in order using move_arm_b. "
        "If Arm B is jammed or a collision guardrail blocks the move, immediately report the exact error without retrying. "
        "Never claim a pose was reached unless move_arm_b returned ok=true for that exact pose."
    ),
)


# --- Supervisor Tools ---
@tool
def get_world_state() -> str:
    """Inspect live Isaac Sim state: both arms' jammed/pose status, cube [x, y, z], cube_zone, and recent events."""
    print("  [SUPERVISOR TOOL] -> get_world_state()")
    return json.dumps(_enriched_state())


@tool
def delegate_to_arm_a(instruction: str) -> str:
    """Delegate a motion or status task to Arm A's dedicated agent."""
    print(f"\n[SUPERVISOR -> ARM A] {instruction}")
    log_agent("supervisor", "delegate_arm_a", {"instruction": instruction})
    res = arm_a_agent.invoke({"messages": [{"role": "user", "content": instruction}]})
    reply = msg_text(res["messages"][-1])
    print(f"[ARM A -> SUPERVISOR] {reply}")
    return reply


@tool
def delegate_to_arm_b(instruction: str) -> str:
    """Delegate a motion or status task to Arm B's dedicated agent."""
    print(f"\n[SUPERVISOR -> ARM B] {instruction}")
    log_agent("supervisor", "delegate_arm_b", {"instruction": instruction})
    res = arm_b_agent.invoke({"messages": [{"role": "user", "content": instruction}]})
    reply = msg_text(res["messages"][-1])
    print(f"[ARM B -> SUPERVISOR] {reply}")
    return reply


supervisor = make_agent(
    model=model,
    tools=[get_world_state, delegate_to_arm_a, delegate_to_arm_b],
    system_prompt=(
        "You are a multi-robot workcell supervisor coordinating two Franka arms in NVIDIA Isaac Sim:\n"
        "- Arm A is at y = -0.65 (negative y side). Arm B is at y = +0.65 (positive y side).\n"
        "- Valid poses for each arm: 'home', 'reach_center', 'grasp', 'retreat'.\n"
        "Safety & recovery rules:\n"
        "1. Live telemetry: Always trust the [LIVE ISAAC SIM STATE] block and cube_zone field over earlier chat messages. "
        "Call get_world_state again whenever you need to verify state mid-turn.\n"
        "2. Collision avoidance: Never let both arms occupy 'reach_center' or 'grasp' at the same time "
        "(a hard safety interlock will also reject conflicting moves). Retreat one arm before sending the other into the center.\n"
        "3. Fault recovery: If the requested arm is jammed, or cube_zone favors the other arm, automatically re-delegate "
        "to the healthy arm—unless the jammed arm is physically occupying 'reach_center' or 'grasp', in which case escalate to the operator.\n"
        "4. Strict execution grounding: Never claim an arm reached a pose or grasped the cube unless a delegation tool "
        "explicitly confirmed that exact pose in this turn. For multi-step pick-ups, execute BOTH 'reach_center' and 'grasp' before summarizing.\n"
        "Keep final summaries short and concrete for the operator."
    ),
    checkpointer=Checkpointer(),
)


def print_ground_truth():
    s = _enriched_state()
    a = s["arms"]["arm_a"]
    b = s["arms"]["arm_b"]
    print(
        f"[GROUND TRUTH] arm_a={a['target_pose']} (jammed={a['jammed']}) | "
        f"arm_b={b['target_pose']} (jammed={b['jammed']}) | "
        f"cube={s['cube_pos']} ({s['cube_zone']})\n"
    )


def handle_shortcut(cmd: str) -> str | None:
    """Returns 'reset' if the thread_id should rotate, 'handled' for other shortcuts, or None."""
    parts = cmd.strip().lower().split()
    if parts[0] == "/jam" and len(parts) == 2:
        arm = f"arm_{parts[1]}"
        requests.post(f"{SIM_URL}/fault", json={"type": "jam_arm", "arm": arm}, timeout=5)
        time.sleep(0.1)
        print(f"[FAULT INJECTED] Jammed {arm}")
        return "handled"
    if parts[0] == "/unjam" and len(parts) == 2:
        arm = f"arm_{parts[1]}"
        requests.post(f"{SIM_URL}/fault", json={"type": "unjam_arm", "arm": arm}, timeout=5)
        time.sleep(0.1)
        print(f"[FAULT CLEARED] Unjammed {arm}")
        return "handled"
    if parts[0] == "/shift":
        requests.post(f"{SIM_URL}/fault", json={"type": "shift_cube", "position": [0.0, 0.35, 0.35]}, timeout=5)
        time.sleep(0.1)
        print("[FAULT INJECTED] Dropped cube onto Arm B's side [0.0, 0.35, 0.35]")
        return "handled"
    if parts[0] == "/reset":
        requests.post(f"{SIM_URL}/reset", json={}, timeout=5)
        time.sleep(0.3)
        print("[RESET] Simulator reset to home + center cube, rotated agent thread.")
        print_ground_truth()
        return "reset"
    if parts[0] == "/state":
        print_ground_truth()
        return "handled"
    if parts[0] == "/logs":
        print("\n--- Recent Isaac Sim Logs (demo_logs.jsonl) ---")
        if os.path.exists(SIM_LOG):
            with open(SIM_LOG, encoding="utf-8") as f:
                for line in f.readlines()[-10:]:
                    print(" ", line.strip())
        print()
        return "handled"
    return None


if __name__ == "__main__":
    state = _enriched_state()
    print(f"[CONNECTED] Isaac Sim step={state['step']}, cube_pos={state['cube_pos']} ({state['cube_zone']})")
    print("Commands: /jam a | /unjam a | /shift | /reset | /state | /logs | quit")
    print("Or type any natural-language task for the LangGraph Supervisor.\n")

    episode = 1
    config = {"configurable": {"thread_id": f"advisor-demo-{episode}"}}

    while True:
        user_input = input("You > ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            break
        if user_input.startswith("/"):
            outcome = handle_shortcut(user_input)
            if outcome == "reset":
                episode += 1
                config = {"configurable": {"thread_id": f"advisor-demo-{episode}"}}
            if outcome is not None:
                continue

        live = _enriched_state()
        enriched_prompt = (
            f"[LIVE ISAAC SIM STATE — TRUST THIS OVER EARLIER CHAT]\n"
            f"{json.dumps(live)}\n\n"
            f"Operator request: {user_input}"
        )
        result = supervisor.invoke(
            {"messages": [{"role": "user", "content": enriched_prompt}]},
            config=config,
        )
        print(f"\n[SUPERVISOR FINAL] {msg_text(result['messages'][-1])}\n")
        print_ground_truth()