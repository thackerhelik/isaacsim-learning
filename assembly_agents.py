import argparse
import json
import math
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import requests
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

SIM_URL = os.getenv("SIM_URL", "http://127.0.0.1:8000")
SIM_LOG = BASE_DIR / "assembly_sim_logs.jsonl"
AGENT_LOG = BASE_DIR / "assembly_agent_logs.jsonl"
MERMAID_FILE = BASE_DIR / "assembly_graph.mmd"
MERMAID_PNG = BASE_DIR / "assembly_graph.png"

MAX_REPLANS_PER_WAVE = 3
MAX_WAVES = 200


# ---------------------------------------------------------------------------
# Reducers for Parallel LangGraph Send() Fan-In
# ---------------------------------------------------------------------------
def resettable_list_reducer(existing: list[Any], update: list[Any]) -> list[Any]:
    if update and update[0] == "__RESET__":
        return list(update[1:])
    return existing + update


def rolling_messages_reducer(
    existing: list[dict[str, Any]], update: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if update and update[0] == "__RESET__":
        return list(update[1:])[-24:]
    return (existing + update)[-24:]


# ---------------------------------------------------------------------------
# Logging & Simulator Helpers
# ---------------------------------------------------------------------------
def log_agent_event(event: str, details: dict[str, Any]) -> None:
    record = {"ts": round(time.time(), 2), "event": event, "details": details}
    with AGENT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def fetch_state(sim_url: str = SIM_URL) -> dict[str, Any]:
    resp = requests.get(f"{sim_url}/state", timeout=5)
    resp.raise_for_status()
    return resp.json()


def read_arm_sim_logs(arm_id: str, limit: int = 15) -> list[dict[str, Any]]:
    """Return recent simulator events for this specific arm since the last sim_reset."""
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
                if details.get("arm") == arm_id or rec.get("event") == "block_perturbation":
                    events.append(rec)
    except OSError:
        return []
    return events[-limit:]


def print_workcell_summary(world: dict[str, Any]) -> None:
    bp = world.get("blueprint", [])
    done = sum(1 for s in bp if s["status"] == "verified")
    arm_bits = []
    for aid, info in world.get("arms", {}).items():
        tag = f"{aid}({info['color'][0].upper()}):hold={info['holding'] or '-'},z={info['zone']}"
        if info["jammed"]:
            tag += "[JAM]"
        if info["max_reach"] < 0.85:
            tag += f"[R={info['max_reach']:.2f}]"
        arm_bits.append(tag)
    print(f"[STATE] bp={world.get('blueprint_name')} ({done}/{len(bp)} verified) | " + " | ".join(arm_bits))


# ---------------------------------------------------------------------------
# Healthy-Ring Topology & Multi-Hop DAG Router
# ---------------------------------------------------------------------------
def _build_pad_adjacency(world: dict[str, Any]) -> dict[str, list[tuple[str, str]]]:
    """Map arm_id -> [(neighbor_arm, pad_id), ...] for healthy, reachable, unblocked pads."""
    arms = world["arms"]
    pads = world["pads"]
    adj: dict[str, list[tuple[str, str]]] = {aid: [] for aid in arms}

    for pid, pinfo in pads.items():
        pair = pinfo["arms"]
        if len(pair) != 2:
            continue
        a1, a2 = pair[0], pair[1]
        # Skip pad if a jammed arm is parked directly on top of it
        if any(arms[a]["jammed"] and arms[a]["zone"] == pid for a in pair):
            continue
        px, py, _ = pinfo["pos"]
        ok_a1 = (
            not arms[a1]["jammed"]
            and math.hypot(px - arms[a1]["base_pos"][0], py - arms[a1]["base_pos"][1]) <= arms[a1]["max_reach"]
        )
        ok_a2 = (
            not arms[a2]["jammed"]
            and math.hypot(px - arms[a2]["base_pos"][0], py - arms[a2]["base_pos"][1]) <= arms[a2]["max_reach"]
        )
        if ok_a1 and ok_a2:
            adj[a1].append((a2, pid))
            adj[a2].append((a1, pid))
    return adj


def _shortest_arm_path(
    adj: dict[str, list[tuple[str, str]]],
    start_arm: str,
    goal_arm: str,
    blocked_first_pad: str | None = None,
) -> list[tuple[str, str | None]] | None:
    """BFS returning [(arm_id, outgoing_pad_or_None), ...] from start_arm to goal_arm."""
    if start_arm == goal_arm:
        return [(start_arm, None)]
    q: deque[tuple[str, list[tuple[str, str | None]]]] = deque([(start_arm, [])])
    visited = {start_arm}
    while q:
        cur, path = q.popleft()
        for nxt, pid in adj.get(cur, []):
            if not path and blocked_first_pad is not None and pid == blocked_first_pad:
                continue
            if nxt in visited:
                continue
            new_path = path + [(cur, pid)]
            if nxt == goal_arm:
                return new_path + [(goal_arm, None)]
            visited.add(nxt)
            q.append((nxt, new_path))
    return None


def _arm_can_place_slot(world: dict[str, Any], aid: str, slot: dict[str, Any], arm_diags: dict[str, Any]) -> bool:
    info = world["arms"][aid]
    if info["jammed"]:
        return False
    bx, by, _ = info["base_pos"]
    tx, ty, _ = slot["target_pos"]
    if math.hypot(tx - bx, ty - by) > info["max_reach"]:
        return False
    drift = info.get("placement_drift") or [0.0, 0.0]
    has_real_drift = math.hypot(drift[0], drift[1]) > 0.015
    diag = arm_diags.get(aid)
    if diag and diag.get("recoverable_by_same_arm") is False:
        cat = diag.get("fault_category")
        if cat == "placement_drift" and has_real_drift:
            return False
    return True


def compute_routing_advisory(
    world: dict[str, Any], arm_diags: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """
    Compute live multi-hop routing paths over healthy arms/pads and propose a
    conflict-free parallel wave respecting build_zone mutex and pad mutex.
    """
    arms = world["arms"]
    pads = world["pads"]
    blocks = world["blocks"]
    blueprint = world["blueprint"]

    adj = _build_pad_adjacency(world)
    remaining = [s for s in blueprint if s["status"] != "verified"]
    if not remaining:
        return {
            "complete": True,
            "feasible_slots": [],
            "blocked_slots": [],
            "recommended_wave": [],
            "deadlock_reason": "",
        }

    # Check if a jammed arm permanently occupies the central build_zone
    jammed_in_build = [aid for aid, info in arms.items() if info["jammed"] and info["zone"] == "build_zone"]
    if jammed_in_build:
        return {
            "complete": False,
            "feasible_slots": [],
            "blocked_slots": [s["slot_id"] for s in remaining],
            "recommended_wave": [],
            "deadlock_reason": (
                f"TOPOLOGICAL DEADLOCK: {jammed_in_build[0]} is jammed inside the central build_zone, "
                "blocking all further placements."
            ),
        }

    # Sort: unlocked first, then lower layer first
    remaining.sort(key=lambda s: (0 if s["unlocked"] else 1, s["layer"], s["slot_id"]))
    unlocked_slots = [s for s in remaining if s["unlocked"]]

    # Track blocks already verified in slots or held by jammed arms
    locked_blocks = {s["occupant_block"] for s in blueprint if s["status"] == "verified" and s["occupant_block"]}
    for aid, info in arms.items():
        if info["jammed"] and info["holding"]:
            locked_blocks.add(info["holding"])

    # Assign the best available block + shortest unblocked healthy route to each unlocked slot
    # Priority: 0) already held by healthy arm, 1) on pad / table_loose, 2) private bin
    assigned_blocks: set[str] = set()
    slot_plans: list[dict[str, Any]] = []
    blocked_slots: list[dict[str, Any]] = []

    for slot in unlocked_slots:
        sid = slot["slot_id"]
        need_color = slot["color"]
        owner = slot["owner_arm"]

        if not _arm_can_place_slot(world, owner, slot, arm_diags):
            reason = (
                f"{owner} is jammed"
                if arms[owner]["jammed"]
                else f"{owner} cannot reliably place at {sid} (reach={arms[owner]['max_reach']:.2f}m, drift={arms[owner]['placement_drift']})"
            )
            blocked_slots.append({"slot_id": sid, "owner_arm": owner, "reason": reason})
            continue

        # Candidate tuple: (tier, next_pad_blocked, path_len, busy_hand, block_id, actor_arm, path)
        candidates: list[tuple[int, int, int, int, str, str, list[tuple[str, str | None]]]] = []
        for bid, binfo in blocks.items():
            if binfo["color"] != need_color or bid in locked_blocks or bid in assigned_blocks:
                continue

            held_by = binfo["held_by"]
            if held_by is not None:
                if arms[held_by]["jammed"]:
                    continue
                just_picked_pad = arms[held_by]["zone"] if arms[held_by]["zone"].startswith("pad_") else None
                path = _shortest_arm_path(adj, held_by, owner, blocked_first_pad=just_picked_pad)
                if path is None:
                    path = _shortest_arm_path(adj, held_by, owner)
                if path is not None:
                    next_blocked = sum(1 for _, _p in path if _p and pads[_p]["occupant_blocks"])
                    candidates.append((0, next_blocked, len(path), 0, bid, held_by, path))
                continue

            # Free block (pad, loose, or bin): evaluate every healthy arm that can reach it
            reachable_healthy = [a for a in binfo["reachable_by"] if not arms[a]["jammed"]]
            if not reachable_healthy:
                continue
            tier = 1 if (binfo["zone"].startswith("pad_") or binfo["zone"] == "table_loose") else 2
            blocked_pad = binfo["zone"] if binfo["zone"].startswith("pad_") else None
            for start_a in reachable_healthy:
                if binfo["zone"].startswith("pad_") and any(
                    arms[x]["jammed"] and arms[x]["zone"] == binfo["zone"]
                    for x in pads[binfo["zone"]]["arms"]
                ):
                    continue
                path = _shortest_arm_path(adj, start_a, owner, blocked_first_pad=blocked_pad)
                if path is not None:
                    next_blocked = sum(1 for _, _p in path if _p and pads[_p]["occupant_blocks"])
                    busy_hand = 1 if arms[start_a]["holding"] is not None else 0
                    candidates.append((tier, next_blocked, len(path), busy_hand, bid, start_a, path))

        if not candidates:
            blocked_slots.append(
                {
                    "slot_id": sid,
                    "owner_arm": owner,
                    "reason": f"No healthy path exists to deliver a '{need_color}' block to {owner} for {sid}.",
                }
            )
            continue

        other_ready_arms = {
            s["owner_arm"]
            for s in world["blueprint"]
            if s["slot_id"] != sid and s.get("status") != "verified" and s.get("unlocked") and s["color"] == need_color
        }
        candidates.sort(
            key=lambda x: (
                1 if (x[0] == 0 and x[5] != owner and x[5] in other_ready_arms) else 0,
                1 if x[0] == 2 else 0,
                x[2] + x[1],
                x[0],
                x[1],
                x[3],
                x[4],
            )
        )
        tier, _, _, _, best_bid, actor_arm, best_path = candidates[0]
        assigned_blocks.add(best_bid)
        slot_plans.append(
            {
                "slot_id": sid,
                "color": need_color,
                "owner_arm": owner,
                "block_id": best_bid,
                "block_zone": blocks[best_bid]["zone"],
                "held_by": blocks[best_bid]["held_by"],
                "actor_arm": actor_arm,
                "path": [{"arm": a, "next_pad": p} for a, p in best_path],
                "tier": tier,
                "is_detour": (tier == 1 and len(best_path) > 2),
            }
        )

    # Also handle any healthy arm holding an unassigned block
    extra_held_arms = [
        aid
        for aid, info in arms.items()
        if not info["jammed"]
        and info["holding"] is not None
        and info["holding"] not in assigned_blocks
    ]

    wave: list[dict[str, Any]] = []
    busy_arms: set[str] = set()
    used_pads: set[str] = set()
    build_zone_used = False

    build_zone_occupants = [aid for aid, info in arms.items() if info["zone"] in ("build_zone", "workspace") and not info["jammed"]]
    pad_occupants: dict[str, list[str]] = {
        pid: [aid for aid, info in arms.items() if info["zone"] == pid and not info["jammed"]]
        for pid in pads
    }

    # Priority 1: Place held block into its own unlocked slot (respecting build_zone mutex)
    need_vacate_build = False
    for sp in slot_plans:
        aid = sp["actor_arm"]
        if aid in busy_arms:
            continue
        if sp["held_by"] == aid and aid == sp["owner_arm"]:
            other_in_build = [x for x in build_zone_occupants if x != aid]
            if other_in_build:
                need_vacate_build = True
                continue
            if not build_zone_used:
                wave.append(
                    {
                        "arm": aid,
                        "action": "place",
                        "slot_id": sp["slot_id"],
                        "block_id": sp["block_id"],
                        "reason": f"Place held {sp['block_id']} into unlocked {sp['slot_id']}",
                    }
                )
                busy_arms.add(aid)
                build_zone_used = True

    # Priority 2: Handoff held block to next empty pad along its healthy route
    for sp in sorted(slot_plans, key=lambda x: (len(x["path"]), x["slot_id"])):
        aid = sp["actor_arm"]
        if aid in busy_arms:
            continue
        if sp["held_by"] == aid and aid != sp["owner_arm"]:
            just_picked_pad = arms[aid]["zone"] if arms[aid]["zone"].startswith("pad_") else None
            primary_pad = sp["path"][0]["next_pad"]
            primary_blocked_by_block = bool(primary_pad and pads[primary_pad]["occupant_blocks"])
            owner_swap = bool(primary_blocked_by_block and any(s2["owner_arm"] == aid and s2["block_zone"] == primary_pad for s2 in slot_plans))
            next_pad = primary_pad
            if (
                not next_pad
                or next_pad == just_picked_pad
                or next_pad in used_pads
                or pads[next_pad]["occupant_blocks"]
                or [x for x in pad_occupants.get(next_pad, []) if x != aid]
            ):
                alt_path = _shortest_arm_path(adj, aid, sp["owner_arm"], blocked_first_pad=next_pad)
                next_pad = (
                    alt_path[0][1]
                    if (alt_path and len(alt_path) > 1 and (len(alt_path) <= len(sp["path"]) + 1 or owner_swap))
                    else None
                )
            if not next_pad or next_pad in used_pads:
                continue
            if next_pad == just_picked_pad:
                continue
            if pads[next_pad]["occupant_blocks"]:
                continue
            other_on_pad = [x for x in pad_occupants.get(next_pad, []) if x != aid]
            if other_on_pad:
                continue
            wave.append(
                {
                    "arm": aid,
                    "action": "handoff",
                    "pad_id": next_pad,
                    "block_id": sp["block_id"],
                    "target_slot": sp["slot_id"],
                    "reason": f"Relay {sp['block_id']} onto {next_pad} toward {sp['owner_arm']} ({sp['slot_id']})",
                }
            )
            busy_arms.add(aid)
            used_pads.add(next_pad)

    # Ring-buffer capacity: keep at least 1 healthy arm/pad free to prevent circular gridlock
    healthy_arms_count = sum(1 for info in arms.values() if not info["jammed"])
    max_in_flight = max(1, healthy_arms_count - 2)
    in_flight = sum(1 for info in arms.values() if info["holding"] is not None) + sum(
        1 for b in blocks.values() if b["held_by"] is None and b["zone"].startswith("pad_")
    )

    # Priority 3: Pick in-transit / pad / dropped blocks (closest to placement first) before bin picks
    detour_used = False
    ordered_slot_plans = sorted(slot_plans, key=lambda sp: (len(sp["path"]), sp["slot_id"]))
    tier2_plans = sorted(slot_plans, key=lambda sp: (-len(sp["path"]), sp["slot_id"]))
    pads_reserved_next = set(used_pads)
    pads_being_emptied = set()
    incoming_owners = {sp["owner_arm"] for sp in slot_plans if (sp["held_by"] is not None or sp["tier"] == 1) and len(sp["path"]) == 2}
    for tier_target in (1, 1, 1, 2):
        for sp in (ordered_slot_plans if tier_target == 1 else tier2_plans):
            if sp["tier"] != tier_target or sp["held_by"] is not None:
                continue
            aid = sp["actor_arm"]
            if aid in busy_arms or arms[aid]["holding"] is not None:
                continue
            if tier_target == 2 and aid != sp["owner_arm"] and (in_flight >= max_in_flight or aid in incoming_owners):
                continue
            if sp.get("is_detour") and detour_used:
                continue

            # Never pick a relay block (from pad or bin) if its destination pad is occupied or being filled now
            next_pad = sp["path"][0]["next_pad"] if aid != sp["owner_arm"] else None
            if next_pad and ((pads[next_pad]["occupant_blocks"] and next_pad not in pads_being_emptied) or next_pad in pads_reserved_next):
                continue

            bid = sp["block_id"]
            bzone = sp["block_zone"]
            bpos = blocks[bid]["pos"]
            in_build_xy = (abs(bpos[0]) <= 0.18 and abs(bpos[1]) <= 0.18) or bzone == "table_loose"
            had_miss = (arm_diags.get(aid) or {}).get("fault_category") == "grasp_missed"

            if in_build_xy or had_miss:
                other_in_build = [x for x in build_zone_occupants if x != aid]
                if had_miss and not other_in_build:
                    other_in_build = [x for x, xi in arms.items() if x != aid and not xi["jammed"] and xi["zone"] not in ("retreat", "home", "bin")]
                if build_zone_used or other_in_build:
                    if other_in_build:
                        need_vacate_build = True
                    continue
                build_zone_used = True

            if bzone.startswith("pad_"):
                if bzone in used_pads:
                    continue
                other_on_pad = [x for x in pad_occupants.get(bzone, []) if x != aid]
                if other_on_pad:
                    continue
                used_pads.add(bzone)
                pads_being_emptied.add(bzone)

            wave.append(
                {
                    "arm": aid,
                    "action": "pick",
                    "block_id": bid,
                    "target_slot": sp["slot_id"],
                    "reason": f"Pick {bid} ({bzone}) for {sp['slot_id']}",
                }
            )
            busy_arms.add(aid)
            if next_pad:
                pads_reserved_next.add(next_pad)
            if sp.get("is_detour"):
                detour_used = True
            if tier_target == 2:
                in_flight += 1

    _can_reach_pad = lambda a, p: math.hypot(pads[p]["pos"][0] - arms[a]["base_pos"][0], pads[p]["pos"][1] - arms[a]["base_pos"][1]) <= arms[a]["max_reach"]

    # Priority 4: Park any unassigned held block onto an empty pad if possible
    for aid in extra_held_arms:
        if aid in busy_arms:
            continue
        just_picked_pad = arms[aid]["zone"] if arms[aid]["zone"].startswith("pad_") else None
        ordered_pads = sorted(arms[aid]["reachable_pads"], key=lambda p: (1 if p == just_picked_pad else 0, p))
        for pid in ordered_pads:
            if _can_reach_pad(aid, pid) and pid not in used_pads and not pads[pid]["occupant_blocks"] and not [
                x for x in pad_occupants.get(pid, []) if x != aid
            ]:
                wave.append(
                    {
                        "arm": aid,
                        "action": "handoff",
                        "pad_id": pid,
                        "block_id": arms[aid]["holding"],
                        "reason": f"Free gripper by parking extra {arms[aid]['holding']} on {pid}",
                    }
                )
                busy_arms.add(aid)
                used_pads.add(pid)
                break

    # Priority 5: Vacate build_zone or pads when idle arms are blocking peers
    for aid in build_zone_occupants:
        if aid not in busy_arms and (need_vacate_build or any(s["owner_arm"] != aid for s in slot_plans)):
            wave.append(
                {
                    "arm": aid,
                    "action": "retreat",
                    "reason": "Vacate central build_zone so other arms can place",
                }
            )
            busy_arms.add(aid)

    for pid, occ_arms in pad_occupants.items():
        for aid in occ_arms:
            if aid not in busy_arms:
                wave.append(
                    {
                        "arm": aid,
                        "action": "retreat",
                        "reason": f"Vacate {pid} so neighbor arm can access it",
                    }
                )
                busy_arms.add(aid)

    deadlock_reason = ""
    if not wave and not slot_plans and blocked_slots:
        reasons = "; ".join(f"{b['slot_id']}: {b['reason']}" for b in blocked_slots)
        deadlock_reason = f"TOPOLOGICAL DEADLOCK: No feasible remaining actions. {reasons}"
    elif not wave and slot_plans:
        for aid, info in arms.items():
            if not info["jammed"] and aid not in busy_arms and info["zone"] not in ("retreat", "home"):
                wave.append({"arm": aid, "action": "retreat", "reason": "Clear workspace lock"})
                busy_arms.add(aid)
        if not wave:
            blocking_pads = {sp["path"][0]["next_pad"] for sp in slot_plans if len(sp["path"]) > 1 and sp["path"][0]["next_pad"]}
            waiting_actors = {sp["actor_arm"] for sp in slot_plans}
            pad_picks = []
            for pid, pinfo in pads.items():
                if not pinfo["occupant_blocks"] or pad_occupants.get(pid):
                    continue
                bid = pinfo["occupant_blocks"][0]
                for aid in pinfo["arms"]:
                    if arms[aid]["jammed"] or aid in busy_arms or arms[aid]["holding"] is not None or not _can_reach_pad(aid, pid):
                        continue
                    has_alt_empty = any(op != pid and _can_reach_pad(aid, op) and not pads[op]["occupant_blocks"] and not pad_occupants.get(op) for op in arms[aid]["reachable_pads"])
                    pad_picks.append((0 if pid in blocking_pads else 1, 0 if has_alt_empty else 1, 0 if aid not in waiting_actors else 1, aid, bid, pid))
            if pad_picks:
                pad_picks.sort()
                _, _, _, aid, bid, pid = pad_picks[0]
                wave.append({"arm": aid, "action": "pick", "block_id": bid, "reason": f"Deadlock break: clear {bid} from {pid}"})
                busy_arms.add(aid)
        if not wave:
            for sp in ordered_slot_plans:
                if sp["tier"] != 2 or sp["held_by"] is not None:
                    continue
                aid = sp["actor_arm"]
                if aid in busy_arms or arms[aid]["holding"] is not None:
                    continue
                if aid != sp["owner_arm"]:
                    npad = sp["path"][0]["next_pad"]
                    if npad and pads[npad]["occupant_blocks"]:
                        continue
                sbid, ssid = sp["block_id"], sp["slot_id"]
                wave.append({"arm": aid, "action": "pick", "block_id": sbid, "target_slot": ssid, "reason": f"Deadlock break: pick {sbid} for {ssid}"})
                busy_arms.add(aid)
                break
        if not wave:
            for aid, info in arms.items():
                if info["jammed"] or aid in busy_arms or info["holding"] is None:
                    continue
                hbid = info["holding"]
                for pid in info["reachable_pads"]:
                    if _can_reach_pad(aid, pid) and not pads[pid]["occupant_blocks"] and not [x for x in pad_occupants.get(pid, []) if x != aid]:
                        wave.append({"arm": aid, "action": "handoff", "pad_id": pid, "block_id": hbid, "reason": f"Deadlock break: park {hbid} on {pid}"})
                        busy_arms.add(aid)
                        break
                if wave:
                    break
        if not wave:
            deadlock_reason = "DEADLOCK: All healthy arms are spatially blocked with no valid move."

    return {
        "complete": False,
        "feasible_slots": slot_plans,
        "blocked_slots": blocked_slots,
        "recommended_wave": wave,
        "deadlock_reason": deadlock_reason,
    }


# ---------------------------------------------------------------------------
# Graph State & Pydantic Contracts
# ---------------------------------------------------------------------------
ActionType = Literal["pick", "handoff", "place", "retreat", "home"]


class WaveActionModel(BaseModel):
    arm: str
    action: ActionType
    block_id: str | None = None
    pad_id: str | None = None
    slot_id: str | None = None
    target_slot: str | None = None
    reason: str = ""


class WavePlanOutput(BaseModel):
    wave: list[WaveActionModel] = Field(default_factory=list)
    deadlock: bool = False
    reason: str = ""
    message: str = ""


class AssemblyDiagnosisModel(BaseModel):
    fault_category: Literal[
        "mid_motion_jam",
        "grasp_slip",
        "gripper_stall",
        "grasp_missed",
        "reach_degradation",
        "placement_drift",
        "block_perturbation",
        "ik_unreachable",
        "unknown",
    ]
    recoverable_by_same_arm: bool
    recommended_action: Literal[
        "retry_same_arm",
        "pickup_dropped_by_peer",
        "reroute_ring_spare",
        "repair_perturbed_slot",
        "escalate_human",
    ]
    summary: str


class AssemblyState(TypedDict):
    user_request: str
    world_state: dict[str, Any]
    routing_advisory: dict[str, Any]
    verified_slots: list[str]
    proposed_wave: list[dict[str, Any]]
    wave_count: int
    replan_count: int
    safety_status: Literal["ok", "replan", "deadlock", "diagnose"]
    safety_reason: str
    planner_message: str
    wave_results: Annotated[list[dict[str, Any]], resettable_list_reducer]
    wave_failures: list[dict[str, Any]]
    diag_batch: Annotated[list[dict[str, Any]], resettable_list_reducer]
    arm_diagnostics: dict[str, dict[str, Any]]
    arm_messages: Annotated[list[dict[str, Any]], rolling_messages_reducer]
    executed_history: list[dict[str, Any]]
    operator_action: str
    final_response: str


# ---------------------------------------------------------------------------
# LLM Client & Prompts
# ---------------------------------------------------------------------------
def build_model() -> ChatOpenAI:
    model_name = os.environ["LLM_MODEL"]
    base_url = os.environ["OPENAI_BASE_URL"]
    api_key = os.environ["OPENAI_API_KEY"]

    is_local_ollama = "11434" in base_url
    disable_think = os.getenv("LLM_DISABLE_THINKING", "").lower() in ("1", "true", "yes") or (
        is_local_ollama and any(tag in model_name.lower() for tag in ("qwen3", "qwen3.5"))
    )

    kwargs: dict[str, Any] = {
        "model": model_name,
        "base_url": base_url,
        "api_key": api_key,
        "temperature": 0.0,
    }
    if disable_think:
        kwargs["extra_body"] = {"reasoning_effort": "none"}

    print(f"[INIT] Using {model_name} via {base_url} (thinking={'off' if disable_think else 'default'})")
    return ChatOpenAI(**kwargs)


def _extract_json_block(text: str) -> str:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if brace_match:
        return brace_match.group(0)
    return cleaned


SUPERVISOR_SYSTEM_PROMPT = """You are the Multi-Agent Assembly Supervisor coordinating a ring of Franka Panda robot arms building a color-coded 3D block structure.

Available arm actions:
- "pick": requires "block_id" (arm must NOT be holding anything; block must be in arm's reachable_by list).
- "handoff": requires "pad_id" (arm must be holding a block; pad must be empty and in arm's reachable_pads).
- "place": requires "slot_id" (arm must hold a block matching slot's color; slot must be unlocked and owned by this arm).
- "retreat" / "home": clears central build_zone or handoff pads (keeps any held block safely gripped).

Strict Coordination & Safety Rules:
1. Parallel Waves: Dispatch non-conflicting actions for MULTIPLE arms in a single wave (e.g., parallel bin picks, parallel handoffs to distinct pads, parallel retreats). At most ONE action per arm per wave.
2. Central Build-Zone Mutex: At most ONE arm may execute "place" (or pick a loose block inside central build_zone) in a wave, and NO other arm may currently occupy zone=="build_zone" (retreat that arm first).
3. Per-Pad Mutex: At most ONE arm may use a given pad_id per wave, no arm may handoff onto an occupied pad, and no arm may enter a pad while another arm's zone equals that pad (retreat the other arm first).
4. Fault Recovery & Deadlocks:
   - NEVER command a jammed arm (jammed=true).
   - NEVER pick a block already placed in a verified slot (zone starting with "slot:").
   - Respect peer arm messages (HANDOFF_REJECT, FAULT_REPORT) and arm_diagnostics.
   - Set "deadlock": true ONLY when routing_advisory.deadlock_reason is non-empty. If routing_advisory.recommended_wave is non-empty, you MUST set "deadlock": false.
   - SPATIAL CLEARANCE FIRST: If an arm slipped/failed while over a pad or build_zone, it MUST `retreat` on this wave BEFORE any peer arm can pick up the dropped block on the next wave. Always obey `prior_safety_feedback` and `routing_advisory.recommended_wave` over `arm_diagnostics`.
5. Follow routing_advisory.recommended_wave directly. Do NOT invent extra actions for idle arms that are not in routing_advisory.recommended_wave. If prior_safety_feedback rejects an action, drop the offending action and keep the valid actions from routing_advisory.recommended_wave.

Respond with ONLY a single JSON object matching this exact schema:
{
  "wave": [
    {"arm": "arm_1", "action": "pick", "block_id": "red_1", "pad_id": null, "slot_id": null, "target_slot": "nw_L1", "reason": "Pick red_1 for nw_L1"}
  ],
  "deadlock": false,
  "reason": "",
  "message": ""
}"""


ARM_DIAGNOSTIC_SYSTEM_PROMPT = """You are the dedicated local Diagnostic Agent for ONE robot arm inside a multi-arm block assembly workcell.
You ONLY inspect your own arm's telemetry and recent simulator logs, then broadcast a concise structured diagnosis to the Supervisor and peer arms.

Fault classification rules:
1. "mid_motion_jam" (arm jammed=true or log shows jammed_mid_motion):
   - recoverable_by_same_arm = false.
   - If pad_blocked_by_this_jammed_arm is set and the dropped block sits on that same pad, peers CANNOT access that pad while jammed -> recommend "reroute_ring_spare" or "escalate_human" (NOT "pickup_dropped_by_peer").
   - Else if a dropped block is reachable by a healthy peer arm (and NOT on a blocked pad) -> recommended_action = "pickup_dropped_by_peer".
   - Else if another healthy route with a spare block exists -> recommended_action = "reroute_ring_spare".
   - Else (this arm owns a required build slot with no substitute) -> recommended_action = "escalate_human".
2. "grasp_slip":
   - Check relevant_blocks[target].reachable_by: if arm_id IS in reachable_by -> recoverable_by_same_arm = true, recommended_action = "retry_same_arm" (do NOT tell peers to retrieve it).
   - Else if reachable by a healthy peer -> recoverable_by_same_arm = false, recommended_action = "pickup_dropped_by_peer".
   - Else -> recommended_action = "reroute_ring_spare".
3. "gripper_stall" (transient finger stall):
   - recoverable_by_same_arm = true, recommended_action = "retry_same_arm".
4. "reach_degradation" (max_reach < 0.85 or ik_failed on owned slot):
   - recoverable_by_same_arm = false, recommended_action = "escalate_human".
5. "placement_drift" (ONLY if placement_drift != [0, 0]; if drift is [0.0, 0.0], use block_perturbation + repair_perturbed_slot):
   - recoverable_by_same_arm = false, recommended_action = "escalate_human".
6. "block_perturbation":
   - recoverable_by_same_arm = true, recommended_action = "repair_perturbed_slot".

Respond with ONLY a single JSON object matching this exact schema:
{
  "fault_category": "mid_motion_jam",
  "recoverable_by_same_arm": false,
  "recommended_action": "pickup_dropped_by_peer",
  "summary": "Concise 1-2 sentence root-cause report for the Supervisor and peer arms."
}"""


# ---------------------------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------------------------
def sense_node(state: AssemblyState) -> dict[str, Any]:
    world = fetch_state()
    arm_diags = dict(state.get("arm_diagnostics") or {})

    # Clear stale jam diagnosis if operator unjammed an arm
    for aid, info in world["arms"].items():
        if not info["jammed"] and aid in arm_diags and arm_diags[aid].get("fault_category") == "mid_motion_jam":
            arm_diags.pop(aid, None)
        _d = info.get("placement_drift") or [0.0, 0.0]
        if math.hypot(_d[0], _d[1]) <= 0.015 and aid in arm_diags and arm_diags[aid].get("fault_category") == "placement_drift":
            arm_diags.pop(aid, None)
        if info.get("max_reach", 1.0) >= 0.85 and aid in arm_diags and arm_diags[aid].get("fault_category") == "reach_degradation":
            arm_diags.pop(aid, None)

    prev_verified = set(state.get("verified_slots") or [])
    now_verified = {s["slot_id"] for s in world["blueprint"] if s["status"] == "verified"}
    displaced = sorted(prev_verified - now_verified)

    new_msgs: list[dict[str, Any]] = []
    if displaced:
        msg = {
            "from": "workcell_sensor",
            "to": "supervisor",
            "type": "PERTURBATION_ALERT",
            "displaced_slots": displaced,
            "detail": f"Previously verified slot(s) {displaced} displaced! Re-opening in DAG for repair.",
        }
        new_msgs.append(msg)
        print(f"[SENSE ALERT] {msg['detail']}")
        log_agent_event("perturbation_detected", {"displaced_slots": displaced})

    advisory = compute_routing_advisory(world, arm_diags)
    print_workcell_summary(world)

    return {
        "world_state": world,
        "routing_advisory": advisory,
        "verified_slots": sorted(now_verified),
        "arm_diagnostics": arm_diags,
        "arm_messages": new_msgs,
        "replan_count": 0,
        "safety_status": "ok",
        "safety_reason": "",
    }


def make_supervisor_plan_node(llm: ChatOpenAI):
    def supervisor_plan_node(state: AssemblyState) -> dict[str, Any]:
        world = state["world_state"]
        advisory = state["routing_advisory"]

        # Compact payload for fast, accurate LLM wave planning
        compact_arms = {
            aid: {
                "color": info["color"],
                "owned_column": info["owned_column"],
                "reachable_pads": info["reachable_pads"],
                "zone": info["zone"],
                "holding": info["holding"],
                "jammed": info["jammed"],
                "max_reach": info["max_reach"],
            }
            for aid, info in world["arms"].items()
        }
        active_blocks = {
            bid: binfo
            for bid, binfo in world["blocks"].items()
            if not binfo["zone"].startswith("bin:") and not binfo["zone"].startswith("slot:")
        }
        advisory_compact = {
            "recommended_wave": advisory.get("recommended_wave", []),
            "blocked_slots": advisory.get("blocked_slots", []),
            "deadlock_reason": advisory.get("deadlock_reason", ""),
        }
        active_diagnostics = {
            aid: diag
            for aid, diag in state.get("arm_diagnostics", {}).items()
            if diag
            and diag.get("fault_category") != "resolved"
            and not (diag.get("fault_category") == "mid_motion_jam" and not world["arms"][aid]["jammed"])
            and not (
                diag.get("fault_category") in ("grasp_slip", "gripper_stall", "block_perturbation", "grasp_missed")
                and world["arms"][aid]["holding"] is not None
            )
        }
        recent_peer_messages = [
            m
            for m in state.get("arm_messages", [])[-6:]
            if not (
                m.get("type") == "FAULT_REPORT"
                and m.get("sender") not in active_diagnostics
            )
        ]
        payload = {
            "user_request": state["user_request"],
            "blueprint_name": world["blueprint_name"],
            "remaining_slots": [
                {
                    "slot_id": s["slot_id"],
                    "color": s["color"],
                    "owner_arm": s["owner_arm"],
                    "unlocked": s["unlocked"],
                    "status": s["status"],
                }
                for s in world["blueprint"]
                if s["status"] != "verified"
            ],
            "arms": compact_arms,
            "pads": {
                pid: {"arms": p["arms"], "occupant_blocks": p["occupant_blocks"]}
                for pid, p in world["pads"].items()
            },
            "in_transit_or_loose_blocks": active_blocks,
            "routing_advisory": advisory_compact,
            "recent_peer_messages": recent_peer_messages,
            "arm_diagnostics": active_diagnostics,
            "prior_safety_feedback": state.get("safety_reason", ""),
        }

        messages = [
            SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
            HumanMessage(content=json.dumps(payload)),
        ]
        response = llm.invoke(messages)
        raw_text = response.content if isinstance(response.content, str) else str(response.content)

        try:
            parsed = WavePlanOutput.model_validate(json.loads(_extract_json_block(raw_text)))
        except Exception as exc:
            reason = f"Supervisor returned invalid JSON wave: {exc}"
            log_agent_event("wave_parse_error", {"error": str(exc), "raw": raw_text[:250]})
            return {
                "proposed_wave": [],
                "safety_status": "replan",
                "safety_reason": reason,
                "replan_count": state["replan_count"] + 1,
            }

        wave_dicts = [a.model_dump(exclude_none=True) for a in parsed.wave]
        log_agent_event(
            "wave_planned",
            {
                "wave_num": state["wave_count"] + 1,
                "wave": wave_dicts,
                "deadlock": parsed.deadlock,
                "reason": parsed.reason,
            },
        )

        if parsed.deadlock:
            if not advisory.get("deadlock_reason") and advisory.get("recommended_wave"):
                reason = (
                    "FALSE DEADLOCK REJECTED: routing_advisory.deadlock_reason is empty and feasible "
                    "actions exist. Set deadlock=false and output ONLY routing_advisory.recommended_wave."
                )
                print("[SUPERVISOR] False deadlock rejected -> replanning from routing_advisory.")
                log_agent_event("false_deadlock_rejected", {"llm_reason": parsed.reason})
                return {
                    "proposed_wave": [],
                    "safety_status": "replan",
                    "safety_reason": reason,
                    "replan_count": state["replan_count"] + 1,
                }
            print(f"[SUPERVISOR] Deadlock flagged: {parsed.reason}")
            return {
                "proposed_wave": [],
                "safety_status": "deadlock",
                "safety_reason": parsed.reason or advisory.get("deadlock_reason") or "Assembly deadlock detected.",
                "planner_message": parsed.message,
            }

        if (
            state["replan_count"] >= 2
            and advisory.get("recommended_wave")
            and not advisory.get("deadlock_reason")
        ):
            print("[SUPERVISOR FALLBACK] Repeated safety rejection -> applying conflict-free routing_advisory wave.")
            wave_dicts = list(advisory["recommended_wave"])

        summary = ", ".join(
            f"{a['arm']}:{a['action']}({a.get('slot_id') or a.get('pad_id') or a.get('block_id') or ''})"
            for a in wave_dicts
        ) or "(empty)"
        print(f"[SUPERVISOR WAVE {state['wave_count'] + 1}] {summary}")
        return {
            "proposed_wave": wave_dicts,
            "safety_status": "ok",
            "safety_reason": "",
            "planner_message": parsed.message,
        }

    return supervisor_plan_node


def peer_negotiate_node(state: AssemblyState) -> dict[str, Any]:
    """
    Per-Arm Agent peer-to-peer handoff protocol.
    Every sending arm requesting a handoff negotiates directly with the receiving neighbor arm.
    """
    if state["safety_status"] != "ok" or not state["proposed_wave"]:
        return {}

    world = state["world_state"]
    arms = world["arms"]
    pads = world["pads"]
    new_messages: list[dict[str, Any]] = []
    rejections: list[str] = []

    for act in state["proposed_wave"]:
        if act["action"] != "handoff":
            continue
        sender = act["arm"]
        pad_id = act.get("pad_id")
        if not pad_id or pad_id not in pads:
            continue

        pair = pads[pad_id]["arms"]
        if sender not in pair:
            rejections.append(
                f"PAD REACH: {sender} cannot reach '{pad_id}' (reachable: {arms[sender]['reachable_pads']})."
            )
            print(f"[PEER NEGOTIATE] {sender} -> {pad_id}: REJECT (unreachable_pad)")
            continue
        peers = [a for a in pair if a != sender]
        receiver = peers[0] if peers else "unknown"
        block_id = arms[sender]["holding"] or act.get("block_id")

        new_messages.append(
            {
                "from": sender,
                "to": receiver,
                "type": "HANDOFF_REQUEST",
                "pad_id": pad_id,
                "block_id": block_id,
                "target_slot": act.get("target_slot"),
            }
        )

        # Receiver ArmAgent evaluates local constraints
        reject_reason = ""
        if receiver not in arms:
            reject_reason = "unknown_peer"
        elif arms[receiver]["jammed"]:
            reject_reason = f"{receiver}_jammed"
        elif pads[pad_id]["occupant_blocks"]:
            reject_reason = f"{pad_id}_occupied_by_{pads[pad_id]['occupant_blocks'][0]}"
        elif arms[receiver]["zone"] == pad_id:
            reject_reason = f"{receiver}_still_hovering_over_{pad_id}"
        else:
            px, py, _ = pads[pad_id]["pos"]
            bx, by, _ = arms[receiver]["base_pos"]
            if math.hypot(px - bx, py - by) > arms[receiver]["max_reach"]:
                reject_reason = f"{receiver}_reach_degraded_for_{pad_id}"

        if reject_reason:
            ack_msg = {
                "from": receiver,
                "to": sender,
                "type": "HANDOFF_REJECT",
                "pad_id": pad_id,
                "reason": reject_reason,
            }
            new_messages.append(ack_msg)
            rejections.append(f"PEER REJECT ({receiver} -> {sender} on {pad_id}): {reject_reason}")
            print(f"[PEER NEGOTIATE] {sender} -> {receiver} ({pad_id}, {block_id}): REJECT ({reject_reason})")
        else:
            ack_msg = {
                "from": receiver,
                "to": sender,
                "type": "HANDOFF_ACK",
                "pad_id": pad_id,
                "block_id": block_id,
            }
            new_messages.append(ack_msg)
            print(f"[PEER NEGOTIATE] {sender} -> {receiver} ({pad_id}, {block_id}): ACK")

    if new_messages:
        log_agent_event("peer_negotiation", {"messages": new_messages})

    if rejections:
        return {
            "arm_messages": new_messages,
            "safety_status": "replan",
            "safety_reason": " | ".join(rejections),
            "replan_count": state["replan_count"] + 1,
        }

    return {"arm_messages": new_messages}


def safety_gate_node(state: AssemblyState) -> dict[str, Any]:
    if state["safety_status"] == "deadlock":
        log_agent_event("deadlock_detected", {"reason": state["safety_reason"]})
        return {}
    if state["safety_status"] == "replan":
        return {}

    wave = state["proposed_wave"]
    if not wave:
        advisory = state["routing_advisory"]
        if advisory.get("deadlock_reason"):
            return {"safety_status": "deadlock", "safety_reason": advisory["deadlock_reason"]}
        return {"safety_status": "ok", "wave_results": ["__RESET__"]}

    world = state["world_state"]
    arms = world["arms"]
    pads = world["pads"]
    blocks = world["blocks"]
    slots_by_id = {s["slot_id"]: s for s in world["blueprint"]}
    verified_blocks = {
        s["occupant_block"]
        for s in world["blueprint"]
        if s["status"] == "verified" and s.get("occupant_block")
    }
    arm_diags = state.get("arm_diagnostics") or {}

    seen_arms: set[str] = set()
    claimed_pads: set[str] = set()
    claimed_blocks: set[str] = set()
    build_zone_entries = 0

    def _reject(reason: str, deadlock: bool = False) -> dict[str, Any]:
        tag = "DEADLOCK" if deadlock else "BLOCKED"
        print(f"[SAFETY GATE] {tag} -> {reason}")
        log_agent_event("safety_gate_reject", {"deadlock": deadlock, "reason": reason})
        if deadlock:
            return {"safety_status": "deadlock", "safety_reason": reason}
        return {
            "safety_status": "replan",
            "safety_reason": reason,
            "replan_count": state["replan_count"] + 1,
        }

    for act in wave:
        aid = act.get("arm", "")
        action = act.get("action", "")

        # Guardrail 1: Valid arm & unique per wave
        if aid not in arms:
            return _reject(f"Unknown arm '{aid}'.")
        if aid in seen_arms:
            return _reject(f"Duplicate action for {aid} in the same wave.")
        seen_arms.add(aid)

        info = arms[aid]

        # Guardrail 2: Jammed arm cannot move
        if info["jammed"]:
            return _reject(f"JAM BLOCKED: {aid} is jammed and cannot execute '{action}'.")

        # Guardrail 5: Non-recoverable diagnostic guard on same arm
        diag = arm_diags.get(aid)
        if diag and diag.get("recoverable_by_same_arm") is False and action in ("place", "pick"):
            cat = diag.get("fault_category")
            drift = info.get("placement_drift") or [0.0, 0.0]
            has_real_drift = math.hypot(drift[0], drift[1]) > 0.015
            if (cat == "reach_degradation" or (cat == "placement_drift" and has_real_drift)) and action == "place":
                return _reject(
                    f"DEADLOCK: Blocked repeated 'place' on {aid}; local Diagnostic Agent marked '{cat}' non-recoverable.",
                    deadlock=True,
                )

        if action == "pick":
            bid = act.get("block_id")
            if not bid or bid not in blocks:
                return _reject(f"Invalid block_id '{bid}' for {aid}.")
            if info["holding"] is not None:
                return _reject(f"{aid} is already holding '{info['holding']}' and cannot pick '{bid}'.")
            if bid in claimed_blocks:
                return _reject(f"Two arms tried to pick '{bid}' in the same wave.")
            claimed_blocks.add(bid)

            binfo = blocks[bid]
            if binfo["held_by"] is not None:
                return _reject(f"Block '{bid}' is currently held by {binfo['held_by']}.")
            if bid in verified_blocks:
                return _reject(f"VERIFIED BLOCK LOCKED: '{bid}' is already placed in a verified slot—do not pick it.")
            if aid not in binfo["reachable_by"]:
                return _reject(f"REACH BLOCKED: {aid} cannot reach '{bid}' at {binfo['pos']}.")

            bzone = binfo["zone"]
            if bzone.startswith("pad_"):
                if bzone in claimed_pads:
                    return _reject(f"PAD MUTEX: Multiple arms targeted {bzone} in one wave.")
                claimed_pads.add(bzone)
                blocking = [a for a, ai in arms.items() if a != aid and ai["zone"] == bzone]
                if blocking:
                    if any(arms[a]["jammed"] for a in blocking):
                        return _reject(f"PAD BLOCKED BY JAM: {blocking[0]} is jammed over {bzone}.")
                    return _reject(f"PAD CLEARANCE: Retreat {blocking[0]} from {bzone} before {aid} picks '{bid}'.")

            bpos = binfo["pos"]
            if abs(bpos[0]) <= 0.18 and abs(bpos[1]) <= 0.18:
                build_zone_entries += 1
                blocking = [a for a, ai in arms.items() if a != aid and (ai["zone"] == "build_zone" or (ai["zone"] == "workspace" and not ai["jammed"]))]
                if blocking:
                    if any(arms[a]["jammed"] for a in blocking):
                        return _reject(f"DEADLOCK: {blocking[0]} is jammed inside central build_zone.", deadlock=True)
                    return _reject(f"BUILD ZONE MUTEX: Retreat {blocking[0]} before {aid} picks inside build_zone.")

        elif action == "handoff":
            pid = act.get("pad_id")
            if info["holding"] is None:
                return _reject(f"EMPTY HAND: {aid} cannot handoff without holding a block.")
            if not pid or pid not in pads:
                return _reject(f"Unknown pad_id '{pid}'.")
            if pid not in info["reachable_pads"]:
                return _reject(f"PAD REACH: {aid} cannot reach '{pid}'.")
            if pid in claimed_pads:
                return _reject(f"PAD MUTEX: Multiple arms targeted {pid} in one wave.")
            claimed_pads.add(pid)
            if pads[pid]["occupant_blocks"]:
                return _reject(f"PAD OCCUPIED: {pid} already holds {pads[pid]['occupant_blocks']}.")
            blocking = [a for a, ai in arms.items() if a != aid and ai["zone"] == pid]
            if blocking:
                return _reject(f"PAD CLEARANCE: Retreat {blocking[0]} from {pid} before {aid} hands off.")

        elif action == "place":
            sid = act.get("slot_id")
            if info["holding"] is None:
                return _reject(f"EMPTY HAND: {aid} cannot place into '{sid}' without holding a block.")
            if not sid or sid not in slots_by_id:
                return _reject(f"Unknown slot_id '{sid}'.")
            slot = slots_by_id[sid]
            if not slot["unlocked"]:
                return _reject(f"DAG LOCKED: Slot '{sid}' depends on '{slot['depends_on']}' which is not yet verified.")
            if slot["owner_arm"] != aid:
                return _reject(f"WORKSPACE REACH: Only {slot['owner_arm']} can place into '{sid}', not {aid}.")
            held_color = blocks[info["holding"]]["color"]
            if held_color != slot["color"]:
                return _reject(f"COLOR MISMATCH: {aid} holds '{held_color}' ({info['holding']}) but '{sid}' requires '{slot['color']}'.")

            build_zone_entries += 1
            blocking = [a for a, ai in arms.items() if a != aid and (ai["zone"] == "build_zone" or (ai["zone"] == "workspace" and not ai["jammed"]))]
            if blocking:
                if any(arms[a]["jammed"] for a in blocking):
                    return _reject(f"DEADLOCK: {blocking[0]} is jammed inside central build_zone.", deadlock=True)
                return _reject(f"BUILD ZONE MUTEX: Retreat {blocking[0]} from build_zone before {aid} places '{sid}'.")

        elif action not in ("retreat", "home"):
            return _reject(f"Invalid action '{action}'.")

    if build_zone_entries > 1:
        return _reject("BUILD ZONE MUTEX: At most ONE arm may enter central build_zone per wave.")

    print(f"[SAFETY GATE] APPROVED WAVE ({len(wave)} parallel action(s))")
    return {
        "safety_status": "ok",
        "safety_reason": "",
        "wave_results": ["__RESET__"],
        "wave_count": state["wave_count"] + 1,
    }


def arm_worker_node(payload: dict[str, Any]) -> dict[str, Any]:
    """Executed in parallel via LangGraph Send() for each arm in the approved wave."""
    act = payload["action"]
    aid = act["arm"]
    action = act["action"]

    cmd: dict[str, Any] = {"arm": aid, "action": action}
    for key in ("block_id", "pad_id", "slot_id"):
        if act.get(key) is not None:
            cmd[key] = act[key]

    target_desc = act.get("block_id") or act.get("pad_id") or act.get("slot_id") or ""
    print(f"  [{aid.upper()} WORKER] POST /command -> {action}({target_desc})")
    resp = requests.post(f"{SIM_URL}/command", json=cmd, timeout=5)
    accepted = resp.status_code in (200, 202)
    try:
        body = resp.json()
    except ValueError:
        body = {"raw": resp.text}

    if accepted:
        deadline = time.time() + 25.0
        time.sleep(0.1)
        while time.time() < deadline:
            st = fetch_state()
            if not st["arms"][aid]["busy"]:
                break
            time.sleep(0.05)

    return {
        "wave_results": [
            {
                "arm": aid,
                "action": action,
                "block_id": act.get("block_id"),
                "pad_id": act.get("pad_id"),
                "slot_id": act.get("slot_id"),
                "accepted": accepted,
                "status_code": resp.status_code,
                "response": body,
            }
        ]
    }


def verify_wave_node(state: AssemblyState) -> dict[str, Any]:
    results = list(state.get("wave_results") or [])
    fresh = fetch_state()

    # If any arm jammed mid-motion or slipped a block, give MuJoCo gravity 0.45s to settle the dropped block
    had_drop = any(
        fresh["arms"][r["arm"]]["last_fault_type"] in ("jammed_mid_motion", "grasp_slip")
        for r in results
        if r["arm"] in fresh["arms"]
    )
    if had_drop:
        time.sleep(0.45)
        fresh = fetch_state()

    slots_by_id = {s["slot_id"]: s for s in fresh["blueprint"]}
    failures: list[dict[str, Any]] = []
    history_add: list[dict[str, Any]] = []
    resolved_diags: dict[str, dict[str, Any]] = {}

    for r in results:
        aid = r["arm"]
        action = r["action"]
        ainfo = fresh["arms"][aid]

        ok = bool(r["accepted"]) and bool(ainfo["command_ok"]) and not bool(ainfo["jammed"])
        reason = ainfo.get("last_error", "")

        if ok and action == "pick" and r.get("block_id"):
            if ainfo["holding"] != r["block_id"]:
                ok = False
                reason = f"GRASP FAILED: {aid} did not end up holding '{r['block_id']}'."
        elif ok and action == "place" and r.get("slot_id"):
            sid = r["slot_id"]
            slot = slots_by_id.get(sid)
            if not slot or slot["status"] != "verified":
                ok = False
                drift = ainfo.get("placement_drift", [0.0, 0.0])
                reason = (
                    f"PLACE MISS: Slot '{sid}' status is '{slot['status'] if slot else 'unknown'}' "
                    f"(arm drift={drift})."
                )

        record = {
            "wave": state["wave_count"],
            "arm": aid,
            "action": action,
            "target": r.get("block_id") or r.get("pad_id") or r.get("slot_id") or "",
            "ok": ok,
            "error": reason,
            "fault_type": ainfo.get("last_fault_type", ""),
        }
        history_add.append(record)
        log_agent_event("wave_step_verified", record)

        if ok:
            print(f"  [VERIFY] OK -> {aid} completed {action}({record['target']})")
            prev_diag = state.get("arm_diagnostics", {}).get(aid)
            if prev_diag and prev_diag.get("fault_category") not in ("placement_drift", "reach_degradation", "mid_motion_jam"):
                resolved_diags[aid] = {
                    "fault_category": "resolved",
                    "recoverable_by_same_arm": True,
                    "recommended_action": "none",
                }
        else:
            print(f"  [VERIFY] FAILED -> {aid} {action}({record['target']}): {reason}")
            failures.append(record)

    now_verified = sorted(s["slot_id"] for s in fresh["blueprint"] if s["status"] == "verified")
    updated_diags = (
        {**state.get("arm_diagnostics", {}), **resolved_diags}
        if resolved_diags
        else state.get("arm_diagnostics", {})
    )

    if failures:
        return {
            "world_state": fresh,
            "verified_slots": now_verified,
            "wave_failures": failures,
            "diag_batch": ["__RESET__"],
            "arm_diagnostics": updated_diags,
            "executed_history": state["executed_history"] + history_add,
            "safety_status": "diagnose",
            "safety_reason": "; ".join(f"{f['arm']}: {f['error']}" for f in failures),
        }

    return {
        "world_state": fresh,
        "verified_slots": now_verified,
        "wave_failures": [],
        "arm_diagnostics": updated_diags,
        "executed_history": state["executed_history"] + history_add,
        "safety_status": "ok",
        "safety_reason": "",
    }


def make_arm_diagnose_node(llm: ChatOpenAI):
    def arm_diagnose_node(payload: dict[str, Any]) -> dict[str, Any]:
        failure = payload["failure"]
        world = payload["world_state"]
        aid = failure["arm"]
        ainfo = world["arms"][aid]
        arm_logs = read_arm_sim_logs(aid, limit=4)

        # Find any loose/dropped block info relevant to this failure
        loose_blocks = {
            bid: {"pos": b["pos"], "reachable_by": b["reachable_by"], "zone": b["zone"]}
            for bid, b in world["blocks"].items()
            if b["zone"] == "table_loose" or bid == failure.get("target")
        }

        diag_payload = {
            "arm_id": aid,
            "failed_action": failure,
            "arm_telemetry": ainfo,
            "pad_blocked_by_this_jammed_arm": (
                ainfo["zone"] if (ainfo["jammed"] and ainfo["zone"].startswith("pad_")) else None
            ),
            "relevant_blocks": loose_blocks,
            "other_healthy_arms": [a for a, info in world["arms"].items() if a != aid and not info["jammed"]],
            "recent_arm_logs": arm_logs,
        }

        try:
            resp = llm.invoke(
                [
                    SystemMessage(content=ARM_DIAGNOSTIC_SYSTEM_PROMPT),
                    HumanMessage(content=json.dumps(diag_payload)),
                ]
            )
            raw_text = resp.content if isinstance(resp.content, str) else str(resp.content)
            raw_obj = json.loads(_extract_json_block(raw_text))
            valid_cats = {"mid_motion_jam","grasp_slip","gripper_stall","grasp_missed","reach_degradation","placement_drift","block_perturbation","ik_unreachable","unknown"}
            if raw_obj.get("fault_category") not in valid_cats:
                raw_obj["fault_category"] = "grasp_missed" if "GRASP MISSED" in str(failure.get("error", "")) else "unknown"
            parsed = AssemblyDiagnosisModel.model_validate(raw_obj)
            diag_dict = parsed.model_dump()
        except Exception as exc:
            ft = failure.get("fault_type", "")
            if ainfo["jammed"] or ft == "jammed_mid_motion":
                cat, rec, act = "mid_motion_jam", False, "reroute_ring_spare"
            elif ft == "gripper_stall":
                cat, rec, act = "gripper_stall", True, "retry_same_arm"
            elif ft == "grasp_slip":
                cat, rec, act = "grasp_slip", True, "retry_same_arm"
            elif ainfo["max_reach"] < 0.85:
                cat, rec, act = "reach_degradation", False, "escalate_human"
            elif any(abs(v) > 1e-4 for v in ainfo.get("placement_drift", [0.0, 0.0])):
                cat, rec, act = "placement_drift", False, "escalate_human"
            else:
                cat, rec, act = "unknown", True, "retry_same_arm"
            diag_dict = {
                "fault_category": cat,
                "recoverable_by_same_arm": rec,
                "recommended_action": act,
                "summary": f"Fallback diagnosis ({exc}): {failure.get('error', '')}",
            }

        ft = failure.get("fault_type", "")
        err_s = str(failure.get("error", ""))
        if ft == "gripper_stall":
            diag_dict.update({"fault_category": "gripper_stall", "recoverable_by_same_arm": True, "recommended_action": "retry_same_arm"})
        elif ft == "grasp_missed" or "GRASP MISSED" in err_s:
            diag_dict.update({"fault_category": "grasp_missed", "recoverable_by_same_arm": True, "recommended_action": "retry_same_arm"})
        elif ft == "grasp_slip":
            tb = world["blocks"].get(failure.get("target") or "", {})
            can_retry = aid in tb.get("reachable_by", [aid])
            diag_dict.update({"fault_category": "grasp_slip", "recoverable_by_same_arm": can_retry, "recommended_action": "retry_same_arm" if can_retry else "pickup_dropped_by_peer", "summary": f"{aid} slipped block; retry pick directly." if can_retry else f"{aid} slipped block out of reach; peer pickup needed."})
        elif ("PLACE MISS" in err_s or ft == "place_miss") and math.hypot(*(ainfo.get("placement_drift") or [0.0, 0.0])) <= 0.015:
            diag_dict.update({"fault_category": "block_perturbation", "recoverable_by_same_arm": True, "recommended_action": "repair_perturbed_slot", "summary": f"{aid} had zero-drift place miss; re-seat slot."})
        if ft in ("gripper_stall", "grasp_missed") or "GRASP MISSED" in err_s:
            diag_dict["summary"] = f"{aid} had transient grasp fault; retry pick directly."
        print(
            f"  [{aid.upper()} DIAGNOSTIC AGENT] category={diag_dict['fault_category']} | "
            f"recoverable={diag_dict['recoverable_by_same_arm']} | action={diag_dict['recommended_action']}"
        )
        print(f"  [{aid.upper()} DIAGNOSTIC AGENT] Report -> {diag_dict['summary']}")
        log_agent_event("arm_diagnosed", {"arm": aid, **diag_dict})

        return {"diag_batch": [{"arm": aid, "diagnosis": diag_dict}]}

    return arm_diagnose_node


def merge_diagnostics_node(state: AssemblyState) -> dict[str, Any]:
    updated_diags = dict(state.get("arm_diagnostics") or {})
    new_msgs: list[dict[str, Any]] = []

    for item in state.get("diag_batch") or []:
        aid = item["arm"]
        diag = item["diagnosis"]
        updated_diags[aid] = diag
        new_msgs.append(
            {
                "from": aid,
                "to": "all_agents",
                "type": "FAULT_REPORT",
                "fault_category": diag["fault_category"],
                "recommended_action": diag["recommended_action"],
                "summary": diag["summary"],
            }
        )

    # Check if any feasible work remains after updating diagnostics
    advisory = compute_routing_advisory(state["world_state"], updated_diags)
    if advisory.get("deadlock_reason") and not advisory.get("feasible_slots"):
        return {
            "arm_diagnostics": updated_diags,
            "arm_messages": new_msgs,
            "routing_advisory": advisory,
            "safety_status": "deadlock",
            "safety_reason": advisory["deadlock_reason"],
            "wave_failures": [],
        }

    return {
        "arm_diagnostics": updated_diags,
        "arm_messages": new_msgs,
        "routing_advisory": advisory,
        "safety_status": "ok",
        "safety_reason": "",
        "wave_failures": [],
    }


def escalate_human_node(state: AssemblyState) -> dict[str, Any]:
    reason = state["safety_reason"] or "Multi-arm assembly deadlock requires operator intervention."
    decision = interrupt(
        {
            "reason": reason,
            "user_request": state["user_request"],
            "world_state": state["world_state"],
        }
    )
    decision_str = str(decision).strip().lower()
    log_agent_event("operator_resumed", {"decision": decision_str})

    if decision_str in ("retry", "resume", "r"):
        print("[ESCALATE] Operator cleared fault and resumed assembly -> re-sensing workcell.")
        return {
            "operator_action": "retry",
            "replan_count": 0,
            "safety_status": "ok",
            "safety_reason": "",
            "arm_diagnostics": {},
            "arm_messages": [
                {
                    "from": "operator",
                    "to": "all_agents",
                    "type": "OPERATOR_RESUME",
                    "detail": "Operator cleared fault; re-sense and continue assembly.",
                }
            ],
        }

    print("[ESCALATE] Operator aborted suspended assembly.")
    return {
        "operator_action": "abort",
        "safety_reason": f"Assembly aborted by operator: {reason}",
    }


def summarize_node(state: AssemblyState) -> dict[str, Any]:
    world = fetch_state()
    bp = world["blueprint"]
    verified = [s for s in bp if s["status"] == "verified"]
    errs = [s["xy_error_mm"] for s in verified if s.get("xy_error_mm") is not None]
    mean_err = round(sum(errs) / len(errs), 2) if errs else None

    if state["operator_action"] == "abort":
        summary = state["safety_reason"]
    elif world["blueprint_complete"]:
        summary = (
            f"Assembly COMPLETE! Blueprint '{world['blueprint_name']}' verified "
            f"({len(verified)}/{len(bp)} blocks, mean XY error={mean_err}mm) in "
            f"{state['wave_count']} parallel wave(s) / {len(state['executed_history'])} arm actions."
        )
    else:
        summary = (
            f"Assembly stopped at {len(verified)}/{len(bp)} verified blocks after "
            f"{state['wave_count']} waves. {state.get('planner_message') or state.get('safety_reason')}"
        )

    return {"world_state": world, "final_response": summary}


# ---------------------------------------------------------------------------
# Conditional Routers (including Parallel LangGraph Send())
# ---------------------------------------------------------------------------
def route_after_sense(state: AssemblyState) -> Literal["supervisor_plan", "summarize"]:
    if state["world_state"].get("blueprint_complete"):
        return "summarize"
    if state["wave_count"] >= MAX_WAVES:
        return "summarize"
    return "supervisor_plan"


def route_after_safety(state: AssemblyState):
    if state["safety_status"] == "deadlock":
        return "escalate_human"
    if state["safety_status"] == "replan":
        if state["replan_count"] <= MAX_REPLANS_PER_WAVE:
            return "supervisor_plan"
        return "escalate_human"

    wave = state["proposed_wave"]
    if not wave:
        return "summarize"

    # Parallel fan-out: launch one arm_worker per action in the approved wave
    return [Send("arm_worker", {"action": act, "wave_id": state["wave_count"]}) for act in wave]


def route_after_verify(state: AssemblyState):
    if state["safety_status"] == "diagnose" and state["wave_failures"]:
        # Parallel fan-out: launch a local Diagnostic Agent for each failed arm
        return [
            Send("arm_diagnose", {"failure": f, "world_state": state["world_state"]})
            for f in state["wave_failures"]
        ]
    if state["world_state"].get("blueprint_complete"):
        return "summarize"
    if state["wave_count"] >= MAX_WAVES:
        return "summarize"
    return "sense"


def route_after_merge_diag(state: AssemblyState) -> Literal["sense", "escalate_human"]:
    if state["safety_status"] == "deadlock":
        return "escalate_human"
    return "sense"


def route_after_escalation(state: AssemblyState) -> Literal["sense", "summarize"]:
    return "sense" if state["operator_action"] == "retry" else "summarize"


# ---------------------------------------------------------------------------
# Graph Assembly & Mermaid Export
# ---------------------------------------------------------------------------
def build_assembly_graph(llm: ChatOpenAI):
    graph = StateGraph(AssemblyState)

    graph.add_node("sense", sense_node)
    graph.add_node("supervisor_plan", make_supervisor_plan_node(llm))
    graph.add_node("peer_negotiate", peer_negotiate_node)
    graph.add_node("safety_gate", safety_gate_node)
    graph.add_node("arm_worker", arm_worker_node)
    graph.add_node("verify_wave", verify_wave_node)
    graph.add_node("arm_diagnose", make_arm_diagnose_node(llm))
    graph.add_node("merge_diagnostics", merge_diagnostics_node)
    graph.add_node("escalate_human", escalate_human_node)
    graph.add_node("summarize", summarize_node)

    graph.add_edge(START, "sense")
    graph.add_conditional_edges("sense", route_after_sense, ["supervisor_plan", "summarize"])
    graph.add_edge("supervisor_plan", "peer_negotiate")
    graph.add_edge("peer_negotiate", "safety_gate")
    graph.add_conditional_edges(
        "safety_gate",
        route_after_safety,
        ["arm_worker", "supervisor_plan", "escalate_human", "summarize"],
    )
    graph.add_edge("arm_worker", "verify_wave")
    graph.add_conditional_edges(
        "verify_wave",
        route_after_verify,
        ["arm_diagnose", "sense", "summarize"],
    )
    graph.add_edge("arm_diagnose", "merge_diagnostics")
    graph.add_conditional_edges("merge_diagnostics", route_after_merge_diag, ["sense", "escalate_human"])
    graph.add_conditional_edges("escalate_human", route_after_escalation, ["sense", "summarize"])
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
            val = interrupts[0].value
            return val if isinstance(val, dict) else {"reason": str(val)}
    return {"reason": "Graph paused awaiting operator input."}


def make_initial_state(user_request: str) -> AssemblyState:
    return {
        "user_request": user_request,
        "world_state": {},
        "routing_advisory": {},
        "verified_slots": [],
        "proposed_wave": [],
        "wave_count": 0,
        "replan_count": 0,
        "safety_status": "ok",
        "safety_reason": "",
        "planner_message": "",
        "wave_results": [],
        "wave_failures": [],
        "diag_batch": [],
        "arm_diagnostics": {},
        "arm_messages": [],
        "executed_history": [],
        "operator_action": "",
        "final_response": "",
    }


# ---------------------------------------------------------------------------
# Interactive CLI & Fault Injection Shortcuts
# ---------------------------------------------------------------------------
def handle_shortcut(cmd: str, app) -> str:
    parts = cmd.strip().split()
    if not parts:
        return "handled"
    op = parts[0].lower()

    if op == "/state":
        print_workcell_summary(fetch_state())
        return "handled"

    if op == "/reset":
        requests.post(f"{SIM_URL}/reset", json={"clear_faults": True}, timeout=5)
        time.sleep(0.25)
        print("[RESET] Workcell reset & faults cleared.")
        print_workcell_summary(fetch_state())
        return "reset"

    if op == "/blueprint" and len(parts) == 2:
        resp = requests.post(f"{SIM_URL}/blueprint", json={"path": parts[1]}, timeout=5)
        resp.raise_for_status()
        time.sleep(0.25)
        print(f"[BLUEPRINT] Loaded {parts[1]}")
        print_workcell_summary(fetch_state())
        return "reset"

    if op in ("/jam", "/unjam") and len(parts) >= 2:
        aid = parts[1] if parts[1].startswith("arm_") else f"arm_{parts[1]}"
        ftype = "jam_arm" if op == "/jam" else "unjam_arm"
        release = not (len(parts) >= 3 and parts[2].lower() == "hold")
        requests.post(f"{SIM_URL}/fault", json={"type": ftype, "arm": aid, "release_on_jam": release}, timeout=5)
        time.sleep(0.2)
        print(f"[FAULT] Sent {ftype} -> {aid} (release_on_jam={release})")
        print_workcell_summary(fetch_state())
        return "handled"

    if op == "/schedule_jam" and len(parts) >= 3:
        aid = parts[1] if parts[1].startswith("arm_") else f"arm_{parts[1]}"
        action = parts[2]
        pct = float(parts[3]) if len(parts) >= 4 else 0.5
        release = not (len(parts) >= 5 and parts[4].lower() == "hold")
        trig = {
            "arm": aid,
            "action": action,
            "progress": pct,
            "fault": "mid_motion_jam",
            "release_on_jam": release,
        }
        requests.post(f"{SIM_URL}/fault_schedule", json=trig, timeout=5)
        print(f"[FAULT SCHEDULED] {trig}")
        return "handled"

    if op == "/schedule_fault" and len(parts) >= 4:
        # /schedule_fault arm_2 pick gripper_stall 0.5
        aid = parts[1] if parts[1].startswith("arm_") else f"arm_{parts[1]}"
        trig = {
            "arm": aid,
            "action": parts[2],
            "fault": parts[3],
            "progress": float(parts[4]) if len(parts) >= 5 else 0.5,
        }
        requests.post(f"{SIM_URL}/fault_schedule", json=trig, timeout=5)
        print(f"[FAULT SCHEDULED] {trig}")
        return "handled"

    if op == "/perturb":
        payload: dict[str, Any] = {"type": "block_perturbation"}
        if len(parts) >= 2:
            payload["block_id"] = parts[1]
        requests.post(f"{SIM_URL}/fault", json=payload, timeout=5)
        time.sleep(0.4)
        print(f"[FAULT] Injected block_perturbation ({payload.get('block_id', 'auto')})")
        print_workcell_summary(fetch_state())
        return "handled"

    if op == "/profile":
        # /profile [seed] [slip_prob] [stall_prob] [perturb_prob]
        seed = int(parts[1]) if len(parts) >= 2 else 42
        probs = {
            "grasp_slip": float(parts[2]) if len(parts) >= 3 else 0.08,
            "gripper_stall": float(parts[3]) if len(parts) >= 4 else 0.08,
            "block_perturbation": float(parts[4]) if len(parts) >= 5 else 0.05,
        }
        requests.post(f"{SIM_URL}/fault_profile", json={"seed": seed, "probs": probs}, timeout=5)
        print(f"[FAULT PROFILE] Enabled probabilistic faults (seed={seed}): {probs}")
        return "handled"

    if op == "/graph":
        print(export_mermaid_diagram(app))
        return "handled"

    print(
        "[HELP] Shortcuts:\n"
        "  /state | /reset | /blueprint blueprints/base4.json\n"
        "  /jam <1-4> [hold] | /unjam <1-4> | /perturb [block_id]\n"
        "  /schedule_jam <1-4> <pick|handoff|place> [0.5] [hold]\n"
        "  /schedule_fault <1-4> <action> <fault_type> [0.5]\n"
        "  /profile [seed] [slip_p] [stall_p] [perturb_p] | /graph | exit"
    )
    return "handled"


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Arm Block Assembly LangGraph Orchestrator.")
    parser.add_argument("--blueprint", type=str, default="", help="Optional blueprint JSON to load at startup.")
    parser.add_argument("--auto", action="store_true", help="Run assembly immediately once and exit.")
    args = parser.parse_args()

    llm = build_model()
    app = build_assembly_graph(llm)
    export_mermaid_diagram(app)
    print(f"[INIT] Multi-Arm Assembly Graph compiled -> {MERMAID_FILE.name}")

    if args.blueprint:
        requests.post(f"{SIM_URL}/blueprint", json={"path": args.blueprint}, timeout=5).raise_for_status()
        time.sleep(0.25)

    if args.auto:
        config = {"configurable": {"thread_id": "auto-ep-1"}, "recursion_limit": 250}
        t0 = time.time()
        res = app.invoke(make_initial_state("Assemble the loaded target blueprint."), config=config)
        intr = get_interrupt_payload(app, config)
        if intr is not None:
            print(f"\n[PAUSED / DEADLOCK] {intr.get('reason')} (elapsed={time.time() - t0:.1f}s)")
        else:
            print(f"\n[FINAL] {res.get('final_response', '')} (elapsed={time.time() - t0:.1f}s)")
        return

    print(
        "Type a command (e.g. 'Build the target blueprint') or shortcut:\n"
        "  /state | /reset | /blueprint <path> | /schedule_jam 2 handoff 0.5 | "
        "/unjam 2 | /profile | /graph | exit\n"
    )

    episode = 1
    paused = False

    while True:
        config = {"configurable": {"thread_id": f"assembly-ep-{episode}"}, "recursion_limit": 250}
        prompt_label = "\nPaused (run /unjam then type 'resume' or 'abort') > " if paused else "\nYou > "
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
                    paused = False
            except Exception as exc:
                print(f"[SHORTCUT ERROR] {exc}")
            continue

        try:
            t0 = time.time()
            if paused:
                choice = user_input.lower()
                if choice in ("resume", "retry", "r"):
                    res = app.invoke(Command(resume="retry"), config=config)
                elif choice in ("abort", "cancel", "a"):
                    res = app.invoke(Command(resume="abort"), config=config)
                else:
                    print("[PAUSED] Fix the fault (e.g. '/unjam 2'), then type 'resume' or 'abort'.")
                    continue
            else:
                res = app.invoke(make_initial_state(user_input), config=config)

            interrupt_payload = get_interrupt_payload(app, config)
            if interrupt_payload is not None:
                paused = True
                print("\n[PAUSED - OPERATOR INTERVENTION REQUIRED]")
                print(f"  Reason : {interrupt_payload.get('reason')}")
                print("  Action : Clear the fault (e.g. '/unjam 2'), then type 'resume' or 'abort'.")
                print_workcell_summary(fetch_state())
            else:
                paused = False
                print(f"\n[FINAL] {res.get('final_response', '')} (elapsed={time.time() - t0:.1f}s)")
                print_workcell_summary(fetch_state())
                episode += 1
        except Exception as exc:
            print(f"[GRAPH ERROR] {exc}")


if __name__ == "__main__":
    main()