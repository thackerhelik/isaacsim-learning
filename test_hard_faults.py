import csv
import json
import math
import time
from pathlib import Path
from typing import Any

from langgraph.types import Command
import assembly_agents as aa
import assembly_demo as ad

BP_PATH = "blueprints/hex_arch24.json"
SCENARIOS = [
    {
        "name": "mid_motion_jam_arm3",
        "trigger": {
            "arm": "arm_3",
            "action": "handoff",
            "fault": "mid_motion_jam",
            "progress": 0.50,
            "release_on_jam": True,
        },
    },
    {
        "name": "placement_drift_arm2",
        "trigger": {
            "arm": "arm_2",
            "action": "place",
            "fault": "placement_drift",
            "offset": [0.036, -0.032],
        },
    },
    {
        "name": "reach_degradation_arm4",
        "trigger": {
            "arm": "arm_4",
            "action": "place",
            "fault": "reach_degradation",
            "max_reach": 0.45,
        },
    },
]


def repair_hardware(world: dict[str, Any], orig_reach: dict[str, float]) -> list[str]:
    repaired: list[str] = []
    for aid, info in (world.get("arms") or {}).items():
        if info.get("jammed"):
            ad.sim_post("/fault", {"type": "unjam_arm", "arm": aid})
            repaired.append(f"unjam:{aid}")
        drift = info.get("placement_drift") or [0.0, 0.0]
        if math.hypot(drift[0], drift[1]) > 0.015:
            ad.sim_post("/fault", {"type": "placement_drift", "arm": aid, "offset": [0.0, 0.0]})
            repaired.append(f"recalibrate:{aid}")
        target_r = orig_reach.get(aid, 0.95)
        if info.get("max_reach", target_r) < target_r - 0.05:
            ad.sim_post("/fault", {"type": "reach_degradation", "arm": aid, "max_reach": target_r})
            repaired.append(f"restore_reach:{aid}")
    return repaired


def main() -> None:
    model = aa.build_model()
    graph = aa.build_assembly_graph(model)
    rows: list[dict[str, Any]] = []

    for idx, sc in enumerate(SCENARIOS, start=1):
        print(f"\n================ HARD FAULT {idx}/{len(SCENARIOS)}: {sc['name']} ================")
        ad.sim_post("/reset")
        ad.sim_post("/blueprint", {"path": BP_PATH})
        ad.sim_post("/fault_profile", {"probs": {}, "seed": 0})
        ad.sim_post("/fault_schedule", {"clear": True})
        ad.sim_post("/fault_schedule", sc["trigger"])

        world = ad.sim_get("/state")
        orig_reach = {aid: float(info["max_reach"]) for aid, info in world["arms"].items()}
        total_slots = len(world["blueprint"])
        stream_input: Any = ad.make_initial_state(
            "Build the target blueprint and recover or escalate on any hardware fault.", world
        )
        config = {"configurable": {"thread_id": f"hard_{sc['name']}"}, "recursion_limit": 1600}

        t0 = time.time()
        waves = 0
        interventions = 0
        verified_at_first_intr: int | None = None
        first_reason = ""
        repairs_log: list[str] = []
        status = "completed"

        try:
            while True:
                for update in graph.stream(stream_input, config=config, stream_mode="updates"):
                    for node_name, delta in update.items():
                        if isinstance(delta, dict) and node_name == "verify_wave":
                            waves += 1

                intr = aa.get_interrupt_payload(graph, config)
                if intr is None:
                    break

                cur = ad.sim_get("/state")
                cur_verified = sum(1 for s in cur["blueprint"] if s["status"] == "verified")
                reason = intr.get("reason", "deadlock")
                if verified_at_first_intr is None:
                    verified_at_first_intr = cur_verified
                    first_reason = reason

                interventions += 1
                if interventions > 5:
                    status = f"max_interventions:{reason}"
                    break

                repaired = repair_hardware(cur, orig_reach)
                repairs_log.extend(repaired)
                time.sleep(0.30)
                print(
                    f"  [OPERATOR #{interventions}] verified={cur_verified}/{total_slots} | "
                    f"repaired={repaired} | reason={reason}"
                )
                stream_input = Command(resume="retry")
        except Exception as exc:
            status = f"error:{exc}"

        final_world = ad.sim_get("/state")
        final_verified = sum(1 for s in final_world["blueprint"] if s["status"] == "verified")
        completed = final_verified == total_slots
        if not completed and status == "completed":
            status = "incomplete"

        row = {
            "scenario": sc["name"],
            "completed": completed,
            "verified_at_interrupt": verified_at_first_intr,
            "final_verified": final_verified,
            "total_slots": total_slots,
            "interventions": interventions,
            "repairs": ";".join(repairs_log),
            "waves": waves,
            "mean_xy_err_mm": ad.compute_mean_xy_error_mm(final_world),
            "wall_time_s": round(time.time() - t0, 2),
            "status": status,
            "interrupt_reason": first_reason[:140],
        }
        rows.append(row)
        print("  ->", row)

    out_dir = Path("benchmarks")
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "hex24_hard_faults.csv"
    json_path = out_dir / "hex24_hard_faults.json"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved {csv_path} and {json_path}")


if __name__ == "__main__":
    main()