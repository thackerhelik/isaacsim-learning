import time
import requests

SIM_URL = "http://127.0.0.1:8000"


def get_state():
    r = requests.get(f"{SIM_URL}/state", timeout=5)
    r.raise_for_status()
    return r.json()


def send_cmd(arm: str, action: str, **kwargs):
    r = requests.post(f"{SIM_URL}/command", json={"arm": arm, "action": action, **kwargs}, timeout=5)
    r.raise_for_status()


def wait_arms(arms: list[str], timeout: float = 25.0):
    deadline = time.time() + timeout
    time.sleep(0.1)
    while time.time() < deadline:
        st = get_state()
        if all(not st["arms"][a]["busy"] for a in arms):
            return st
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {arms}")


def main():
    print("[TEST] Resetting 4-arm workcell (tower8)...")
    requests.post(f"{SIM_URL}/reset", json={"clear_faults": True}, timeout=5)
    time.sleep(0.3)
    st = get_state()
    print(f"[TEST] Connected: {st['backend']} | arms={st['num_arms']} | blueprint={st['blueprint_name']}")

    # 1. Parallel pick wave across all 4 arms
    print("\n[TEST 1] Parallel pick wave (all 4 arms picking simultaneously)...")
    send_cmd("arm_1", "pick", block_id="red_1")
    send_cmd("arm_2", "pick", block_id="blue_1")
    send_cmd("arm_3", "pick", block_id="green_1")
    send_cmd("arm_4", "pick", block_id="yellow_1")
    st = wait_arms(["arm_1", "arm_2", "arm_3", "arm_4"])
    for a in ("arm_1", "arm_2", "arm_3", "arm_4"):
        print(f"  {a}: holding={st['arms'][a]['holding']} ok={st['arms'][a]['command_ok']}")

    # 2. Clean 1-hop handoff (yellow_1 -> ne_L1) + 2-hop diagonal relay & vertical stack (red_1 -> ne_L2)
    print("\n[TEST 2] 1-hop handoff (yellow_1 -> ne_L1) + 2-hop diagonal relay & vertical stack (red_1 -> ne_L2)...")
    requests.post(f"{SIM_URL}/reset", json={"clear_faults": True}, timeout=5)
    time.sleep(0.3)

    send_cmd("arm_4", "pick", block_id="yellow_1")
    send_cmd("arm_1", "pick", block_id="red_1")
    wait_arms(["arm_4", "arm_1"])

    send_cmd("arm_4", "handoff", pad_id="pad_n")
    send_cmd("arm_1", "handoff", pad_id="pad_s")
    wait_arms(["arm_4", "arm_1"])

    send_cmd("arm_4", "retreat")
    send_cmd("arm_1", "retreat")
    wait_arms(["arm_4", "arm_1"])

    send_cmd("arm_3", "pick", block_id="yellow_1")
    send_cmd("arm_2", "pick", block_id="red_1")
    st = wait_arms(["arm_3", "arm_2"])
    print(
        f"  Mid-relay picks: arm_3 holding={st['arms']['arm_3']['holding']} | "
        f"arm_2 holding={st['arms']['arm_2']['holding']}"
    )

    send_cmd("arm_3", "place", slot_id="ne_L1")
    send_cmd("arm_2", "handoff", pad_id="pad_e")
    st = wait_arms(["arm_3", "arm_2"])
    ne_l1 = next(s for s in st["blueprint"] if s["slot_id"] == "ne_L1")
    ne_l2 = next(s for s in st["blueprint"] if s["slot_id"] == "ne_L2")
    print(
        f"  After Layer 1: ne_L1={ne_l1['status']} (err={ne_l1['xy_error_mm']}mm) | "
        f"yellow_1={st['blocks']['yellow_1']['pos']} | ne_L2 unlocked={ne_l2['unlocked']}"
    )

    send_cmd("arm_2", "retreat")
    wait_arms(["arm_2"])
    send_cmd("arm_3", "pick", block_id="red_1")
    wait_arms(["arm_3"])
    send_cmd("arm_3", "place", slot_id="ne_L2")
    st = wait_arms(["arm_3"])
    ne_l2 = next(s for s in st["blueprint"] if s["slot_id"] == "ne_L2")
    print(
        f"  After Layer 2 stack: ne_L2={ne_l2['status']} (err={ne_l2['xy_error_mm']}mm, "
        f"block={ne_l2['occupant_block']}) | red_1={st['blocks']['red_1']['pos']}"
    )

    # 3. Deterministic mid-motion jam while carrying a block
    print("\n[TEST 3] Scheduling deterministic mid-motion jam on arm_4 during handoff (50% progress, release_on_jam=True)...")
    requests.post(
        f"{SIM_URL}/fault_schedule",
        json={"arm": "arm_4", "action": "handoff", "progress": 0.5, "fault": "mid_motion_jam", "release_on_jam": True},
        timeout=5,
    )
    send_cmd("arm_4", "pick", block_id="yellow_2")
    wait_arms(["arm_4"])
    send_cmd("arm_4", "handoff", pad_id="pad_w")
    wait_arms(["arm_4"])
    time.sleep(0.5)  # Allow dropped block to settle on table under gravity
    st = get_state()
    print(f"  arm_4 jammed={st['arms']['arm_4']['jammed']} | fault={st['arms']['arm_4']['last_fault_type']}")
    print(
        f"  dropped yellow_2 pos={st['blocks']['yellow_2']['pos']} | "
        f"reachable_by={st['blocks']['yellow_2']['reachable_by']}"
    )

    # 4. Block perturbation on stacked top block
    print("\n[TEST 4] Injecting block_perturbation (bump/wind gust) on stacked red_1...")
    requests.post(f"{SIM_URL}/fault", json={"type": "block_perturbation", "block_id": "red_1"}, timeout=5)
    time.sleep(0.8)
    st = get_state()
    ne_l2 = next(s for s in st["blueprint"] if s["slot_id"] == "ne_L2")
    print(
        f"  After perturbation: ne_L2={ne_l2['status']} | "
        f"red_1 pos={st['blocks']['red_1']['pos']} zone={st['blocks']['red_1']['zone']}"
    )


if __name__ == "__main__":
    main()