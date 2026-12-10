import argparse
import json
import math
import queue
import random
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
BLUEPRINTS_DIR = BASE_DIR / "blueprints"
SIM_LOG = BASE_DIR / "assembly_sim_logs.jsonl"

# Arm kinematics (matching Franka reach envelope with elbow-up analytical IK)
SHOULDER_Z = 0.34
L1 = 0.48
L2 = 0.46
WRIST_LEN = 0.10
DEFAULT_MAX_REACH = 0.92

BLOCK_HALF = 0.025  # 5 cm cubes
BLOCK_SIZE = 0.050
BLOCKS_PER_ARM = 3  # 2 primary + 1 spare per color

HOME_JOINTS = np.array([0.0, -0.25, 1.55, math.pi - (-0.25 + 1.55)], dtype=float)
RETREAT_JOINTS = np.array([0.0, -0.55, 1.65, math.pi - (-0.55 + 1.65)], dtype=float)
GRIP_OPEN = 0.044
GRIP_CLOSED = 0.031

COLOR_RGBA = {
    "red": "0.92 0.25 0.22 1",
    "blue": "0.22 0.56 0.94 1",
    "green": "0.20 0.76 0.42 1",
    "yellow": "0.95 0.74 0.16 1",
    "purple": "0.66 0.33 0.97 1",
    "orange": "0.98 0.45 0.09 1",
}

COLOR_PAD_RGBA = {
    "red": "0.92 0.25 0.22 0.28",
    "blue": "0.22 0.56 0.94 0.28",
    "green": "0.20 0.76 0.42 0.28",
    "yellow": "0.95 0.74 0.16 0.28",
    "purple": "0.66 0.33 0.97 0.28",
    "orange": "0.98 0.45 0.09 0.28",
}

VALID_FAULTS = (
    "mid_motion_jam",
    "grasp_slip",
    "block_perturbation",
    "gripper_stall",
    "reach_degradation",
    "placement_drift",
)

# Supply block offsets in each arm's local frame (+Y points toward workcell center)
# Chosen for >22cm spacing between blocks, |j1| < 2.4 rad, and >1.05m from neighbor arms
LOCAL_BIN_OFFSETS = [
    (-0.33, -0.04),
    (0.33, -0.04),
    (-0.24, -0.25),
]


def log_sim_event(event: str, details: dict[str, Any]) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "details": details,
    }
    with SIM_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def build_layout(num_arms: int, blocks_per_arm: int = BLOCKS_PER_ARM) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return (arms_cfg, pads_cfg, columns_cfg) for 2, 3, or 4 arms."""
    if num_arms == 4:
        arm_specs = [
            ("arm_1", "red", (-0.62, -0.62), "sw", ["pad_s", "pad_w"]),
            ("arm_2", "blue", (0.62, -0.62), "se", ["pad_s", "pad_e"]),
            ("arm_3", "green", (0.62, 0.62), "ne", ["pad_e", "pad_n"]),
            ("arm_4", "yellow", (-0.62, 0.62), "nw", ["pad_n", "pad_w"]),
        ]
        pads_cfg = {
            "pad_s": {"pos": [0.0, -0.48, 0.0], "arms": ["arm_1", "arm_2"]},
            "pad_e": {"pos": [0.48, 0.0, 0.0], "arms": ["arm_2", "arm_3"]},
            "pad_n": {"pos": [0.0, 0.48, 0.0], "arms": ["arm_3", "arm_4"]},
            "pad_w": {"pos": [-0.48, 0.0, 0.0], "arms": ["arm_4", "arm_1"]},
        }
        columns_cfg = {
            "sw": {"xy": [-0.08, -0.08], "owner": "arm_1"},
            "se": {"xy": [0.08, -0.08], "owner": "arm_2"},
            "ne": {"xy": [0.08, 0.08], "owner": "arm_3"},
            "nw": {"xy": [-0.08, 0.08], "owner": "arm_4"},
        }
    elif num_arms == 3:
        r_base = 0.78
        angles = [-math.pi / 2, math.pi / 6, 5 * math.pi / 6]
        names = [("arm_1", "red", "c1"), ("arm_2", "blue", "c2"), ("arm_3", "green", "c3")]
        arm_specs = []
        columns_cfg = {}
        for idx, ((aid, color, col), ang) in enumerate(zip(names, angles)):
            bx, by = round(r_base * math.cos(ang), 3), round(r_base * math.sin(ang), 3)
            p_prev = f"pad_{((idx - 1) % 3) + 1}{idx + 1}" if idx > 0 else "pad_31"
            p_next = f"pad_{idx + 1}{((idx + 1) % 3) + 1}" if idx < 2 else "pad_31"
            arm_specs.append((aid, color, (bx, by), col, [p_prev, p_next]))
            columns_cfg[col] = {
                "xy": [round(0.11 * math.cos(ang), 3), round(0.11 * math.sin(ang), 3)],
                "owner": aid,
            }
        pads_cfg = {}
        pairs = [(0, 1, "pad_12"), (1, 2, "pad_23"), (2, 0, "pad_31")]
        for i, j, pid in pairs:
            b1, b2 = arm_specs[i][2], arm_specs[j][2]
            pads_cfg[pid] = {
                "pos": [round((b1[0] + b2[0]) * 0.45, 3), round((b1[1] + b2[1]) * 0.45, 3), 0.0],
                "arms": [arm_specs[i][0], arm_specs[j][0]],
            }
    elif num_arms == 6:
        r_base = 0.86
        r_pad = 0.60
        r_col = 0.12
        names = [
            ("arm_1", "red", "c1"), ("arm_2", "blue", "c2"), ("arm_3", "green", "c3"),
            ("arm_4", "yellow", "c4"), ("arm_5", "purple", "c5"), ("arm_6", "orange", "c6"),
        ]
        arm_specs = []
        columns_cfg = {}
        pads_cfg = {}
        for idx, (aid, color, col) in enumerate(names):
            ang = -math.pi / 2 + idx * (math.pi / 3)
            bx, by = round(r_base * math.cos(ang), 3), round(r_base * math.sin(ang), 3)
            nxt = (idx + 1) % 6
            prv = (idx - 1) % 6
            p_prev = f"pad_{prv + 1}{idx + 1}"
            p_next = f"pad_{idx + 1}{nxt + 1}"
            arm_specs.append((aid, color, (bx, by), col, [p_prev, p_next]))
            columns_cfg[col] = {
                "xy": [round(r_col * math.cos(ang), 3), round(r_col * math.sin(ang), 3)],
                "owner": aid,
            }
            mid_ang = ang + math.pi / 6
            pads_cfg[p_next] = {
                "pos": [round(r_pad * math.cos(mid_ang), 3), round(r_pad * math.sin(mid_ang), 3), 0.0],
                "arms": [aid, names[nxt][0]],
            }
    elif num_arms == 2:
        arm_specs = [
            ("arm_1", "red", (0.0, -0.65), "sw", ["pad_c"]),
            ("arm_2", "blue", (0.0, 0.65), "ne", ["pad_c"]),
        ]
        pads_cfg = {
            "pad_c": {"pos": [0.0, 0.0, 0.0], "arms": ["arm_1", "arm_2"]},
        }
        columns_cfg = {
            "sw": {"xy": [0.0, -0.22], "owner": "arm_1"},
            "ne": {"xy": [0.0, 0.22], "owner": "arm_2"},
        }
    else:
        raise ValueError(f"Unsupported num_arms={num_arms}. Choose 2, 3, 4, or 6.")

    arms_cfg: dict[str, Any] = {}
    for aid, color, (bx, by), col, pads in arm_specs:
        # Yaw so local +Y faces workcell origin (0, 0)
        theta = math.atan2(bx, -by)
        c, s = math.cos(theta), math.sin(theta)
        bin_positions = []
        hex_offsets = [(-0.16, -0.34), (0.16, -0.34), (-0.14, -0.52), (0.14, -0.52), (-0.20, -0.68), (0.20, -0.68)]
        std_offsets = list(LOCAL_BIN_OFFSETS) + [(-0.18, -0.44), (0.18, -0.44), (-0.20, -0.62)]
        bin_offsets = (hex_offsets if num_arms == 6 else std_offsets)[:blocks_per_arm]
        for lx, ly in bin_offsets:
            wx = bx + c * lx - s * ly
            wy = by + s * lx + c * ly
            bin_positions.append([round(wx, 4), round(wy, 4), BLOCK_HALF])

        arms_cfg[aid] = {
            "color": color,
            "base_pos": [bx, by, 0.0],
            "theta": theta,
            "owned_column": col,
            "reachable_pads": pads,
            "bin_positions": bin_positions,
        }

    return arms_cfg, pads_cfg, columns_cfg


def build_workcell_xml(
    arms_cfg: dict[str, Any],
    pads_cfg: dict[str, Any],
    columns_cfg: dict[str, Any],
    blocks_cfg: dict[str, Any],
) -> str:
    pad_geoms = []
    for pid, pinfo in pads_cfg.items():
        px, py, _ = pinfo["pos"]
        pad_geoms.append(
            f'    <geom name="{pid}_marker" type="cylinder" pos="{px:.4f} {py:.4f} 0.001" '
            f'size="0.075 0.001" rgba="0.30 0.82 0.88 0.30" contype="0" conaffinity="0"/>'
        )

    col_geoms = []
    for cid, cinfo in columns_cfg.items():
        cx, cy = cinfo["xy"]
        owner_color = arms_cfg[cinfo["owner"]]["color"]
        col_geoms.append(
            f'    <geom name="slot_{cid}_marker" type="box" pos="{cx:.4f} {cy:.4f} 0.0015" '
            f'size="0.038 0.038 0.0015" rgba="{COLOR_PAD_RGBA[owner_color]}" contype="0" conaffinity="0"/>'
        )

    # Central build platform outline
    platform_geom = (
        f'    <geom name="build_platform" type="box" pos="0 0 0.0006" '
        f'size="{0.19 if len(arms_cfg) >= 6 else 0.16} {0.19 if len(arms_cfg) >= 6 else 0.16} 0.0006" rgba="0.85 0.88 0.92 0.14" contype="0" conaffinity="0"/>'
    )

    block_bodies = []
    for bid, binfo in blocks_cfg.items():
        x, y, z = binfo["home_pos"]
        rgba = COLOR_RGBA[binfo["color"]]
        block_bodies.append(
            f'    <body name="{bid}" pos="{x:.4f} {y:.4f} {z:.4f}">\n'
            f'      <freejoint name="{bid}_free"/>\n'
            f'      <geom name="{bid}_geom" type="box" size="{BLOCK_HALF} {BLOCK_HALF} {BLOCK_HALF}" '
            f'mass="0.15" rgba="{rgba}" condim="4" friction="1.5 0.05 0.01" solref="0.01 1" solimp="0.95 0.99 0.001"/>\n'
            f"    </body>"
        )

    arm_bodies = []
    actuators = []
    for aid, ainfo in arms_cfg.items():
        bx, by, _ = ainfo["base_pos"]
        th = ainfo["theta"]
        qw, qz = math.cos(th / 2.0), math.sin(th / 2.0)
        rgba = COLOR_RGBA[ainfo["color"]]
        arm_bodies.append(
            f"""    <body name="{aid}_base" pos="{bx:.4f} {by:.4f} 0" quat="{qw:.6f} 0 0 {qz:.6f}">
      <geom type="cylinder" size="0.075 0.07" pos="0 0 0.07" rgba="0.82 0.86 0.90 1" contype="0" conaffinity="0"/>
      <body name="{aid}_shoulder" pos="0 0 0.14" gravcomp="1">
        <joint name="{aid}_j1" type="hinge" axis="0 0 1" range="-3.0 3.0" damping="6"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.20" size="0.048" rgba="0.90 0.92 0.95 1"/>
        <body name="{aid}_upper" pos="0 0 0.20" gravcomp="1">
          <joint name="{aid}_j2" type="hinge" axis="-1 0 0" range="-1.8 2.2" damping="6"/>
          <geom type="capsule" fromto="0 0 0 0 0 {L1}" size="0.040" rgba="{rgba}"/>
          <body name="{aid}_forearm" pos="0 0 {L1}" gravcomp="1">
            <joint name="{aid}_j3" type="hinge" axis="-1 0 0" range="-0.2 2.7" damping="5"/>
            <geom type="capsule" fromto="0 0 0 0 0 {L2}" size="0.034" rgba="0.90 0.92 0.95 1"/>
            <body name="{aid}_wrist" pos="0 0 {L2}" gravcomp="1">
              <joint name="{aid}_j4" type="hinge" axis="-1 0 0" range="-2.8 2.8" damping="3"/>
              <geom type="box" pos="0 0 0.035" size="0.052 0.022 0.020" rgba="0.25 0.30 0.38 1"/>
              <body name="{aid}_fl_body" pos="0 0 0.055" gravcomp="1">
                <joint name="{aid}_fl" type="slide" axis="1 0 0" range="0.020 0.048" damping="2"/>
                <geom type="box" pos="0 0 0.035" size="0.007 0.012 0.035" rgba="0.75 0.80 0.86 1" contype="0" conaffinity="0"/>
              </body>
              <body name="{aid}_fr_body" pos="0 0 0.055" gravcomp="1">
                <joint name="{aid}_fr" type="slide" axis="-1 0 0" range="0.020 0.048" damping="2"/>
                <geom type="box" pos="0 0 0.035" size="0.007 0.012 0.035" rgba="0.75 0.80 0.86 1" contype="0" conaffinity="0"/>
              </body>
              <site name="{aid}_ee" pos="0 0 0.10" size="0.012" rgba="{rgba}"/>
            </body>
          </body>
        </body>
      </body>
    </body>"""
        )
        actuators.append(
            f"""    <position name="{aid}_a1" joint="{aid}_j1" kp="600" kv="50"/>
    <position name="{aid}_a2" joint="{aid}_j2" kp="650" kv="55"/>
    <position name="{aid}_a3" joint="{aid}_j3" kp="600" kv="50"/>
    <position name="{aid}_a4" joint="{aid}_j4" kp="300" kv="25"/>
    <position name="{aid}_afl" joint="{aid}_fl" kp="150" kv="12"/>
    <position name="{aid}_afr" joint="{aid}_fr" kp="150" kv="12"/>"""
        )

    return f"""<mujoco model="multi_arm_assembly_workcell">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="5" noslip_tolerance="1e-6"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight diffuse="0.72 0.72 0.72" ambient="0.32 0.32 0.32"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.11 0.14 0.20" rgb2="0.16 0.20 0.28" width="512" height="512"/>
    <material name="grid_mat" texture="grid" texrepeat="10 10" reflectance="0.06"/>
  </asset>
  <worldbody>
    <light pos="0 0 3.0" dir="0 0 -1" diffuse="0.88 0.88 0.88"/>
    <geom name="floor" type="plane" size="2.8 2.8 0.1" material="grid_mat" condim="4" friction="1.4 0.05 0.01" solref="0.01 1" solimp="0.95 0.99 0.001"/>
{platform_geom}
{chr(10).join(pad_geoms)}
{chr(10).join(col_geoms)}
{chr(10).join(block_bodies)}
{chr(10).join(arm_bodies)}
  </worldbody>
  <actuator>
{chr(10).join(actuators)}
  </actuator>
</mujoco>
"""


def default_blueprint_for_arms(num_arms: int, columns_cfg: dict[str, Any], arms_cfg: dict[str, Any]) -> dict[str, Any]:
    if num_arms == 4:
        path = BLUEPRINTS_DIR / "tower8.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    cols = list(columns_cfg.keys())
    colors = [arms_cfg[columns_cfg[c]["owner"]]["color"] for c in cols]
    slots = []
    for i, col in enumerate(cols):
        # Rotate color by 1 to require handoffs
        target_color = colors[(i + 1) % len(colors)]
        slots.append(
            {
                "slot_id": f"{col}_L1",
                "column": col,
                "layer": 1,
                "color": target_color,
                "depends_on": None,
            }
        )
    return {"name": f"auto_{num_arms}arm", "arms_required": num_arms, "slots": slots}


class AssemblyWorkcell:
    def __init__(
        self,
        num_arms: int = 4,
        blueprint: dict[str, Any] | None = None,
        step_delay: float = 0.0,
        blocks_per_arm: int = BLOCKS_PER_ARM,
    ) -> None:
        self.num_arms = num_arms
        self.blocks_per_arm = blocks_per_arm
        self.step_delay = step_delay
        self.arms_cfg, self.pads_cfg, self.columns_cfg = build_layout(num_arms, blocks_per_arm=blocks_per_arm)

        self.blocks_cfg: dict[str, dict[str, Any]] = {}
        for aid, ainfo in self.arms_cfg.items():
            color = ainfo["color"]
            for idx, bpos in enumerate(ainfo["bin_positions"], start=1):
                bid = f"{color}_{idx}"
                self.blocks_cfg[bid] = {
                    "color": color,
                    "home_arm": aid,
                    "home_pos": bpos,
                }

        self.blueprint = blueprint or default_blueprint_for_arms(num_arms, self.columns_cfg, self.arms_cfg)
        self.slot_map: dict[str, dict[str, Any]] = {}
        self._index_blueprint(self.blueprint)

        xml = build_workcell_xml(self.arms_cfg, self.pads_cfg, self.columns_cfg, self.blocks_cfg)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self.lock = threading.Lock()
        self.cmd_queue: queue.Queue[dict[str, Any]] = queue.Queue()

        self.arm_ids = list(self.arms_cfg.keys())
        self.block_ids = list(self.blocks_cfg.keys())

        self.arm_qpos_idx = {
            aid: [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{aid}_j{i}")
                ]
                for i in range(1, 5)
            ]
            for aid in self.arm_ids
        }
        self.grip_qpos_idx = {
            aid: [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{aid}_fl")
                ],
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{aid}_fr")
                ],
            ]
            for aid in self.arm_ids
        }
        self.arm_act_idx = {
            aid: [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{aid}_a{i}")
                for i in range(1, 5)
            ]
            for aid in self.arm_ids
        }
        self.grip_act_idx = {
            aid: [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{aid}_afl"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{aid}_afr"),
            ]
            for aid in self.arm_ids
        }
        self.arm_site_id = {
            aid: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{aid}_ee")
            for aid in self.arm_ids
        }
        self.block_qpos_adr = {
            bid: self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{bid}_free")
            ]
            for bid in self.block_ids
        }
        self.block_dof_adr = {
            bid: self.model.jnt_dofadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{bid}_free")
            ]
            for bid in self.block_ids
        }

        self.arms: dict[str, dict[str, Any]] = {}
        self.arm_holding: dict[str, str | None] = {aid: None for aid in self.arm_ids}
        self.active_plan: dict[str, dict[str, Any] | None] = {aid: None for aid in self.arm_ids}

        # Fault engine state
        self.scheduled_faults: list[dict[str, Any]] = []
        self.fault_profile: dict[str, Any] = {"seed": 42, "probs": {}}
        self.rng = random.Random(42)

        self.reset_world(clear_faults=True)

    def _index_blueprint(self, bp: dict[str, Any]) -> None:
        self.slot_map = {}
        for slot in bp.get("slots", []):
            col = slot.get("column", "custom")
            if slot.get("xy") is not None:
                cx, cy = float(slot["xy"][0]), float(slot["xy"][1])
            elif col in self.columns_cfg:
                cx, cy = self.columns_cfg[col]["xy"]
            else:
                raise ValueError(f"Blueprint column '{col}' does not exist in {self.num_arms}-arm layout.")
            if slot.get("owner_arm") is not None:
                owner = str(slot["owner_arm"])
                if owner not in self.arms_cfg:
                    raise ValueError(f"Blueprint owner_arm '{owner}' does not exist in {self.num_arms}-arm layout.")
            elif col in self.columns_cfg:
                owner = self.columns_cfg[col]["owner"]
            else:
                owner = min(self.arms_cfg, key=lambda a: math.hypot(self.arms_cfg[a]["base_pos"][0]-cx, self.arms_cfg[a]["base_pos"][1]-cy))
            layer = int(slot["layer"])
            tz = BLOCK_HALF + (layer - 1) * BLOCK_SIZE
            enriched = {
                **slot,
                "column": col,
                "target_pos": [round(cx, 4), round(cy, 4), round(tz, 4)],
                "owner_arm": owner,
            }
            self.slot_map[slot["slot_id"]] = enriched

    def reset_world(self, clear_faults: bool = False) -> None:
        with self.lock:
            mujoco.mj_resetData(self.model, self.data)
            for aid in self.arm_ids:
                for idx, val in zip(self.arm_qpos_idx[aid], HOME_JOINTS):
                    self.data.qpos[idx] = val
                for idx, val in zip(self.arm_act_idx[aid], HOME_JOINTS):
                    self.data.ctrl[idx] = val
                for idx in self.grip_qpos_idx[aid]:
                    self.data.qpos[idx] = GRIP_OPEN
                for idx in self.grip_act_idx[aid]:
                    self.data.ctrl[idx] = GRIP_OPEN

                self.arms[aid] = {
                    "target_pose": "home",
                    "zone": "home",
                    "jammed": False,
                    "busy": False,
                    "ik_success": True,
                    "command_ok": True,
                    "last_error": "",
                    "last_fault_type": "",
                    "max_reach": DEFAULT_MAX_REACH,
                    "placement_drift": [0.0, 0.0],
                }
                self.arm_holding[aid] = None
                self.active_plan[aid] = None

            for bid, binfo in self.blocks_cfg.items():
                self._set_block_pose(bid, np.array(binfo["home_pos"], dtype=float))

            if clear_faults:
                self.scheduled_faults = []
                self.fault_profile = {"seed": 42, "probs": {}}
                self.rng = random.Random(42)

            mujoco.mj_forward(self.model, self.data)
            log_sim_event(
                "sim_reset",
                {"num_arms": self.num_arms, "blueprint": self.blueprint.get("name", "custom")},
            )

    def _set_block_pose(self, bid: str, pos: np.ndarray, zero_vel: bool = True) -> None:
        a = self.block_qpos_adr[bid]
        d = self.block_dof_adr[bid]
        self.data.qpos[a : a + 3] = pos
        self.data.qpos[a + 3 : a + 7] = [1.0, 0.0, 0.0, 0.0]
        if zero_vel:
            self.data.qvel[d : d + 6] = 0.0

    def _get_block_pos(self, bid: str) -> np.ndarray:
        a = self.block_qpos_adr[bid]
        return self.data.qpos[a : a + 3].copy()

    def _get_block_speed(self, bid: str) -> float:
        d = self.block_dof_adr[bid]
        return float(np.linalg.norm(self.data.qvel[d : d + 3]))

    def _get_arm_q(self, aid: str) -> np.ndarray:
        return np.array([self.data.qpos[i] for i in self.arm_qpos_idx[aid]], dtype=float)

    def _can_reach_xy(self, aid: str, xyz: np.ndarray) -> bool:
        bx, by, _ = self.arms_cfg[aid]["base_pos"]
        return math.hypot(float(xyz[0]) - bx, float(xyz[1]) - by) <= self.arms[aid]["max_reach"]

    def _can_pick_block(self, aid: str, bpos: np.ndarray) -> bool:
        hover_z = max(0.24, float(bpos[2]) + 0.14)
        hover = np.array([bpos[0], bpos[1], hover_z])
        pick = np.array([bpos[0], bpos[1], max(BLOCK_HALF, float(bpos[2]))])
        return self._solve_ik_top_down(aid, hover)[0] and self._solve_ik_top_down(aid, pick)[0]

    def _solve_ik_top_down(self, aid: str, target_xyz: np.ndarray) -> tuple[bool, np.ndarray]:
        """Analytical elbow-up IK for arbitrary base yaw, keeping gripper pointing straight down (-Z)."""
        bx, by, _ = self.arms_cfg[aid]["base_pos"]
        theta = self.arms_cfg[aid]["theta"]
        tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])

        if math.hypot(tx - bx, ty - by) > self.arms[aid]["max_reach"]:
            return False, HOME_JOINTS.copy()

        wx = tx - bx
        wy = ty - by
        c, s = math.cos(theta), math.sin(theta)
        dx_local = c * wx + s * wy
        dy_local = -s * wx + c * wy

        j1 = math.atan2(-dx_local, dy_local)
        r = math.hypot(dx_local, dy_local)
        wz = tz + WRIST_LEN
        dz = wz - SHOULDER_Z
        dist = math.hypot(r, dz)

        if dist > (L1 + L2 - 0.01) or dist < (abs(L1 - L2) + 0.02):
            return False, HOME_JOINTS.copy()

        cos_j3 = (dist * dist - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
        if cos_j3 < -1.0 or cos_j3 > 1.0:
            return False, HOME_JOINTS.copy()

        j3 = math.acos(cos_j3)
        phi = math.atan2(r, dz)
        beta = math.atan2(L2 * math.sin(j3), L1 + L2 * math.cos(j3))
        j2 = phi - beta
        j4 = math.pi - j2 - j3

        if not (-2.95 <= j1 <= 2.95 and -1.75 <= j2 <= 2.15 and -0.15 <= j3 <= 2.65 and -2.75 <= j4 <= 2.75):
            return False, HOME_JOINTS.copy()

        return True, np.array([j1, j2, j3, j4], dtype=float)

    def _fail_command(
        self,
        aid: str,
        action: str,
        fault_type: str,
        msg: str,
        ik_failed: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.arms[aid]["busy"] = False
        self.arms[aid]["command_ok"] = False
        self.arms[aid]["ik_success"] = not ik_failed
        self.arms[aid]["last_error"] = msg
        self.arms[aid]["last_fault_type"] = fault_type
        payload = {"arm": aid, "action": action, "fault_type": fault_type, "error": msg}
        if extra:
            payload.update(extra)
        log_sim_event(fault_type, payload)

    def _pop_matching_trigger(self, aid: str, action: str) -> dict[str, Any] | None:
        """Check deterministic scheduled faults first; otherwise sample probabilistic profile."""
        for idx, trig in enumerate(self.scheduled_faults):
            arm_ok = trig.get("arm") in (None, "*", aid)
            act_ok = trig.get("action") in (None, "*", action)
            if arm_ok and act_ok:
                return self.scheduled_faults.pop(idx)

        probs = self.fault_profile.get("probs") or {}
        if not probs:
            return None

        # Evaluate probabilistic faults in deterministic key order
        for ftype in VALID_FAULTS:
            p = float(probs.get(ftype, 0.0))
            if p <= 0.0:
                continue
            if ftype == "gripper_stall" and action != "pick":
                continue
            if ftype == "placement_drift" and action != "place":
                continue
            if ftype == "grasp_slip" and action not in ("pick", "handoff", "place"):
                continue
            if self.rng.random() < p:
                return {
                    "arm": aid,
                    "action": action,
                    "fault": ftype,
                    "progress": round(self.rng.uniform(0.35, 0.72), 2),
                    "release_on_jam": bool(self.fault_profile.get("release_on_jam", True)),
                    "source": "probabilistic",
                }
        return None

    def _apply_block_perturbation(self, block_id: str | None = None, impulse: list[float] | None = None) -> None:
        # Prefer a block sitting in the build zone or on a pad if unspecified
        candidates = [b for b in self.block_ids if b not in self.arm_holding.values()]
        if not candidates:
            return
        if block_id is None or block_id not in self.blocks_cfg:
            # Prefer non-bin blocks first so perturbations visibly affect assembly
            active_blocks = []
            for b in candidates:
                pos = self._get_block_pos(b)
                if np.linalg.norm(pos[:2] - np.array(self.blocks_cfg[b]["home_pos"][:2])) > 0.05:
                    active_blocks.append(b)
            block_id = self.rng.choice(active_blocks or candidates)

        # If currently held, release first
        for aid, held in self.arm_holding.items():
            if held == block_id:
                self.arm_holding[aid] = None

        pre_pos = np.round(self._get_block_pos(block_id), 3).tolist()
        if impulse is None:
            if math.hypot(pre_pos[0], pre_pos[1]) > 0.35:
                ang = math.atan2(-pre_pos[1], -pre_pos[0]) + self.rng.uniform(-1.2, 1.2)
            else:
                ang = self.rng.uniform(0.0, 2.0 * math.pi)
            mag = self.rng.uniform(0.45, 0.72)
            vel = [mag * math.cos(ang), mag * math.sin(ang), 0.18]
        else:
            vel = [float(impulse[0]), float(impulse[1]), float(impulse[2])]

        d = self.block_dof_adr[block_id]
        self.data.qvel[d : d + 3] = vel
        log_sim_event(
            "block_perturbation",
            {"block_id": block_id, "pre_pos": pre_pos, "impulse_vel": np.round(vel, 3).tolist()},
        )

    def _start_command(self, req: dict[str, Any]) -> None:
        aid = req["arm"]
        action = req["action"]

        if aid not in self.arms:
            return
        if self.arms[aid]["jammed"]:
            self._fail_command(aid, action, "command_rejected_jam", f"{aid} is currently jammed.")
            return

        held_block = self.arm_holding[aid]
        grip_now = GRIP_CLOSED if held_block is not None else GRIP_OPEN
        waypoints: list[dict[str, Any]] = []
        target_zone = self.arms[aid]["zone"]
        target_label = action
        target_block_id: str | None = held_block

        # Check fault trigger for this command
        trigger = self._pop_matching_trigger(aid, action)
        if trigger and trigger["fault"] == "reach_degradation":
            new_reach = float(trigger.get("max_reach", 0.70))
            self.arms[aid]["max_reach"] = new_reach
            log_sim_event("reach_degradation", {"arm": aid, "max_reach": new_reach})
            trigger = None  # Applied immediately before IK check
        elif trigger and trigger["fault"] == "placement_drift":
            offset = trigger.get("offset", [0.036, -0.032])
            self.arms[aid]["placement_drift"] = [float(offset[0]), float(offset[1])]
            log_sim_event("placement_drift", {"arm": aid, "offset": self.arms[aid]["placement_drift"]})
            trigger = None

        if action == "home":
            target_zone = "home"
            waypoints.append({"q": HOME_JOINTS.copy(), "grip": grip_now, "steps": 60, "event": None, "xyz": None})

        elif action == "retreat":
            target_zone = "retreat"
            waypoints.append({"q": RETREAT_JOINTS.copy(), "grip": grip_now, "steps": 60, "event": None, "xyz": None})

        elif action == "pick":
            bid = req.get("block_id")
            if not bid or bid not in self.blocks_cfg:
                self._fail_command(aid, action, "invalid_target", f"Unknown block_id '{bid}'.")
                return
            if held_block is not None:
                self._fail_command(aid, action, "already_holding", f"{aid} is already holding '{held_block}'.")
                return
            if bid in self.arm_holding.values():
                self._fail_command(aid, action, "block_held_by_other", f"Block '{bid}' is currently held by another arm.")
                return

            bpos = self._get_block_pos(bid)
            hover_z = max(0.24, float(bpos[2]) + 0.14)
            hover = np.array([bpos[0], bpos[1], hover_z])
            pick = np.array([bpos[0], bpos[1], max(BLOCK_HALF, float(bpos[2]))])
            lift = np.array([bpos[0], bpos[1], hover_z])

            sols = [self._solve_ik_top_down(aid, p) for p in (hover, pick, lift)]
            if not all(ok for ok, _ in sols):
                self._fail_command(
                    aid,
                    action,
                    "ik_failed",
                    f"IK FAILED: {aid} cannot reach block '{bid}' at {np.round(bpos, 3).tolist()} (max_reach={self.arms[aid]['max_reach']:.3f}m).",
                    ik_failed=True,
                    extra={"block_id": bid, "block_pos": np.round(bpos, 3).tolist()},
                )
                return

            q_hover, q_pick, q_lift = sols[0][1], sols[1][1], sols[2][1]
            target_block_id = bid
            target_label = f"pick:{bid}"
            target_zone = self._classify_xy_zone(bpos[0], bpos[1])
            waypoints = [
                {"q": q_hover, "grip": GRIP_OPEN, "steps": 50, "event": None, "xyz": hover},
                {"q": q_pick, "grip": GRIP_OPEN, "steps": 45, "event": None, "xyz": pick},
                {"q": q_pick, "grip": GRIP_CLOSED, "steps": 25, "event": "grasp", "xyz": pick},
                {"q": q_lift, "grip": GRIP_CLOSED, "steps": 50, "event": None, "xyz": lift},
            ]

        elif action in ("handoff", "place"):
            if held_block is None:
                self._fail_command(aid, action, "empty_hand", f"{aid} cannot '{action}' without holding a block.")
                return

            if action == "handoff":
                pid = req.get("pad_id")
                if not pid or pid not in self.pads_cfg:
                    self._fail_command(aid, action, "invalid_target", f"Unknown pad_id '{pid}'.")
                    return
                px, py, _ = self.pads_cfg[pid]["pos"]
                tz = BLOCK_HALF
                target_zone = pid
                target_label = f"handoff:{pid}"
            else:
                sid = req.get("slot_id")
                if not sid or sid not in self.slot_map:
                    self._fail_command(aid, action, "invalid_target", f"Unknown slot_id '{sid}'.")
                    return
                sx, sy, tz = self.slot_map[sid]["target_pos"]
                drift = self.arms[aid]["placement_drift"]
                px, py = sx + drift[0], sy + drift[1]
                target_zone = "build_zone"
                target_label = f"place:{sid}"

            hover_z = max(0.24, tz + 0.14)
            above = np.array([px, py, hover_z])
            lower = np.array([px, py, tz + 0.002])
            retract = np.array([px, py, hover_z])

            sols = [self._solve_ik_top_down(aid, p) for p in (above, lower, retract)]
            if not all(ok for ok, _ in sols):
                self._fail_command(
                    aid,
                    action,
                    "ik_failed",
                    f"IK FAILED: {aid} cannot reach target '{target_label}' at [{px:.3f}, {py:.3f}, {tz:.3f}] (max_reach={self.arms[aid]['max_reach']:.3f}m).",
                    ik_failed=True,
                )
                return

            q_above, q_lower, q_retract = sols[0][1], sols[1][1], sols[2][1]
            waypoints = [
                {"q": q_above, "grip": GRIP_CLOSED, "steps": 55, "event": None, "xyz": above},
                {"q": q_lower, "grip": GRIP_CLOSED, "steps": 45, "event": None, "xyz": lower},
                {"q": q_lower, "grip": GRIP_OPEN, "steps": 25, "event": "release", "xyz": lower},
                {"q": q_retract, "grip": GRIP_OPEN, "steps": 40, "event": None, "xyz": retract},
                {"q": RETREAT_JOINTS.copy(), "grip": GRIP_OPEN, "steps": 50, "event": None, "xyz": None},
            ]
        else:
            self._fail_command(aid, action, "invalid_action", f"Unknown action '{action}'.")
            return

        total_steps = sum(w["steps"] for w in waypoints)
        self.arms[aid]["busy"] = True
        self.arms[aid]["ik_success"] = True
        self.arms[aid]["command_ok"] = True
        self.arms[aid]["last_error"] = ""
        self.arms[aid]["last_fault_type"] = ""
        self.arms[aid]["zone"] = target_zone
        self.active_plan[aid] = {
            "action": action,
            "label": target_label,
            "target_zone": target_zone,
            "block_id": target_block_id,
            "waypoints": waypoints,
            "wp_idx": 0,
            "step": 0,
            "elapsed_steps": 0,
            "total_steps": max(1, total_steps),
            "settle_steps": 0,
            "start_q": self._get_arm_q(aid),
            "trigger": trigger,
            "trigger_fired": False,
        }

    def _classify_xy_zone(self, x: float, y: float) -> str:
        if abs(x) <= 0.18 and abs(y) <= 0.18:
            return "build_zone"
        for pid, pinfo in self.pads_cfg.items():
            px, py, _ = pinfo["pos"]
            if math.hypot(x - px, y - py) <= 0.10:
                return pid
        for binfo in self.blocks_cfg.values():
            hx, hy, _ = binfo["home_pos"]
            if math.hypot(x - hx, y - hy) <= 0.14:
                return "bin"
        return "workspace"

    def _freeze_arm_on_jam(self, aid: str, plan: dict[str, Any], release_on_jam: bool) -> None:
        q_now = self._get_arm_q(aid)
        for idx, val in zip(self.arm_act_idx[aid], q_now):
            self.data.ctrl[idx] = val

        dropped_block = None
        if release_on_jam and self.arm_holding[aid] is not None:
            dropped_block = self.arm_holding[aid]
            self.arm_holding[aid] = None
            for idx in self.grip_act_idx[aid]:
                self.data.ctrl[idx] = GRIP_OPEN

        self.arms[aid]["jammed"] = True
        self._fail_command(
            aid,
            plan["action"],
            "jammed_mid_motion",
            f"{aid} jammed mid-motion during '{plan['label']}' (release_on_jam={release_on_jam}, dropped={dropped_block}).",
            extra={"dropped_block": dropped_block, "release_on_jam": release_on_jam},
        )
        self.active_plan[aid] = None

    def step_once(self) -> None:
        while not self.cmd_queue.empty():
            req = self.cmd_queue.get_nowait()
            kind = req["kind"]
            if kind == "reset":
                self.reset_world(clear_faults=bool(req.get("clear_faults", False)))
                if "done" in req: req["done"].set()
            elif kind == "blueprint":
                with self.lock:
                    self.blueprint = req["blueprint"]
                    self._index_blueprint(self.blueprint)
                self.reset_world(clear_faults=False)
                if "done" in req: req["done"].set()
            elif kind == "fault":
                self._handle_immediate_fault(req)
            elif kind == "fault_schedule":
                with self.lock:
                    if req.get("clear"):
                        self.scheduled_faults.clear()
                        log_sim_event("fault_schedule_cleared", {})
                    else:
                        self.scheduled_faults.append(req["trigger"])
                        log_sim_event("fault_scheduled", req["trigger"])
            elif kind == "fault_profile":
                with self.lock:
                    seed = int(req.get("seed", 42))
                    self.fault_profile = {
                        "seed": seed,
                        "probs": dict(req.get("probs", {})),
                        "release_on_jam": bool(req.get("release_on_jam", True)),
                    }
                    self.rng = random.Random(seed)
                    log_sim_event("fault_profile_set", self.fault_profile)
            elif kind == "command":
                with self.lock:
                    self._start_command(req)

        with self.lock:
            for aid in self.arm_ids:
                plan = self.active_plan[aid]
                if plan is None:
                    continue

                # Handle external jam injected mid-motion
                if self.arms[aid]["jammed"]:
                    self._freeze_arm_on_jam(aid, plan, release_on_jam=True)
                    continue

                # Evaluate mid-motion scheduled/probabilistic trigger
                trig = plan["trigger"]
                progress = plan["elapsed_steps"] / plan["total_steps"]
                if trig and not plan["trigger_fired"] and progress >= float(trig.get("progress", 0.5)):
                    ftype = trig["fault"]
                    if ftype == "mid_motion_jam":
                        plan["trigger_fired"] = True
                        self._freeze_arm_on_jam(aid, plan, release_on_jam=bool(trig.get("release_on_jam", True)))
                        continue
                    elif ftype == "grasp_slip" and self.arm_holding[aid] is not None:
                        plan["trigger_fired"] = True
                        slipped = self.arm_holding[aid]
                        self.arm_holding[aid] = None
                        for idx in self.grip_act_idx[aid]:
                            self.data.ctrl[idx] = GRIP_OPEN
                        self._fail_command(
                            aid,
                            plan["action"],
                            "grasp_slip",
                            f"GRASP SLIP: {aid} dropped block '{slipped}' mid-motion during '{plan['label']}'.",
                            extra={"block_id": slipped},
                        )
                        self.active_plan[aid] = None
                        continue
                    elif ftype == "block_perturbation":
                        plan["trigger_fired"] = True
                        self._apply_block_perturbation(trig.get("block_id"), trig.get("impulse"))

                wp = plan["waypoints"][plan["wp_idx"]]
                plan["step"] += 1
                plan["elapsed_steps"] += 1
                alpha = min(1.0, plan["step"] / wp["steps"])
                s = alpha * alpha * (3.0 - 2.0 * alpha)
                q_cmd = (1.0 - s) * plan["start_q"] + s * wp["q"]

                for idx, val in zip(self.arm_act_idx[aid], q_cmd):
                    self.data.ctrl[idx] = val
                for idx in self.grip_act_idx[aid]:
                    self.data.ctrl[idx] = wp["grip"]

                if alpha >= 1.0:
                    plan["settle_steps"] += 1
                    q_err = float(np.max(np.abs(self._get_arm_q(aid) - wp["q"])))
                    if q_err > 0.010 and plan["settle_steps"] < 120:
                        continue

                    ee_pos = self.data.site_xpos[self.arm_site_id[aid]].copy()
                    if wp["event"] == "grasp":
                        bid = plan["block_id"]
                        # Check gripper_stall fault
                        if trig and trig["fault"] == "gripper_stall" and not plan["trigger_fired"]:
                            plan["trigger_fired"] = True
                            for idx in self.grip_act_idx[aid]:
                                self.data.ctrl[idx] = GRIP_OPEN
                            self._fail_command(
                                aid,
                                plan["action"],
                                "gripper_stall",
                                f"GRIPPER STALL: {aid} fingers stalled closing on '{bid}' (transient fault).",
                                extra={"block_id": bid},
                            )
                            self.active_plan[aid] = None
                            continue

                        bpos = self._get_block_pos(bid)
                        if np.linalg.norm(ee_pos - bpos) < 0.065:
                            self.arm_holding[aid] = bid
                        else:
                            self._fail_command(
                                aid,
                                plan["action"],
                                "grasp_missed",
                                f"GRASP MISSED: {aid} EE at {np.round(ee_pos, 3).tolist()} missed '{bid}' at {np.round(bpos, 3).tolist()}.",
                                extra={"block_id": bid},
                            )
                            self.active_plan[aid] = None
                            continue

                    elif wp["event"] == "release" and self.arm_holding[aid] is not None:
                        self.arm_holding[aid] = None

                    plan["wp_idx"] += 1
                    if plan["wp_idx"] < len(plan["waypoints"]):
                        plan["step"] = 0
                        plan["settle_steps"] = 0
                        plan["start_q"] = self._get_arm_q(aid)
                    else:
                        final_xyz = wp["xyz"]
                        if final_xyz is not None and np.linalg.norm(ee_pos - final_xyz) > 0.065:
                            self._fail_command(
                                aid,
                                plan["action"],
                                "motion_blocked",
                                f"{aid} blocked during '{plan['label']}' (EE error={np.linalg.norm(ee_pos - final_xyz):.3f}m).",
                            )
                        else:
                            self.arms[aid]["target_pose"] = plan["label"]
                            if plan["action"] in ("handoff", "place"):
                                self.arms[aid]["zone"] = "retreat"
                            self.arms[aid]["busy"] = False
                            self.arms[aid]["command_ok"] = True
                            log_sim_event("command_completed", {"arm": aid, "action": plan["label"]})
                        self.active_plan[aid] = None

            # Rigidly carry held blocks between closed fingertips
            for aid, bid in self.arm_holding.items():
                if bid is not None:
                    ee_pos = self.data.site_xpos[self.arm_site_id[aid]].copy()
                    self._set_block_pose(bid, ee_pos)

            mujoco.mj_step(self.model, self.data)

        if self.step_delay > 0:
            time.sleep(self.step_delay)
        elif all(p is None for p in self.active_plan.values()):
            time.sleep(0.002)

    def _handle_immediate_fault(self, req: dict[str, Any]) -> None:
        ftype = req.get("type", "")
        with self.lock:
            if ftype == "jam_arm":
                aid = req["arm"]
                if aid in self.arms:
                    release = bool(req.get("release_on_jam", True))
                    if self.active_plan[aid] is not None:
                        self._freeze_arm_on_jam(aid, self.active_plan[aid], release_on_jam=release)
                    else:
                        self.arms[aid]["jammed"] = True
                        if release and self.arm_holding[aid] is not None:
                            self.arm_holding[aid] = None
                    log_sim_event("fault_injected", {"type": "jam_arm", "arm": aid, "release_on_jam": release})
            elif ftype == "unjam_arm":
                aid = req["arm"]
                if aid in self.arms:
                    self.arms[aid]["jammed"] = False
                    self.arms[aid]["last_error"] = ""
                    self.arms[aid]["last_fault_type"] = ""
                    log_sim_event("fault_injected", {"type": "unjam_arm", "arm": aid})
            elif ftype == "grasp_slip":
                aid = req["arm"]
                if aid in self.arms and self.arm_holding[aid] is not None:
                    slipped = self.arm_holding[aid]
                    self.arm_holding[aid] = None
                    log_sim_event("fault_injected", {"type": "grasp_slip", "arm": aid, "block_id": slipped})
            elif ftype == "block_perturbation":
                self._apply_block_perturbation(req.get("block_id"), req.get("impulse"))
            elif ftype == "reach_degradation":
                aid = req["arm"]
                if aid in self.arms:
                    val = float(req.get("max_reach", 0.70))
                    self.arms[aid]["max_reach"] = val
                    log_sim_event("fault_injected", {"type": "reach_degradation", "arm": aid, "max_reach": val})
            elif ftype == "placement_drift":
                aid = req["arm"]
                if aid in self.arms:
                    off = req.get("offset", [0.036, -0.032])
                    self.arms[aid]["placement_drift"] = [float(off[0]), float(off[1])]
                    log_sim_event("fault_injected", {"type": "placement_drift", "arm": aid, "offset": off})
            elif ftype == "shift_block":
                bid = req["block_id"]
                if bid in self.blocks_cfg:
                    for aid, held in self.arm_holding.items():
                        if held == bid:
                            self.arm_holding[aid] = None
                    self._set_block_pose(bid, np.array(req["position"], dtype=float))
                    mujoco.mj_forward(self.model, self.data)
                    log_sim_event("fault_injected", {"type": "shift_block", "block_id": bid, "position": req["position"]})

    def get_state_snapshot(self) -> dict[str, Any]:
        with self.lock:
            held_lookup = {bid: aid for aid, bid in self.arm_holding.items() if bid is not None}

            # Evaluate blueprint slots against live block poses
            slot_results: dict[str, dict[str, Any]] = {}
            claimed_blocks: dict[str, str] = {}
            for sid, sinfo in self.slot_map.items():
                tx, ty, tz = sinfo["target_pos"]
                best_bid = None
                best_xy = 999.0
                for bid in self.block_ids:
                    if bid in held_lookup or bid in claimed_blocks:
                        continue
                    pos = self._get_block_pos(bid)
                    xy_err = math.hypot(pos[0] - tx, pos[1] - ty)
                    z_err = abs(pos[2] - tz)
                    if xy_err < 0.016 and z_err < 0.020 and self._get_block_speed(bid) < 0.08:
                        if xy_err < best_xy:
                            best_xy = xy_err
                            best_bid = bid

                if best_bid is not None:
                    claimed_blocks[best_bid] = sid
                    matches_color = self.blocks_cfg[best_bid]["color"] == sinfo["color"]
                    status = "verified" if matches_color else "wrong_color"
                    err_mm = round(best_xy * 1000.0, 1)
                else:
                    status = "empty"
                    err_mm = None

                slot_results[sid] = {
                    "slot_id": sid,
                    "column": sinfo["column"],
                    "layer": sinfo["layer"],
                    "color": sinfo["color"],
                    "depends_on": sinfo.get("depends_on"),
                    "owner_arm": sinfo["owner_arm"],
                    "target_pos": sinfo["target_pos"],
                    "status": status,
                    "occupant_block": best_bid,
                    "xy_error_mm": err_mm,
                }

            for sid, res in slot_results.items():
                dep = res["depends_on"]
                deps = [dep] if isinstance(dep, str) else (list(dep) if isinstance(dep, list) else [])
                res["unlocked"] = all(d in slot_results and slot_results[d]["status"] == "verified" for d in deps)

            # Pad occupancy
            pads_out: dict[str, Any] = {}
            pad_blocks_lookup: dict[str, str] = {}
            for pid, pinfo in self.pads_cfg.items():
                px, py, _ = pinfo["pos"]
                occ = []
                for bid in self.block_ids:
                    if bid in held_lookup:
                        continue
                    pos = self._get_block_pos(bid)
                    if math.hypot(pos[0] - px, pos[1] - py) < 0.08 and pos[2] < 0.06:
                        occ.append(bid)
                        pad_blocks_lookup[bid] = pid
                pads_out[pid] = {
                    "pos": pinfo["pos"],
                    "arms": pinfo["arms"],
                    "occupant_blocks": occ,
                }

            # Live block telemetry
            blocks_out: dict[str, Any] = {}
            for bid, binfo in self.blocks_cfg.items():
                pos = self._get_block_pos(bid)
                if bid in held_lookup:
                    zone = f"held:{held_lookup[bid]}"
                elif bid in claimed_blocks:
                    zone = f"slot:{claimed_blocks[bid]}"
                elif bid in pad_blocks_lookup:
                    zone = pad_blocks_lookup[bid]
                elif math.hypot(pos[0] - binfo["home_pos"][0], pos[1] - binfo["home_pos"][1]) < 0.06:
                    zone = f"bin:{binfo['home_arm']}"
                else:
                    zone = "table_loose"

                blocks_out[bid] = {
                    "color": binfo["color"],
                    "pos": np.round(pos, 3).tolist(),
                    "held_by": held_lookup.get(bid),
                    "zone": zone,
                    "reachable_by": [aid for aid in self.arm_ids if self._can_pick_block(aid, pos)],
                }

            arms_out = {
                aid: {
                    "color": self.arms_cfg[aid]["color"],
                    "base_pos": self.arms_cfg[aid]["base_pos"],
                    "owned_column": self.arms_cfg[aid]["owned_column"],
                    "reachable_pads": self.arms_cfg[aid]["reachable_pads"],
                    "target_pose": self.arms[aid]["target_pose"],
                    "zone": self.arms[aid]["zone"],
                    "jammed": self.arms[aid]["jammed"],
                    "busy": self.arms[aid]["busy"],
                    "holding": self.arm_holding[aid],
                    "ik_success": self.arms[aid]["ik_success"],
                    "command_ok": self.arms[aid]["command_ok"],
                    "last_error": self.arms[aid]["last_error"],
                    "last_fault_type": self.arms[aid]["last_fault_type"],
                    "max_reach": self.arms[aid]["max_reach"],
                    "placement_drift": self.arms[aid]["placement_drift"],
                }
                for aid in self.arm_ids
            }

            bp_list = list(slot_results.values())
            return {
                "backend": "MuJoCo-Assembly",
                "num_arms": self.num_arms,
                "sim_time": round(float(self.data.time), 3),
                "blueprint_name": self.blueprint.get("name", "custom"),
                "blueprint_complete": bool(bp_list) and all(s["status"] == "verified" for s in bp_list),
                "arms": arms_out,
                "pads": pads_out,
                "blocks": blocks_out,
                "blueprint": bp_list,
                "pending_faults": len(self.scheduled_faults),
                "fault_profile": self.fault_profile,
            }


def make_handler(workcell: AssemblyWorkcell):
    class SimHTTPHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/state":
                self._send_json(workcell.get_state_snapshot())
            else:
                self._send_json({"error": "Not found"}, 404)

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, 400)
                return

            if self.path == "/command":
                aid = data.get("arm")
                action = data.get("action")
                if aid not in workcell.arms or not action:
                    self._send_json({"error": f"Invalid arm '{aid}' or missing action."}, 400)
                    return
                with workcell.lock:
                    workcell.arms[aid]["busy"] = True
                workcell.cmd_queue.put({"kind": "command", **data})
                self._send_json({"status": "queued", "arm": aid, "action": action})

            elif self.path == "/fault":
                if "type" not in data:
                    self._send_json({"error": "Missing fault 'type'."}, 400)
                    return
                workcell.cmd_queue.put({"kind": "fault", **data})
                self._send_json({"status": "queued"})

            elif self.path == "/fault_schedule":
                if data.get("clear"):
                    workcell.cmd_queue.put({"kind": "fault_schedule", "clear": True})
                    self._send_json({"status": "cleared"})
                    return
                if data.get("fault") not in VALID_FAULTS:
                    self._send_json({"error": f"Fault must be one of {VALID_FAULTS}."}, 400)
                    return
                workcell.cmd_queue.put({"kind": "fault_schedule", "trigger": data})
                self._send_json({"status": "scheduled", "trigger": data})

            elif self.path == "/fault_profile":
                workcell.cmd_queue.put({"kind": "fault_profile", **data})
                self._send_json({"status": "profile_updated"})

            elif self.path == "/blueprint":
                try:
                    if "blueprint" in data:
                        bp = data["blueprint"]
                    elif "path" in data:
                        p = Path(data["path"])
                        if not p.is_absolute():
                            p = BASE_DIR / p
                        bp = json.loads(p.read_text(encoding="utf-8"))
                    else:
                        self._send_json({"error": "Provide 'blueprint' dict or 'path'."}, 400)
                        return
                    # Validate columns before queueing
                    for slot in bp.get("slots", []):
                        if slot.get("xy") is None and slot.get("column") not in workcell.columns_cfg:
                            raise ValueError(f"Unknown column '{slot.get('column')}'")
                        if slot.get("owner_arm") is not None and slot["owner_arm"] not in workcell.arms_cfg:
                            raise ValueError(f"Unknown owner_arm '{slot['owner_arm']}'")
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                    return
                done = threading.Event()
                workcell.cmd_queue.put({"kind": "blueprint", "blueprint": bp, "done": done})
                done.wait(timeout=2.0)
                self._send_json({"status": "loaded", "name": bp.get("name", "custom")})

            elif self.path == "/reset":
                done = threading.Event()
                workcell.cmd_queue.put({"kind": "reset", "clear_faults": bool(data.get("clear_faults", False)), "done": done})
                done.wait(timeout=2.0)
                self._send_json({"status": "queued"})

            else:
                self._send_json({"error": "Not found"}, 404)

    return SimHTTPHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Arm Block Assembly MuJoCo REST Server.")
    parser.add_argument("--arms", type=int, default=4, choices=(2, 3, 4, 6), help="Number of robot arms (default: 4).")
    parser.add_argument("--blocks-per-arm", type=int, default=BLOCKS_PER_ARM, choices=(3, 4, 5, 6), help="Supply blocks per arm/color (default: 3).")
    parser.add_argument("--blueprint", type=str, default="", help="Path to blueprint JSON (e.g. blueprints/tower8.json).")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--viewer", action="store_true", help="Open interactive 3D MuJoCo viewer.")
    args = parser.parse_args()

    bp = None
    if args.blueprint:
        bp_path = Path(args.blueprint)
        if not bp_path.is_absolute():
            bp_path = BASE_DIR / bp_path
        bp = json.loads(bp_path.read_text(encoding="utf-8"))

    workcell = AssemblyWorkcell(
        num_arms=args.arms,
        blueprint=bp,
        step_delay=0.005 if args.viewer else 0.0,
        blocks_per_arm=args.blocks_per_arm,
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(workcell))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(
        f"[MUJOCO ASSEMBLY] {args.arms}-arm server on http://127.0.0.1:{args.port} "
        f"(blueprint={workcell.blueprint.get('name')}, blocks/arm={args.blocks_per_arm}, viewer={args.viewer})"
    )

    if args.viewer:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(workcell.model, workcell.data) as viewer:
            while viewer.is_running():
                workcell.step_once()
                viewer.sync()
    else:
        try:
            while True:
                workcell.step_once()
        except KeyboardInterrupt:
            print("\n[MUJOCO ASSEMBLY] Shutting down.")


if __name__ == "__main__":
    main()