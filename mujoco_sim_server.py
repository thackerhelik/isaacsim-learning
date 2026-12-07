import argparse
import json
import math
import queue
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SIM_LOG = BASE_DIR / "demo_logs.jsonl"

# Workcell geometry matching Isaac Sim setup
ARM_BASES = {
    "arm_a": np.array([0.0, -0.65, 0.0], dtype=float),
    "arm_b": np.array([0.0, 0.65, 0.0], dtype=float),
}
SHOULDER_Z = 0.34
L1 = 0.44  # Upper arm length (m)
L2 = 0.42  # Forearm length (m)
WRIST_LEN = 0.10  # Wrist pivot to fingertip grasp center (m)
MAX_REACH_M = 0.855

CUBE_HOME = np.array([0.0, 0.0, 0.025], dtype=float)
DROP_XY = {
    "place_center": (0.0, 0.0),
    "place_arm_a_side": (0.0, -0.35),
    "place_arm_b_side": (0.0, 0.35),
}

# Upright, elbow-up, gripper-down poses (j4 = pi - j2 - j3)
# HOME: ee at |y| = 0.37m, z = 0.75m (74cm clearance between arms)
HOME_JOINTS = np.array([0.0, -0.25, 1.55, math.pi - (-0.25 + 1.55)], dtype=float)
# RETREAT: ee tucked over own base at |y| = 0.51m, z = 0.78m
RETREAT_JOINTS = np.array([0.0, -0.55, 1.65, math.pi - (-0.55 + 1.65)], dtype=float)
GRIP_OPEN = 0.044
GRIP_CLOSED = 0.032

WORKCELL_XML = """
<mujoco model="dual_franka_workcell">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.3 0.3 0.3"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.11 0.15 0.21" rgb2="0.16 0.21 0.29" width="512" height="512"/>
    <material name="grid_mat" texture="grid" texrepeat="8 8" reflectance="0.08"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.6" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>
    <geom name="floor" type="plane" size="2.2 2.2 0.1" material="grid_mat" friction="1.2 0.05 0.01"/>

    <!-- Subtle drop-zone markers (visual only) -->
    <geom name="zone_center" type="cylinder" pos="0 0 0.001" size="0.08 0.001" rgba="0.3 0.8 0.9 0.25" contype="0" conaffinity="0"/>
    <geom name="zone_a" type="cylinder" pos="0 -0.35 0.001" size="0.08 0.001" rgba="0.25 0.60 0.95 0.25" contype="0" conaffinity="0"/>
    <geom name="zone_b" type="cylinder" pos="0 0.35 0.001" size="0.08 0.001" rgba="0.95 0.65 0.20 0.25" contype="0" conaffinity="0"/>

    <!-- Dynamic 5cm Cube -->
    <body name="cube" pos="0 0 0.025">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.025 0.025 0.025" mass="0.15"
            rgba="0.95 0.30 0.20 1" friction="1.4 0.05 0.01"/>
    </body>

    <!-- Arm A (Base at y = -0.65, upright +Z zero-pose, +j2 pitches toward +Y) -->
    <body name="arm_a_base" pos="0 -0.65 0">
      <geom type="cylinder" size="0.075 0.07" pos="0 0 0.07" rgba="0.82 0.86 0.90 1"/>
      <body name="arm_a_shoulder" pos="0 0 0.14" gravcomp="1">
        <joint name="arm_a_j1" type="hinge" axis="0 0 1" range="-3.0 3.0" damping="6"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.20" size="0.048" rgba="0.90 0.92 0.95 1"/>
        <body name="arm_a_upper" pos="0 0 0.20" gravcomp="1">
          <joint name="arm_a_j2" type="hinge" axis="-1 0 0" range="-1.8 2.2" damping="6"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.44" size="0.040" rgba="0.22 0.58 0.95 1"/>
          <body name="arm_a_forearm" pos="0 0 0.44" gravcomp="1">
            <joint name="arm_a_j3" type="hinge" axis="-1 0 0" range="-0.2 2.7" damping="5"/>
            <geom type="capsule" fromto="0 0 0 0 0 0.42" size="0.034" rgba="0.90 0.92 0.95 1"/>
            <body name="arm_a_wrist" pos="0 0 0.42" gravcomp="1">
              <joint name="arm_a_j4" type="hinge" axis="-1 0 0" range="-2.8 2.8" damping="3"/>
              <geom type="box" pos="0 0 0.035" size="0.052 0.022 0.020" rgba="0.25 0.30 0.38 1"/>
              <body name="arm_a_fl_body" pos="0 0 0.055" gravcomp="1">
                <joint name="arm_a_fl" type="slide" axis="1 0 0" range="0.020 0.048" damping="2"/>
                <geom type="box" pos="0 0 0.035" size="0.007 0.012 0.035" rgba="0.75 0.80 0.86 1" contype="0" conaffinity="0"/>
              </body>
              <body name="arm_a_fr_body" pos="0 0 0.055" gravcomp="1">
                <joint name="arm_a_fr" type="slide" axis="-1 0 0" range="0.020 0.048" damping="2"/>
                <geom type="box" pos="0 0 0.035" size="0.007 0.012 0.035" rgba="0.75 0.80 0.86 1" contype="0" conaffinity="0"/>
              </body>
              <site name="arm_a_ee" pos="0 0 0.10" size="0.012" rgba="0.20 0.90 0.50 0.8"/>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Arm B (Base at y = +0.65, rotated 180 deg around Z to face -Y) -->
    <body name="arm_b_base" pos="0 0.65 0" quat="0 0 0 1">
      <geom type="cylinder" size="0.075 0.07" pos="0 0 0.07" rgba="0.82 0.86 0.90 1"/>
      <body name="arm_b_shoulder" pos="0 0 0.14" gravcomp="1">
        <joint name="arm_b_j1" type="hinge" axis="0 0 1" range="-3.0 3.0" damping="6"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.20" size="0.048" rgba="0.90 0.92 0.95 1"/>
        <body name="arm_b_upper" pos="0 0 0.20" gravcomp="1">
          <joint name="arm_b_j2" type="hinge" axis="-1 0 0" range="-1.8 2.2" damping="6"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.44" size="0.040" rgba="0.95 0.62 0.18 1"/>
          <body name="arm_b_forearm" pos="0 0 0.44" gravcomp="1">
            <joint name="arm_b_j3" type="hinge" axis="-1 0 0" range="-0.2 2.7" damping="5"/>
            <geom type="capsule" fromto="0 0 0 0 0 0.42" size="0.034" rgba="0.90 0.92 0.95 1"/>
            <body name="arm_b_wrist" pos="0 0 0.42" gravcomp="1">
              <joint name="arm_b_j4" type="hinge" axis="-1 0 0" range="-2.8 2.8" damping="3"/>
              <geom type="box" pos="0 0 0.035" size="0.052 0.022 0.020" rgba="0.25 0.30 0.38 1"/>
              <body name="arm_b_fl_body" pos="0 0 0.055" gravcomp="1">
                <joint name="arm_b_fl" type="slide" axis="1 0 0" range="0.020 0.048" damping="2"/>
                <geom type="box" pos="0 0 0.035" size="0.007 0.012 0.035" rgba="0.75 0.80 0.86 1" contype="0" conaffinity="0"/>
              </body>
              <body name="arm_b_fr_body" pos="0 0 0.055" gravcomp="1">
                <joint name="arm_b_fr" type="slide" axis="-1 0 0" range="0.020 0.048" damping="2"/>
                <geom type="box" pos="0 0 0.035" size="0.007 0.012 0.035" rgba="0.75 0.80 0.86 1" contype="0" conaffinity="0"/>
              </body>
              <site name="arm_b_ee" pos="0 0 0.10" size="0.012" rgba="0.95 0.80 0.20 0.8"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="arm_a_a1" joint="arm_a_j1" kp="600" kv="50"/>
    <position name="arm_a_a2" joint="arm_a_j2" kp="650" kv="55"/>
    <position name="arm_a_a3" joint="arm_a_j3" kp="600" kv="50"/>
    <position name="arm_a_a4" joint="arm_a_j4" kp="300" kv="25"/>
    <position name="arm_a_afl" joint="arm_a_fl" kp="150" kv="12"/>
    <position name="arm_a_afr" joint="arm_a_fr" kp="150" kv="12"/>

    <position name="arm_b_a1" joint="arm_b_j1" kp="600" kv="50"/>
    <position name="arm_b_a2" joint="arm_b_j2" kp="650" kv="55"/>
    <position name="arm_b_a3" joint="arm_b_j3" kp="600" kv="50"/>
    <position name="arm_b_a4" joint="arm_b_j4" kp="300" kv="25"/>
    <position name="arm_b_afl" joint="arm_b_fl" kp="150" kv="12"/>
    <position name="arm_b_afr" joint="arm_b_fr" kp="150" kv="12"/>
  </actuator>
</mujoco>
"""


def log_sim_event(event: str, details: dict[str, Any]) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "details": details,
    }
    with SIM_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


class MuJoCoWorkcell:
    def __init__(self, step_delay: float = 0.0) -> None:
        self.model = mujoco.MjModel.from_xml_string(WORKCELL_XML)
        self.data = mujoco.MjData(self.model)
        self.step_delay = step_delay

        self.lock = threading.Lock()
        self.cmd_queue: queue.Queue[dict[str, Any]] = queue.Queue()

        self.arm_qpos_idx = {
            arm_id: [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{arm_id}_j{i}")
                ]
                for i in range(1, 5)
            ]
            for arm_id in ("arm_a", "arm_b")
        }
        self.grip_qpos_idx = {
            arm_id: [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{arm_id}_fl")
                ],
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{arm_id}_fr")
                ],
            ]
            for arm_id in ("arm_a", "arm_b")
        }
        self.arm_act_idx = {
            arm_id: [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{arm_id}_a{i}")
                for i in range(1, 5)
            ]
            for arm_id in ("arm_a", "arm_b")
        }
        self.grip_act_idx = {
            arm_id: [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{arm_id}_afl"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{arm_id}_afr"),
            ]
            for arm_id in ("arm_a", "arm_b")
        }
        self.arm_site_id = {
            arm_id: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{arm_id}_ee")
            for arm_id in ("arm_a", "arm_b")
        }
        self.cube_qpos_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        ]
        self.cube_dof_adr = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        ]

        self.arms: dict[str, dict[str, Any]] = {}
        self.held_by: str | None = None
        self.active_plan: dict[str, dict[str, Any] | None] = {"arm_a": None, "arm_b": None}
        self.reset_world()

    def reset_world(self) -> None:
        with self.lock:
            mujoco.mj_resetData(self.model, self.data)
            for arm_id in ("arm_a", "arm_b"):
                for idx, val in zip(self.arm_qpos_idx[arm_id], HOME_JOINTS):
                    self.data.qpos[idx] = val
                for idx, val in zip(self.arm_act_idx[arm_id], HOME_JOINTS):
                    self.data.ctrl[idx] = val
                for idx in self.grip_qpos_idx[arm_id]:
                    self.data.qpos[idx] = GRIP_OPEN
                for idx in self.grip_act_idx[arm_id]:
                    self.data.ctrl[idx] = GRIP_OPEN

                self.arms[arm_id] = {
                    "target_pose": "home",
                    "jammed": False,
                    "busy": False,
                    "ik_success": True,
                    "last_error": "",
                }
                self.active_plan[arm_id] = None

            self._set_cube_pose(CUBE_HOME)
            self.held_by = None
            mujoco.mj_forward(self.model, self.data)
            log_sim_event("sim_reset", {"cube_position": CUBE_HOME.tolist()})

    def _set_cube_pose(self, pos: np.ndarray) -> None:
        a = self.cube_qpos_adr
        d = self.cube_dof_adr
        self.data.qpos[a : a + 3] = pos
        self.data.qpos[a + 3 : a + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[d : d + 6] = 0.0

    def _get_cube_pos(self) -> np.ndarray:
        a = self.cube_qpos_adr
        return self.data.qpos[a : a + 3].copy()

    def _get_arm_q(self, arm_id: str) -> np.ndarray:
        return np.array([self.data.qpos[i] for i in self.arm_qpos_idx[arm_id]], dtype=float)

    def _solve_ik_top_down(self, arm_id: str, target_xyz: np.ndarray) -> tuple[bool, np.ndarray]:
        """Analytical elbow-up IK keeping the gripper pointing straight down (-Z)."""
        base = ARM_BASES[arm_id]
        tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])

        # Enforce Franka Panda horizontal reach envelope (0.855m)
        if math.hypot(tx - base[0], ty - base[1]) > MAX_REACH_M:
            return False, HOME_JOINTS.copy()

        # Wrist center lies WRIST_LEN directly above the fingertip target
        wz = tz + WRIST_LEN
        if arm_id == "arm_a":
            dx_local = tx - base[0]
            dy_local = ty - base[1]
        else:
            # Arm B base is rotated 180 deg around Z
            dx_local = -(tx - base[0])
            dy_local = -(ty - base[1])

        j1 = math.atan2(-dx_local, dy_local)
        r = math.hypot(dx_local, dy_local)
        dz = wz - SHOULDER_Z
        dist = math.hypot(r, dz)

        if dist > (L1 + L2 - 0.01) or dist < (abs(L1 - L2) + 0.02):
            return False, HOME_JOINTS.copy()

        cos_j3 = (dist * dist - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
        if cos_j3 < -1.0 or cos_j3 > 1.0:
            return False, HOME_JOINTS.copy()

        j3 = math.acos(cos_j3)  # Positive = elbow-up bend
        phi = math.atan2(r, dz)
        beta = math.atan2(L2 * math.sin(j3), L1 + L2 * math.cos(j3))
        j2 = phi - beta
        j4 = math.pi - j2 - j3  # Point gripper straight down (-Z)

        if not (-2.95 <= j1 <= 2.95 and -1.75 <= j2 <= 2.15 and -0.15 <= j3 <= 2.65 and -2.75 <= j4 <= 2.75):
            return False, HOME_JOINTS.copy()

        return True, np.array([j1, j2, j3, j4], dtype=float)

    def _fail_command(self, arm_id: str, pose: str, event: str, msg: str, extra: dict[str, Any] | None = None) -> None:
        self.arms[arm_id]["busy"] = False
        self.arms[arm_id]["ik_success"] = False
        self.arms[arm_id]["last_error"] = msg
        payload = {"arm": arm_id, "pose": pose, "error": msg}
        if extra:
            payload.update(extra)
        log_sim_event(event, payload)

    def _start_command(self, arm_id: str, pose: str) -> None:
        if self.arms[arm_id]["jammed"]:
            self._fail_command(arm_id, pose, "command_rejected_jam", f"{arm_id} is jammed.")
            return

        cube_pos = self._get_cube_pos()
        grip_now = GRIP_CLOSED if self.held_by == arm_id else GRIP_OPEN
        waypoints: list[dict[str, Any]] = []

        if pose == "home":
            waypoints.append({"q": HOME_JOINTS.copy(), "grip": grip_now, "steps": 65, "event": None, "xyz": None})
        elif pose == "retreat":
            waypoints.append({"q": RETREAT_JOINTS.copy(), "grip": grip_now, "steps": 65, "event": None, "xyz": None})
        elif pose == "reach_center":
            hover = cube_pos + np.array([0.0, 0.0, 0.14])
            ok, q_hover = self._solve_ik_top_down(arm_id, hover)
            if not ok:
                self._fail_command(
                    arm_id,
                    pose,
                    "ik_failed",
                    f"IK FAILED: Target for '{pose}' (cube at {np.round(cube_pos, 3).tolist()}) is out of reach for {arm_id}.",
                    {"cube_position": np.round(cube_pos, 3).tolist()},
                )
                return
            waypoints.append({"q": q_hover, "grip": GRIP_OPEN, "steps": 65, "event": None, "xyz": hover})
        elif pose == "grasp":
            hover = cube_pos + np.array([0.0, 0.0, 0.14])
            pick = np.array([cube_pos[0], cube_pos[1], max(0.025, cube_pos[2])])
            lift = np.array([cube_pos[0], cube_pos[1], 0.20])
            sols = [self._solve_ik_top_down(arm_id, p) for p in (hover, pick, lift)]
            if not all(ok for ok, _ in sols):
                self._fail_command(
                    arm_id,
                    pose,
                    "ik_failed",
                    f"IK FAILED: Target for 'grasp' (cube at {np.round(cube_pos, 3).tolist()}) is out of reach for {arm_id}.",
                    {"cube_position": np.round(cube_pos, 3).tolist()},
                )
                return
            q_hover, q_pick, q_lift = sols[0][1], sols[1][1], sols[2][1]
            waypoints = [
                {"q": q_hover, "grip": GRIP_OPEN, "steps": 40, "event": None, "xyz": hover},
                {"q": q_pick, "grip": GRIP_OPEN, "steps": 45, "event": None, "xyz": pick},
                {"q": q_pick, "grip": GRIP_CLOSED, "steps": 25, "event": "grasp", "xyz": pick},
                {"q": q_lift, "grip": GRIP_CLOSED, "steps": 55, "event": None, "xyz": lift},
            ]
        elif pose in DROP_XY:
            tx, ty = DROP_XY[pose]
            above = np.array([tx, ty, 0.18])
            lower = np.array([tx, ty, 0.033])
            retract = np.array([tx, ty, 0.16])
            sols = [self._solve_ik_top_down(arm_id, p) for p in (above, lower, retract)]
            if not all(ok for ok, _ in sols):
                self._fail_command(
                    arm_id,
                    pose,
                    "ik_failed",
                    f"IK FAILED: Target for '{pose}' is out of reach for {arm_id}.",
                )
                return
            q_above, q_lower, q_retract = sols[0][1], sols[1][1], sols[2][1]
            waypoints = [
                {"q": q_above, "grip": GRIP_CLOSED, "steps": 60, "event": None, "xyz": above},
                {"q": q_lower, "grip": GRIP_CLOSED, "steps": 45, "event": None, "xyz": lower},
                {"q": q_lower, "grip": GRIP_OPEN, "steps": 25, "event": "release", "xyz": lower},
                {"q": q_retract, "grip": GRIP_OPEN, "steps": 45, "event": None, "xyz": retract},
            ]
        else:
            self._fail_command(arm_id, pose, "invalid_pose", f"Unknown pose '{pose}'.")
            return

        self.arms[arm_id]["busy"] = True
        self.arms[arm_id]["ik_success"] = True
        self.arms[arm_id]["last_error"] = ""
        self.active_plan[arm_id] = {
            "pose": pose,
            "waypoints": waypoints,
            "wp_idx": 0,
            "step": 0,
            "settle_steps": 0,
            "start_q": self._get_arm_q(arm_id),
        }

    def step_once(self) -> None:
        while not self.cmd_queue.empty():
            req = self.cmd_queue.get_nowait()
            kind = req["kind"]
            if kind == "reset":
                self.reset_world()
            elif kind == "fault":
                ftype = req["type"]
                if ftype == "shift_cube":
                    with self.lock:
                        self.held_by = None
                        self._set_cube_pose(np.array(req["position"], dtype=float))
                        mujoco.mj_forward(self.model, self.data)
                    log_sim_event("fault_injected", {"type": "shift_cube", "position": req["position"]})
                elif ftype in ("jam_arm", "unjam_arm"):
                    arm_id = req["arm"]
                    jammed = ftype == "jam_arm"
                    with self.lock:
                        self.arms[arm_id]["jammed"] = jammed
                    log_sim_event("fault_injected", {"type": ftype, "arm": arm_id})
            elif kind == "command":
                with self.lock:
                    self._start_command(req["arm"], req["pose"])

        with self.lock:
            for arm_id in ("arm_a", "arm_b"):
                plan = self.active_plan[arm_id]
                if plan is None:
                    continue

                if self.arms[arm_id]["jammed"]:
                    q_now = self._get_arm_q(arm_id)
                    for idx, val in zip(self.arm_act_idx[arm_id], q_now):
                        self.data.ctrl[idx] = val
                    self._fail_command(
                        arm_id,
                        plan["pose"],
                        "jammed_mid_motion",
                        f"{arm_id} jammed mid-motion during '{plan['pose']}'.",
                    )
                    self.active_plan[arm_id] = None
                    continue

                wp = plan["waypoints"][plan["wp_idx"]]
                plan["step"] += 1
                alpha = min(1.0, plan["step"] / wp["steps"])
                # Smoothstep easing for clean trajectories
                s = alpha * alpha * (3.0 - 2.0 * alpha)
                q_cmd = (1.0 - s) * plan["start_q"] + s * wp["q"]

                for idx, val in zip(self.arm_act_idx[arm_id], q_cmd):
                    self.data.ctrl[idx] = val
                for idx in self.grip_act_idx[arm_id]:
                    self.data.ctrl[idx] = wp["grip"]

                if alpha >= 1.0:
                    plan["settle_steps"] += 1
                    q_err = float(np.max(np.abs(self._get_arm_q(arm_id) - wp["q"])))
                    if q_err > 0.03 and plan["settle_steps"] < 120:
                        continue

                    ee_pos = self.data.site_xpos[self.arm_site_id[arm_id]].copy()
                    if wp["event"] == "grasp":
                        cube_pos = self._get_cube_pos()
                        if np.linalg.norm(ee_pos - cube_pos) < 0.065:
                            self.held_by = arm_id
                        else:
                            log_sim_event(
                                "grasp_missed",
                                {
                                    "arm": arm_id,
                                    "ee_pos": np.round(ee_pos, 3).tolist(),
                                    "cube_pos": np.round(cube_pos, 3).tolist(),
                                },
                            )
                    elif wp["event"] == "release" and self.held_by == arm_id:
                        self.held_by = None

                    plan["wp_idx"] += 1
                    if plan["wp_idx"] < len(plan["waypoints"]):
                        plan["step"] = 0
                        plan["settle_steps"] = 0
                        plan["start_q"] = self._get_arm_q(arm_id)
                    else:
                        pose = plan["pose"]
                        final_xyz = wp["xyz"]
                        if final_xyz is not None and np.linalg.norm(ee_pos - final_xyz) > 0.065:
                            self._fail_command(
                                arm_id,
                                pose,
                                "motion_blocked",
                                f"{arm_id} failed to reach '{pose}' (EE error={np.linalg.norm(ee_pos - final_xyz):.3f}m).",
                            )
                        else:
                            self.arms[arm_id]["target_pose"] = pose
                            self.arms[arm_id]["busy"] = False
                            log_sim_event("command_completed", {"arm": arm_id, "pose": pose})
                        self.active_plan[arm_id] = None

            # Keep grasped cube rigidly held between the closed gripper fingertips
            if self.held_by is not None:
                ee_pos = self.data.site_xpos[self.arm_site_id[self.held_by]].copy()
                self._set_cube_pose(ee_pos)

            mujoco.mj_step(self.model, self.data)

        if self.step_delay > 0:
            time.sleep(self.step_delay)
        elif self.active_plan["arm_a"] is None and self.active_plan["arm_b"] is None:
            time.sleep(0.002)

    def get_state_snapshot(self) -> dict[str, Any]:
        with self.lock:
            cube_pos = np.round(self._get_cube_pos(), 3).tolist()
            return {
                "backend": "MuJoCo",
                "arms": {
                    arm_id: {
                        "target_pose": info["target_pose"],
                        "jammed": info["jammed"],
                        "busy": info["busy"],
                        "ik_success": info["ik_success"],
                        "last_error": info["last_error"],
                    }
                    for arm_id, info in self.arms.items()
                },
                "cube_position": cube_pos,
            }


def make_handler(workcell: MuJoCoWorkcell):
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
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/command":
                arm_id = data["arm"]
                with workcell.lock:
                    if arm_id in workcell.arms:
                        workcell.arms[arm_id]["busy"] = True
                workcell.cmd_queue.put({"kind": "command", "arm": arm_id, "pose": data["pose"]})
                self._send_json({"status": "queued"})
            elif self.path == "/fault":
                workcell.cmd_queue.put({"kind": "fault", **data})
                self._send_json({"status": "queued"})
            elif self.path == "/reset":
                workcell.cmd_queue.put({"kind": "reset"})
                self._send_json({"status": "queued"})
            else:
                self._send_json({"error": "Not found"}, 404)

    return SimHTTPHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Drop-in MuJoCo REST server for Dual-Franka LangGraph.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--viewer", action="store_true", help="Open interactive MuJoCo 3D viewer.")
    args = parser.parse_args()

    workcell = MuJoCoWorkcell(step_delay=0.005 if args.viewer else 0.0)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(workcell))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[MUJOCO] REST server listening on http://127.0.0.1:{args.port} (viewer={args.viewer})")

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
            print("\n[MUJOCO] Shutting down.")


if __name__ == "__main__":
    main()