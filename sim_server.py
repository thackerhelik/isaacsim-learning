import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from isaacsim import SimulationApp

# Launch Isaac Sim with low-VRAM settings for 8 GB GPUs
simulation_app = SimulationApp(
    {
        "headless": False,
        "width": 1280,
        "height": 720,
        "extra_args": [
            "--/rtx-transient/resourcemanager/texturestreaming/memoryBudget=0.3",
            "--/rtx/post/dlss/execMode=0",
        ],
    }
)

import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.timeline
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import Articulation, GeomPrim, RigidPrim, XformPrim
from isaacsim.robot_motion.motion_generation import (
    LulaKinematicsSolver,
    interface_config_loader,
)
from isaacsim.storage.native import get_assets_root_path

LOG_FILE = r"C:\isaac_demo\demo_logs.jsonl"
cmd_queue = queue.Queue()
state_lock = threading.Lock()
latest_state = {
    "step": 0,
    "arms": {},
    "cube_pos": [0.0, 0.0, 0.0],
    "cube_lifted": False,
    "events": [],
}

# Scene geometry & IK parameters
ARM_BASES = {
    "arm_a": np.array([0.0, -0.65, 0.0], dtype=np.float64),
    "arm_b": np.array([0.0, 0.65, 0.0], dtype=np.float64),
}
BASE_IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
EE_FRAME = "right_gripper"  # Fingertip center frame in Franka Lula URDF
TOP_DOWN_QUAT = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)  # (w, x, y, z): +Z pointing down

CUBE_SIZE = 0.05  # 5 cm cube leaves 1.5 cm clearance per side inside 8 cm Franka gripper
CUBE_RESET_POS = [0.0, 0.0, 0.035]
CUBE_LIFTED_Z = 0.09
FINGER_OPEN = 0.04
FINGER_CLOSED = 0.0

PLACE_TARGETS = {
    "place_center": [0.0, 0.0, CUBE_SIZE / 2.0 + 0.008],
    "place_arm_a_side": [0.0, -0.35, CUBE_SIZE / 2.0 + 0.008],
    "place_arm_b_side": [0.0, 0.35, CUBE_SIZE / 2.0 + 0.008],
}

VALID_POSES = (
    "home",
    "reach_center",
    "grasp",
    "retreat",
    "place_center",
    "place_arm_a_side",
    "place_arm_b_side",
)

# Preset 9-DOF targets used for fast clearance poses (home / retreat)
PRESETS = {
    "arm_a": {
        "home": [0.0, -0.5, 0.0, -2.0, 0.0, 1.6, 0.78, FINGER_OPEN, FINGER_OPEN],
        "retreat": [0.0, -1.0, 0.0, -2.4, 0.0, 1.4, 0.78, FINGER_OPEN, FINGER_OPEN],
    },
    "arm_b": {
        "home": [0.0, -0.5, 0.0, -2.0, 0.0, 1.6, 0.78, FINGER_OPEN, FINGER_OPEN],
        "retreat": [0.0, -1.0, 0.0, -2.4, 0.0, 1.4, 0.78, FINGER_OPEN, FINGER_OPEN],
    },
}


def to_list(arr):
    val = arr.numpy() if hasattr(arr, "numpy") else arr
    return np.asarray(val, dtype=float).flatten().tolist()


def log_event(event_type, details):
    record = {"ts": round(time.time(), 2), "event": event_type, "details": details}
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    with state_lock:
        latest_state["events"] = (latest_state["events"] + [record])[-10:]


def reset_cube_pose(cube_prim, pos):
    cube_prim.set_world_poses(positions=np.array([pos], dtype=np.float32))
    try:
        zero_vel = np.zeros((1, 3), dtype=np.float32)
        cube_prim.set_velocities(linear_velocities=zero_vel, angular_velocities=zero_vel)
    except Exception:
        pass


class SimHandler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return  # Keep Isaac Sim console clean

    def do_GET(self):
        if self.path == "/state":
            with state_lock:
                self._send(200, latest_state)
        else:
            self._send(404, {"error": "Use GET /state, POST /command, POST /fault, or POST /reset"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/command":
            arm_id = data.get("arm")
            pose = data.get("pose", "home")
            if arm_id not in ARM_BASES or pose not in VALID_POSES:
                self._send(400, {"accepted": False, "error": f"Invalid arm '{arm_id}' or pose '{pose}'"})
                return
            if arm_status[arm_id]["jammed"]:
                log_event("command_rejected_jammed", {"arm": arm_id, "pose": pose})
                self._send(409, {"accepted": False, "error": f"{arm_id} is jammed"})
                return
            # Mark busy immediately so fast /state polls wait for the physics loop to finish
            arm_status[arm_id]["busy"] = True
            with state_lock:
                if arm_id in latest_state["arms"]:
                    latest_state["arms"][arm_id]["busy"] = True
            cmd_queue.put((self.path, data))
            self._send(202, {"accepted": True, "path": self.path, "data": data})
        elif self.path in ("/fault", "/reset"):
            cmd_queue.put((self.path, data))
            self._send(202, {"accepted": True, "path": self.path, "data": data})
        else:
            self._send(404, {"error": "Unknown endpoint"})


# 1. Build the 2-arm + 5 cm cube scene
assets_root = get_assets_root_path()
stage_utils.create_new_stage()
stage_utils.add_reference_to_stage(
    usd_path=assets_root + "/Isaac/Environments/Grid/default_environment.usd",
    path="/World/Ground",
)

franka_usd = assets_root + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
stage_utils.add_reference_to_stage(usd_path=franka_usd, path="/World/ArmA")
stage_utils.add_reference_to_stage(usd_path=franka_usd, path="/World/ArmB")

XformPrim("/World/ArmA").set_world_poses(positions=np.array([ARM_BASES["arm_a"]], dtype=np.float32))
XformPrim("/World/ArmB").set_world_poses(positions=np.array([ARM_BASES["arm_b"]], dtype=np.float32))

cube_geom = Cube(
    paths="/World/Cube",
    positions=np.array([CUBE_RESET_POS], dtype=np.float32),
    sizes=[1.0],
    scales=np.array([[CUBE_SIZE, CUBE_SIZE, CUBE_SIZE]], dtype=np.float32),
    reset_xform_op_properties=True,
)
GeomPrim(paths=cube_geom.paths, apply_collision_apis=True)
cube = RigidPrim(paths=cube_geom.paths)

arms = {"arm_a": Articulation("/World/ArmA"), "arm_b": Articulation("/World/ArmB")}
arm_status = {
    "arm_a": {"jammed": False, "pose": "home", "busy": False, "ik_success": True},
    "arm_b": {"jammed": False, "pose": "home", "busy": False, "ik_success": True},
}
active_tasks = {"arm_a": None, "arm_b": None}

# 2. Initialize one Lula IK solver per arm calibrated to its world base pose
lula_cfg = interface_config_loader.load_supported_lula_kinematics_solver_config("Franka")
ik_solvers = {}
for arm_id, base_pos in ARM_BASES.items():
    solver = LulaKinematicsSolver(**lula_cfg)
    solver.set_robot_base_pose(robot_position=base_pos, robot_orientation=BASE_IDENTITY_QUAT)
    ik_solvers[arm_id] = solver
print("=== Lula IK solvers initialized for arm_a and arm_b ===")


def solve_arm_ik(arm_id, target_xyz, warm_start):
    joints, success = ik_solvers[arm_id].compute_inverse_kinematics(
        frame_name=EE_FRAME,
        target_position=np.asarray(target_xyz, dtype=np.float64),
        target_orientation=TOP_DOWN_QUAT,
        warm_start=np.asarray(warm_start, dtype=np.float64),
        position_tolerance=0.01,
        orientation_tolerance=0.1,
    )
    if not success:
        return None
    return np.asarray(joints[:7], dtype=np.float64)


def make_target_9dof(arm_joints_7, finger_width):
    return np.concatenate([arm_joints_7[:7], [finger_width, finger_width]]).astype(np.float32)


def start_staged_motion(arm_id, final_pose, stages):
    cur_9 = np.asarray(to_list(arms[arm_id].get_dof_positions())[:9], dtype=np.float32)
    active_tasks[arm_id] = {
        "final_pose": final_pose,
        "stages": stages,
        "index": 0,
        "started_at": time.time(),
        "start_q": cur_9,
    }
    arm_status[arm_id]["busy"] = True
    arm_status[arm_id]["ik_success"] = True
    if stages[0].get("ramp_time", 0.0) <= 0.0:
        arms[arm_id].set_dof_position_targets(stages[0]["target"])


def step_active_tasks():
    now = time.time()
    for arm_id, task in list(active_tasks.items()):
        if task is None:
            continue
        if arm_status[arm_id]["jammed"]:
            active_tasks[arm_id] = None
            arm_status[arm_id]["busy"] = False
            continue

        stage = task["stages"][task["index"]]
        elapsed = now - task["started_at"]

        ramp_time = stage.get("ramp_time", 0.0)
        if ramp_time > 0.0:
            alpha = min(1.0, elapsed / ramp_time)
            interp_arm = (1.0 - alpha) * task["start_q"][:7] + alpha * stage["target"][:7]
            # Keep fingers commanded directly to target width so grip force never relaxes mid-carry
            cmd = np.concatenate([interp_arm, stage["target"][7:9]]).astype(np.float32)
            arms[arm_id].set_dof_position_targets(cmd)

        cur_q = np.asarray(to_list(arms[arm_id].get_dof_positions())[:7], dtype=np.float64)
        max_err = float(np.max(np.abs(cur_q - stage["target"][:7])))

        tol = stage.get("tol")
        converged = (
            (tol is not None)
            and (elapsed >= max(stage["min_time"], ramp_time))
            and (max_err <= tol)
        )
        timed_out = elapsed >= stage["max_time"]

        if converged or timed_out:
            task["index"] += 1
            if task["index"] < len(task["stages"]):
                task["started_at"] = now
                task["start_q"] = np.asarray(
                    to_list(arms[arm_id].get_dof_positions())[:9], dtype=np.float32
                )
                nxt = task["stages"][task["index"]]
                if nxt.get("ramp_time", 0.0) <= 0.0:
                    arms[arm_id].set_dof_position_targets(nxt["target"])
            else:
                final_pose = task["final_pose"]
                arm_status[arm_id]["pose"] = final_pose
                arm_status[arm_id]["busy"] = False
                active_tasks[arm_id] = None
                if final_pose == "grasp":
                    c_pos, _ = cube.get_world_poses()
                    c_xyz = [round(v, 3) for v in to_list(c_pos)[:3]]
                    log_event(
                        "grasp_completed",
                        {
                            "arm": arm_id,
                            "cube_pos": c_xyz,
                            "cube_lifted": c_xyz[2] >= CUBE_LIFTED_Z,
                        },
                    )
                elif final_pose in PLACE_TARGETS:
                    c_pos, _ = cube.get_world_poses()
                    c_xyz = [round(v, 3) for v in to_list(c_pos)[:3]]
                    log_event(
                        "place_completed",
                        {
                            "arm": arm_id,
                            "pose": final_pose,
                            "cube_pos": c_xyz,
                            "cube_lifted": c_xyz[2] >= CUBE_LIFTED_Z,
                        },
                    )


def refresh_state(cur_step):
    cube_pos, _ = cube.get_world_poses()
    c_xyz = [round(v, 3) for v in to_list(cube_pos)[:3]]
    with state_lock:
        latest_state["step"] = cur_step
        latest_state["cube_pos"] = c_xyz
        latest_state["cube_lifted"] = c_xyz[2] >= CUBE_LIFTED_Z
        latest_state["arms"] = {
            arm_id: {
                "jammed": arm_status[arm_id]["jammed"],
                "target_pose": arm_status[arm_id]["pose"],
                "busy": arm_status[arm_id]["busy"],
                "ik_success": arm_status[arm_id]["ik_success"],
                "joints_rad": [round(v, 2) for v in to_list(arm.get_dof_positions())[:7]],
            }
            for arm_id, arm in arms.items()
        }


# 3. Start background HTTP server on port 8000
server = HTTPServer(("127.0.0.1", 8000), SimHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("=== Sim HTTP Server running on http://127.0.0.1:8000 ===")

# 4. Start physics and move arms to home
omni.timeline.get_timeline_interface().play()
for arm_id, arm in arms.items():
    arm.set_dof_position_targets(np.array(PRESETS[arm_id]["home"], dtype=np.float32))
for _ in range(20):
    simulation_app.update()

refresh_state(0)
log_event("sim_started", {"arms": ["arm_a", "arm_b"], "ik_enabled": True, "cube_size": CUBE_SIZE})
step = 0

while simulation_app.is_running():
    state_dirty = False

    while not cmd_queue.empty():
        endpoint, data = cmd_queue.get_nowait()
        state_dirty = True

        if endpoint == "/command":
            arm_id = data.get("arm")
            pose = data.get("pose", "home")
            if arm_id not in arms or pose not in VALID_POSES:
                continue
            if arm_status[arm_id]["jammed"]:
                arm_status[arm_id]["busy"] = False
                log_event("command_rejected_jammed", {"arm": arm_id, "pose": pose})
                continue

            if pose in ("home", "retreat"):
                target = np.array(PRESETS[arm_id][pose], dtype=np.float32)
                start_staged_motion(
                    arm_id,
                    pose,
                    [{"name": pose, "target": target, "min_time": 0.35, "max_time": 1.8, "tol": 0.06}],
                )
                log_event("command_executed", {"arm": arm_id, "pose": pose, "mode": "preset"})

            elif pose == "reach_center":
                c_pos, _ = cube.get_world_poses()
                cx, cy, cz = to_list(c_pos)[:3]
                hover_xyz = [cx, cy, max(cz, CUBE_SIZE / 2.0) + 0.14]
                cur_q = to_list(arms[arm_id].get_dof_positions())[:7]
                q_hover = solve_arm_ik(arm_id, hover_xyz, warm_start=cur_q)

                if q_hover is None:
                    arm_status[arm_id]["ik_success"] = False
                    arm_status[arm_id]["busy"] = False
                    log_event("ik_failed", {"arm": arm_id, "pose": pose, "target_xyz": [round(v, 3) for v in hover_xyz]})
                else:
                    target = make_target_9dof(q_hover, FINGER_OPEN)
                    start_staged_motion(
                        arm_id,
                        "reach_center",
                        [{"name": "hover", "target": target, "min_time": 0.4, "max_time": 2.2, "tol": 0.06}],
                    )
                    log_event(
                        "command_executed",
                        {"arm": arm_id, "pose": pose, "mode": "ik", "target_xyz": [round(v, 3) for v in hover_xyz]},
                    )

            elif pose == "grasp":
                c_pos, _ = cube.get_world_poses()
                cx, cy, cz = to_list(c_pos)[:3]
                base_z = max(cz, CUBE_SIZE / 2.0)

                pre_xyz = [cx, cy, base_z + 0.12]
                grasp_xyz = [cx, cy, base_z + 0.002]
                lift_xyz = [cx, cy, base_z + 0.20]

                cur_q = to_list(arms[arm_id].get_dof_positions())[:7]
                q_pre = solve_arm_ik(arm_id, pre_xyz, warm_start=cur_q)
                q_grasp = solve_arm_ik(arm_id, grasp_xyz, warm_start=q_pre) if q_pre is not None else None
                q_lift = solve_arm_ik(arm_id, lift_xyz, warm_start=q_grasp) if q_grasp is not None else None

                if q_pre is None or q_grasp is None or q_lift is None:
                    arm_status[arm_id]["ik_success"] = False
                    arm_status[arm_id]["busy"] = False
                    log_event(
                        "ik_failed",
                        {"arm": arm_id, "pose": pose, "cube_pos": [round(v, 3) for v in (cx, cy, cz)]},
                    )
                else:
                    stages = [
                        {"name": "pre_grasp", "target": make_target_9dof(q_pre, FINGER_OPEN), "ramp_time": 0.4, "min_time": 0.4, "max_time": 1.6, "tol": 0.06},
                        {"name": "descend", "target": make_target_9dof(q_grasp, FINGER_OPEN), "ramp_time": 0.5, "min_time": 0.5, "max_time": 1.8, "tol": 0.04},
                        {"name": "close", "target": make_target_9dof(q_grasp, FINGER_CLOSED), "ramp_time": 0.0, "min_time": 0.8, "max_time": 0.8, "tol": None},
                        {"name": "lift", "target": make_target_9dof(q_lift, FINGER_CLOSED), "ramp_time": 0.8, "min_time": 0.8, "max_time": 2.0, "tol": 0.06},
                    ]
                    start_staged_motion(arm_id, "grasp", stages)
                    log_event(
                        "command_executed",
                        {"arm": arm_id, "pose": pose, "mode": "ik_pick_and_lift", "cube_pos": [round(v, 3) for v in (cx, cy, cz)]},
                    )

            elif pose in PLACE_TARGETS:
                tx, ty, tz = PLACE_TARGETS[pose]
                c_pos, _ = cube.get_world_poses()
                cx, cy, _ = to_list(c_pos)[:3]

                mid_xyz = [(cx + tx) / 2.0, (cy + ty) / 2.0, tz + 0.20]
                pre_xyz = [tx, ty, tz + 0.18]
                place_xyz = [tx, ty, tz]

                cur_q = to_list(arms[arm_id].get_dof_positions())[:7]
                q_mid = solve_arm_ik(arm_id, mid_xyz, warm_start=cur_q)
                q_pre = solve_arm_ik(
                    arm_id, pre_xyz, warm_start=q_mid if q_mid is not None else cur_q
                )
                q_place = (
                    solve_arm_ik(arm_id, place_xyz, warm_start=q_pre)
                    if q_pre is not None
                    else None
                )

                if q_pre is None or q_place is None:
                    arm_status[arm_id]["ik_success"] = False
                    arm_status[arm_id]["busy"] = False
                    log_event(
                        "ik_failed",
                        {"arm": arm_id, "pose": pose, "target_xyz": [round(v, 3) for v in place_xyz]},
                    )
                else:
                    stages = []
                    if q_mid is not None:
                        stages.append(
                            {
                                "name": "carry_mid",
                                "target": make_target_9dof(q_mid, FINGER_CLOSED),
                                "ramp_time": 0.8,
                                "min_time": 0.8,
                                "max_time": 2.0,
                                "tol": 0.08,
                            }
                        )
                    stages.extend(
                        [
                            {"name": "pre_place", "target": make_target_9dof(q_pre, FINGER_CLOSED), "ramp_time": 0.8, "min_time": 0.8, "max_time": 2.0, "tol": 0.06},
                            {"name": "descend", "target": make_target_9dof(q_place, FINGER_CLOSED), "ramp_time": 0.7, "min_time": 0.7, "max_time": 1.8, "tol": 0.04},
                            {"name": "release", "target": make_target_9dof(q_place, FINGER_OPEN), "ramp_time": 0.0, "min_time": 0.5, "max_time": 0.5, "tol": None},
                            {"name": "post_lift", "target": make_target_9dof(q_pre, FINGER_OPEN), "ramp_time": 0.5, "min_time": 0.5, "max_time": 1.6, "tol": 0.06},
                        ]
                    )
                    start_staged_motion(arm_id, pose, stages)
                    log_event(
                        "command_executed",
                        {"arm": arm_id, "pose": pose, "mode": "ik_place", "target_xyz": [round(v, 3) for v in place_xyz]},
                    )

        elif endpoint == "/fault":
            fault_type = data.get("type")
            arm_id = data.get("arm", "arm_a")
            if fault_type == "jam_arm" and arm_id in arm_status:
                active_tasks[arm_id] = None
                arm_status[arm_id]["jammed"] = True
                arm_status[arm_id]["busy"] = False
                cur = arms[arm_id].get_dof_positions()
                arms[arm_id].set_dof_position_targets(cur)
                log_event("fault_injected", {"type": "jam_arm", "arm": arm_id})
            elif fault_type == "unjam_arm" and arm_id in arm_status:
                arm_status[arm_id]["jammed"] = False
                log_event("fault_cleared", {"type": "unjam_arm", "arm": arm_id})
            elif fault_type == "shift_cube":
                pos = data.get("position", [0.0, 0.35, 0.25])
                reset_cube_pose(cube, pos)
                log_event("fault_injected", {"type": "shift_cube", "position": pos})

        elif endpoint == "/reset":
            pos = data.get("cube_position", CUBE_RESET_POS)
            for arm_id, arm in arms.items():
                active_tasks[arm_id] = None
                arm_status[arm_id]["jammed"] = False
                arm_status[arm_id]["pose"] = "home"
                arm_status[arm_id]["busy"] = False
                arm_status[arm_id]["ik_success"] = True
                arm.set_dof_position_targets(np.array(PRESETS[arm_id]["home"], dtype=np.float32))
            reset_cube_pose(cube, pos)
            log_event("sim_reset", {"arms": list(arms.keys()), "cube_position": pos})

    step_active_tasks()
    simulation_app.update()
    step += 1

    if state_dirty or step % 10 == 0:
        refresh_state(step)

server.shutdown()
simulation_app.close()