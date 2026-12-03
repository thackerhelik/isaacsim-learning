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

import numpy as np
import omni.timeline
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import Articulation, GeomPrim, RigidPrim, XformPrim
from isaacsim.storage.native import get_assets_root_path

LOG_FILE = r"C:\isaac_demo\demo_logs.jsonl"
cmd_queue = queue.Queue()
state_lock = threading.Lock()
latest_state = {"step": 0, "arms": {}, "cube_pos": [0.0, 0.0, 0.0], "events": []}

# Preset 9-DOF targets: 7 arm joints + 2 gripper fingers
PRESETS = {
    "arm_a": {
        "home": [0.0, -0.5, 0.0, -2.0, 0.0, 1.6, 0.78, 0.04, 0.04],
        "reach_center": [1.57, 0.55, 0.0, -1.45, 0.0, 2.0, 0.78, 0.04, 0.04],
        "grasp": [1.57, 0.55, 0.0, -1.45, 0.0, 2.0, 0.78, 0.0, 0.0],
        "retreat": [0.0, -1.0, 0.0, -2.4, 0.0, 1.4, 0.78, 0.04, 0.04],
    },
    "arm_b": {
        "home": [0.0, -0.5, 0.0, -2.0, 0.0, 1.6, 0.78, 0.04, 0.04],
        "reach_center": [-1.57, 0.55, 0.0, -1.45, 0.0, 2.0, 0.78, 0.04, 0.04],
        "grasp": [-1.57, 0.55, 0.0, -1.45, 0.0, 2.0, 0.78, 0.0, 0.0],
        "retreat": [0.0, -1.0, 0.0, -2.4, 0.0, 1.4, 0.78, 0.04, 0.04],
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
            if arm_id not in PRESETS or pose not in PRESETS[arm_id]:
                self._send(400, {"accepted": False, "error": f"Invalid arm '{arm_id}' or pose '{pose}'"})
                return
            if arm_status[arm_id]["jammed"]:
                log_event("command_rejected_jammed", {"arm": arm_id, "pose": pose})
                self._send(409, {"accepted": False, "error": f"{arm_id} is jammed"})
                return
            cmd_queue.put((self.path, data))
            self._send(202, {"accepted": True, "path": self.path, "data": data})
        elif self.path in ("/fault", "/reset"):
            cmd_queue.put((self.path, data))
            self._send(202, {"accepted": True, "path": self.path, "data": data})
        else:
            self._send(404, {"error": "Unknown endpoint"})


# 1. Build the 2-arm + cube scene
assets_root = get_assets_root_path()
stage_utils.create_new_stage()
stage_utils.add_reference_to_stage(
    usd_path=assets_root + "/Isaac/Environments/Grid/default_environment.usd",
    path="/World/Ground",
)

franka_usd = assets_root + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
stage_utils.add_reference_to_stage(usd_path=franka_usd, path="/World/ArmA")
stage_utils.add_reference_to_stage(usd_path=franka_usd, path="/World/ArmB")

XformPrim("/World/ArmA").set_world_poses(positions=np.array([[0.0, -0.65, 0.0]]))
XformPrim("/World/ArmB").set_world_poses(positions=np.array([[0.0, 0.65, 0.0]]))

cube_geom = Cube(
    paths="/World/Cube",
    positions=np.array([[0.0, 0.0, 0.05]]),
    sizes=[1.0],
    scales=np.array([[0.08, 0.08, 0.08]]),
    reset_xform_op_properties=True,
)
GeomPrim(paths=cube_geom.paths, apply_collision_apis=True)
cube = RigidPrim(paths=cube_geom.paths)

arms = {"arm_a": Articulation("/World/ArmA"), "arm_b": Articulation("/World/ArmB")}
arm_status = {
    "arm_a": {"jammed": False, "pose": "home"},
    "arm_b": {"jammed": False, "pose": "home"},
}

# 2. Start background HTTP server on port 8000
server = HTTPServer(("127.0.0.1", 8000), SimHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print("=== Sim HTTP Server running on http://127.0.0.1:8000 ===")

# 3. Start physics and main loop
omni.timeline.get_timeline_interface().play()
for _ in range(15):
    simulation_app.update()

log_event("sim_started", {"arms": ["arm_a", "arm_b"]})
step = 0

while simulation_app.is_running():
    while not cmd_queue.empty():
        endpoint, data = cmd_queue.get_nowait()

        if endpoint == "/command":
            arm_id = data.get("arm")
            pose = data.get("pose", "home")
            if arm_id in arms and pose in PRESETS[arm_id]:
                if arm_status[arm_id]["jammed"]:
                    log_event("command_rejected_jammed", {"arm": arm_id, "pose": pose})
                else:
                    arms[arm_id].set_dof_position_targets(np.array(PRESETS[arm_id][pose], dtype=np.float32))
                    arm_status[arm_id]["pose"] = pose
                    log_event("command_executed", {"arm": arm_id, "pose": pose})

        elif endpoint == "/fault":
            fault_type = data.get("type")
            arm_id = data.get("arm", "arm_a")
            if fault_type == "jam_arm" and arm_id in arm_status:
                arm_status[arm_id]["jammed"] = True
                # Lock arm at its current joint positions
                cur = arms[arm_id].get_dof_positions()
                arms[arm_id].set_dof_position_targets(cur)
                log_event("fault_injected", {"type": "jam_arm", "arm": arm_id})
            elif fault_type == "unjam_arm" and arm_id in arm_status:
                arm_status[arm_id]["jammed"] = False
                log_event("fault_cleared", {"type": "unjam_arm", "arm": arm_id})
            elif fault_type == "shift_cube":
                pos = data.get("position", [0.0, 0.35, 0.35])  # Drops from 0.35m onto Arm B's side
                cube.set_world_poses(positions=np.array([pos], dtype=np.float32))
                log_event("fault_injected", {"type": "shift_cube", "position": pos})

        elif endpoint == "/reset":
            pos = data.get("cube_position", [0.0, 0.0, 0.05])
            for arm_id, arm in arms.items():
                arm_status[arm_id]["jammed"] = False
                arm_status[arm_id]["pose"] = "home"
                arm.set_dof_position_targets(
                    np.array(PRESETS[arm_id]["home"], dtype=np.float32)
                )
            cube.set_world_poses(positions=np.array([pos], dtype=np.float32))
            log_event("sim_reset", {"arms": list(arms.keys()), "cube_position": pos})

    simulation_app.update()
    step += 1

    if step % 15 == 0:
        cube_pos, _ = cube.get_world_poses()
        with state_lock:
            latest_state["step"] = step
            latest_state["cube_pos"] = [round(v, 3) for v in to_list(cube_pos)[:3]]
            latest_state["arms"] = {
                k: {
                    "jammed": arm_status[k]["jammed"],
                    "target_pose": arm_status[k]["pose"],
                    "joints_rad": [round(v, 2) for v in to_list(arms[k].get_dof_positions())[:7]],
                }
                for k in arms
            }

server.shutdown()
simulation_app.close()