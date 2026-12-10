"""
Milestone 3: Multi-Arm Assembly Showcase HUD & Automated Stress Benchmark
-------------------------------------------------------------------------
Mode 1 (Live Advisor Showcase HUD):
    python assembly_demo.py --mode hud --blueprint blueprints/base4.json

Mode 2 (Automated Multi-Seed Stress Benchmark):
    python assembly_demo.py --mode benchmark --blueprints blueprints/base4.json blueprints/stairs6.json --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import statistics
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any

import requests
from dotenv import load_dotenv

from langgraph.types import Command

import assembly_agents as aa

load_dotenv()

SIM_URL = getattr(aa, "SIM_URL", os.getenv("SIM_URL", "http://127.0.0.1:8000"))
BLUEPRINTS_DIR = Path("blueprints")

ARM_META = {
    "arm_1": ("Arm 1 (R)", "#ef4444"),
    "arm_2": ("Arm 2 (B)", "#3b82f6"),
    "arm_3": ("Arm 3 (G)", "#22c55e"),
    "arm_4": ("Arm 4 (Y)", "#eab308"),
    "arm_5": ("Arm 5 (P)", "#a855f7"),
    "arm_6": ("Arm 6 (O)", "#f97316"),
}


# ---------------------------------------------------------------------------
# Sim Server HTTP Helpers
# ---------------------------------------------------------------------------
def sim_get(path: str, timeout: float = 10.0) -> dict[str, Any]:
    r = requests.get(f"{SIM_URL}{path}", timeout=timeout)
    r.raise_for_status()
    return r.json()


def sim_post(path: str, payload: dict[str, Any] | None = None, timeout: float = 15.0) -> dict[str, Any]:
    r = requests.post(f"{SIM_URL}{path}", json=payload or {}, timeout=timeout)
    r.raise_for_status()
    return r.json()


def make_initial_state(goal: str, world: dict[str, Any]) -> dict[str, Any]:
    """Build a fresh LangGraph initial state compatible with assembly_agents.py."""
    return {
        "user_request": goal,
        "world_state": world,
        "verified_slots": [s["slot_id"] for s in world.get("blueprint", []) if s.get("status") == "verified"],
        "proposed_wave": [],
        "wave_count": 0,
        "replan_count": 0,
        "safety_status": "ok",
        "safety_reason": "",
        "planner_message": "",
        "operator_action": "",
        "wave_results": [],
        "wave_failures": [],
        "executed_history": [],
        "arm_messages": [],
        "arm_diagnostics": {},
        "diag_batch": [],
    }


def compute_mean_xy_error_mm(world: dict[str, Any]) -> float:
    errs = [
        float(s["xy_error_mm"])
        for s in world.get("blueprint", [])
        if s.get("status") == "verified" and s.get("xy_error_mm") is not None
    ]
    return round(statistics.mean(errs), 2) if errs else 0.0


# ---------------------------------------------------------------------------
# Mode 1: Floating LangGraph Advisor Showcase HUD
# ---------------------------------------------------------------------------
class AssemblyHUD:
    def __init__(self, initial_blueprint: str) -> None:
        self.root = tk.Tk()
        self.root.title("Multi-Arm LangGraph HUD")
        self.root.geometry("540x820+20+30")
        self.root.configure(bg="#0f172a")
        self.root.attributes("-topmost", True)

        self.event_q: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.stop_flag = threading.Event()
        self.running = False
        self.graph = None
        self.thread_counter = 0

        self.bp_files = sorted(str(p).replace("\\", "/") for p in BLUEPRINTS_DIR.glob("*.json"))
        if initial_blueprint not in self.bp_files and Path(initial_blueprint).exists():
            self.bp_files.insert(0, initial_blueprint)

        self.bp_var = tk.StringVar(value=initial_blueprint if initial_blueprint in self.bp_files else (self.bp_files[0] if self.bp_files else "blueprints/base4.json"))
        self.profile_var = tk.BooleanVar(value=False)
        self.seed_var = tk.StringVar(value="42")
        self.jam_arm_var = tk.StringVar(value="arm_2")
        self.status_var = tk.StringVar(value="IDLE — Ready to run")
        self.progress_var = tk.StringVar(value="0 / 0 verified (0.00 mm)")

        self._build_ui()
        self._init_graph_async()
        self._load_blueprint()
        self._refresh_world_state()
        self.root.after(100, self._poll_queue)

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TProgressbar", troughcolor="#1e293b", background="#38bdf8", thickness=14)

        # Header
        hdr = tk.Frame(self.root, bg="#1e293b", padx=10, pady=8)
        hdr.pack(fill="x")
        tk.Label(hdr, text="MULTI-ARM ASSEMBLY — LANGGRAPH HUD", fg="#f8fafc", bg="#1e293b", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(hdr, textvariable=self.status_var, fg="#38bdf8", bg="#1e293b", font=("Consolas", 9)).pack(anchor="w")

        # Controls Bar
        ctrl = tk.Frame(self.root, bg="#0f172a", padx=10, pady=8)
        ctrl.pack(fill="x")

        row1 = tk.Frame(ctrl, bg="#0f172a")
        row1.pack(fill="x", pady=2)
        tk.Label(row1, text="Blueprint:", fg="#cbd5e1", bg="#0f172a", font=("Segoe UI", 9)).pack(side="left")
        bp_menu = ttk.Combobox(row1, textvariable=self.bp_var, values=self.bp_files, width=26, state="readonly")
        bp_menu.pack(side="left", padx=6)
        bp_menu.bind("<<ComboboxSelected>>", lambda _e: self._load_blueprint())

        self.run_btn = tk.Button(row1, text="▶ Run", command=self._start_run, bg="#16a34a", fg="white", relief="flat", padx=10, font=("Segoe UI", 9, "bold"))
        self.run_btn.pack(side="left", padx=3)
        tk.Button(row1, text="■ Stop", command=self._stop_run, bg="#dc2626", fg="white", relief="flat", padx=8, font=("Segoe UI", 9, "bold")).pack(side="left", padx=3)
        tk.Button(row1, text="↺ Reset", command=self._reset_sim, bg="#475569", fg="white", relief="flat", padx=8, font=("Segoe UI", 9)).pack(side="left", padx=3)

        # Fault Controls Row
        row2 = tk.Frame(ctrl, bg="#0f172a")
        row2.pack(fill="x", pady=(6, 2))
        tk.Checkbutton(
            row2,
            text="Stochastic Faults (0.12/0.12/0.08)",
            variable=self.profile_var,
            command=self._apply_fault_profile,
            bg="#0f172a",
            fg="#f8fafc",
            selectcolor="#1e293b",
            activebackground="#0f172a",
            activeforeground="#f8fafc",
            font=("Segoe UI", 8),
        ).pack(side="left")
        tk.Label(row2, text="Seed:", fg="#94a3b8", bg="#0f172a", font=("Segoe UI", 8)).pack(side="left", padx=(6, 2))
        tk.Entry(row2, textvariable=self.seed_var, width=5, bg="#1e293b", fg="white", insertbackground="white", relief="flat").pack(side="left")

        row3 = tk.Frame(ctrl, bg="#0f172a")
        row3.pack(fill="x", pady=(4, 0))
        tk.Label(row3, text="Manual Jam:", fg="#94a3b8", bg="#0f172a", font=("Segoe UI", 8)).pack(side="left")
        ttk.Combobox(row3, textvariable=self.jam_arm_var, values=["arm_1", "arm_2", "arm_3", "arm_4", "arm_5", "arm_6"], width=7, state="readonly").pack(side="left", padx=4)
        tk.Button(row3, text="⚡ Schedule Jam", command=self._schedule_jam, bg="#d97706", fg="white", relief="flat", padx=7, font=("Segoe UI", 8, "bold")).pack(side="left", padx=3)
        tk.Button(row3, text="✓ Unjam", command=self._unjam_arm, bg="#0284c7", fg="white", relief="flat", padx=7, font=("Segoe UI", 8, "bold")).pack(side="left", padx=3)

        # Blueprint Progress
        prog_frame = tk.Frame(self.root, bg="#1e293b", padx=10, pady=8)
        prog_frame.pack(fill="x", padx=10, pady=4)
        top_p = tk.Frame(prog_frame, bg="#1e293b")
        top_p.pack(fill="x")
        tk.Label(top_p, text="BLUEPRINT DAG PROGRESS", fg="#94a3b8", bg="#1e293b", font=("Segoe UI", 8, "bold")).pack(side="left")
        tk.Label(top_p, textvariable=self.progress_var, fg="#f8fafc", bg="#1e293b", font=("Consolas", 9, "bold")).pack(side="right")
        self.pbar = ttk.Progressbar(prog_frame, orient="horizontal", mode="determinate")
        self.pbar.pack(fill="x", pady=(4, 6))
        self.slots_frame = tk.Frame(prog_frame, bg="#1e293b")
        self.slots_frame.pack(fill="x")

        # 4-Arm Status Cards
        arms_frame = tk.Frame(self.root, bg="#0f172a", padx=10, pady=4)
        arms_frame.pack(fill="x")
        self.arm_labels: dict[str, tk.Label] = {}
        for idx, (aid, (title, color)) in enumerate(ARM_META.items()):
            card = tk.Frame(arms_frame, bg="#1e293b", highlightbackground=color, highlightthickness=1, padx=6, pady=5)
            card.grid(row=idx // 2, column=idx % 2, sticky="nsew", padx=3, pady=3)
            arms_frame.grid_columnconfigure(idx % 2, weight=1)
            tk.Label(card, text=title, fg=color, bg="#1e293b", font=("Segoe UI", 9, "bold")).pack(anchor="w")
            lbl = tk.Label(card, text="hold=- | z=home\nstatus=OK", fg="#e2e8f0", bg="#1e293b", justify="left", font=("Consolas", 8))
            lbl.pack(anchor="w")
            self.arm_labels[aid] = lbl

        # Live LangGraph Stream Log
        log_hdr = tk.Frame(self.root, bg="#0f172a", padx=10)
        log_hdr.pack(fill="x", pady=(6, 2))
        tk.Label(log_hdr, text="LIVE LANGGRAPH NODE & PEER STREAM", fg="#94a3b8", bg="#0f172a", font=("Segoe UI", 8, "bold")).pack(side="left")
        tk.Button(log_hdr, text="Clear Log", command=self._clear_log, bg="#334155", fg="#cbd5e1", relief="flat", padx=6, font=("Segoe UI", 7)).pack(side="right")

        log_wrap = tk.Frame(self.root, bg="#020617", padx=10, pady=6)
        log_wrap.pack(fill="both", expand=True, pady=(0, 10))
        self.log_text = tk.Text(log_wrap, bg="#020617", fg="#e2e8f0", font=("Consolas", 9), wrap="word", relief="flat", state="disabled")
        self.log_text.pack(side="left", fill="both", expand=True)
        sb = tk.Scrollbar(log_wrap, command=self.log_text.yview)
        sb.pack(side="right", fill="y")
        self.log_text.configure(yscrollcommand=sb.set)

        # Color tags
        self.log_text.tag_config("wave", foreground="#38bdf8", font=("Consolas", 9, "bold"))
        self.log_text.tag_config("ok", foreground="#4ade80")
        self.log_text.tag_config("warn", foreground="#fbbf24")
        self.log_text.tag_config("err", foreground="#f87171", font=("Consolas", 9, "bold"))
        self.log_text.tag_config("peer", foreground="#c084fc")
        self.log_text.tag_config("info", foreground="#94a3b8")

    def _log(self, text: str, tag: str = "info") -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text + "\n", tag)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _init_graph_async(self) -> None:
        def _worker() -> None:
            try:
                model = aa.build_model()
                self.graph = aa.build_assembly_graph(model)
                self.event_q.put(("log", ("[HUD] LangGraph compiled & connected to local Ollama.", "ok")))
            except Exception as exc:
                self.event_q.put(("log", (f"[HUD ERROR] Failed to compile graph: {exc}", "err")))

        threading.Thread(target=_worker, daemon=True).start()

    def _refresh_world_state(self) -> None:
        try:
            world = sim_get("/state")
            self._render_world(world)
        except Exception as exc:
            self.status_var.set(f"SIM OFFLINE ({SIM_URL})")
            self._log(f"[SIM] Cannot reach {SIM_URL}: {exc}", "err")

    def _render_world(self, world: dict[str, Any], diags: dict[str, Any] | None = None) -> None:
        bp = world.get("blueprint", [])
        total = len(bp)
        verified = sum(1 for s in bp if s.get("status") == "verified")
        err_mm = compute_mean_xy_error_mm(world)
        self.pbar["maximum"] = max(1, total)
        self.pbar["value"] = verified
        self.progress_var.set(f"{verified} / {total} verified ({err_mm:.2f} mm)")

        for child in self.slots_frame.winfo_children():
            child.destroy()
        for i, s in enumerate(bp):
            st = s.get("status", "pending")
            unlocked = s.get("unlocked", False)
            bg = "#166534" if st == "verified" else ("#1d4ed8" if unlocked else "#334155")
            txt = f"{s['slot_id']} ({s['color'][0].upper()})"
            cols = 6 if total > 16 else 4
            tk.Label(self.slots_frame, text=txt, bg=bg, fg="white", font=("Consolas", 8), padx=5, pady=2).grid(
                row=i // cols, column=i % cols, padx=2, pady=2, sticky="ew"
            )

        arms = world.get("arms", {})
        for aid, lbl in self.arm_labels.items():
            info = arms.get(aid, {})
            hold = info.get("holding") or "-"
            zone = info.get("zone") or "home"
            jammed = info.get("jammed", False)
            diag_cat = (diags or {}).get(aid, {}).get("fault_category", "")
            status = "JAMMED" if jammed else (f"DIAG:{diag_cat}" if diag_cat and diag_cat != "resolved" else "OK")
            fg = "#f87171" if jammed else ("#fbbf24" if "DIAG:" in status else "#e2e8f0")
            lbl.configure(text=f"hold={hold} | z={zone}\nstatus={status}", fg=fg)

    def _load_blueprint(self) -> None:
        if self.running:
            self._log("[HUD] Stop the active run before switching blueprints.", "warn")
            return
        path = self.bp_var.get()
        try:
            sim_post("/blueprint", {"path": path})
            self._log(f"[BLUEPRINT] Loaded {path}", "info")
            self._refresh_world_state()
        except Exception as exc:
            self._log(f"[BLUEPRINT ERROR] {exc}", "err")

    def _reset_sim(self) -> None:
        if self.running:
            self._log("[HUD] Stop the active run before resetting.", "warn")
            return
        try:
            sim_post("/reset", {"clear_faults": True})
            self._load_blueprint()
            self._apply_fault_profile()
            self._log("[RESET] Workcell reset & faults cleared.", "info")
            self.status_var.set("IDLE — Workcell reset")
        except Exception as exc:
            self._log(f"[RESET ERROR] {exc}", "err")

    def _apply_fault_profile(self) -> None:
        enabled = self.profile_var.get()
        try:
            seed = int(self.seed_var.get() or "42")
        except ValueError:
            seed = 42
        payload = (
            {
                "seed": seed,
                "probs": {
                    "grasp_slip": 0.12,
                    "gripper_stall": 0.12,
                    "block_perturbation": 0.08,
                },
            }
            if enabled
            else {"seed": seed, "probs": {}}
        )
        try:
            sim_post("/fault_profile", payload)
            msg = f"Enabled (seed={seed})" if enabled else "Disabled (clean)"
            self._log(f"[FAULT PROFILE] {msg}", "warn" if enabled else "info")
        except Exception as exc:
            self._log(f"[FAULT PROFILE ERROR] {exc}", "err")

    def _schedule_jam(self) -> None:
        aid = self.jam_arm_var.get()
        try:
            sim_post("/fault_schedule", {"arm": aid, "action": "handoff", "fault": "mid_motion_jam", "progress": 0.5})
            self._log(f"[FAULT INJECT] Scheduled mid-motion jam on {aid} (handoff @ 50%)", "warn")
        except Exception as exc:
            self._log(f"[JAM ERROR] {exc}", "err")

    def _unjam_arm(self) -> None:
        aid = self.jam_arm_var.get()
        try:
            sim_post("/fault", {"type": "unjam_arm", "arm": aid})
            self._log(f"[RECOVERY] Unjammed {aid}", "ok")
            self._refresh_world_state()
        except Exception as exc:
            self._log(f"[UNJAM ERROR] {exc}", "err")

    def _start_run(self) -> None:
        if self.running or self.graph is None:
            return
        self.running = True
        self.stop_flag.clear()
        self.run_btn.configure(state="disabled")
        self.status_var.set("RUNNING — Streaming LangGraph waves...")
        threading.Thread(target=self._run_episode_thread, daemon=True).start()

    def _stop_run(self) -> None:
        self.stop_flag.set()
        self.status_var.set("STOPPING after current wave...")

    def _run_episode_thread(self) -> None:
        t0 = time.time()
        try:
            world = sim_get("/state")
            self.event_q.put(("world", (world, {})))
            self.thread_counter += 1
            config = {
                "configurable": {"thread_id": f"hud_{self.thread_counter}"},
                "recursion_limit": 900,
            }
            init_state = make_initial_state("Build the target blueprint and recover from any faults.", world)

            for update in self.graph.stream(init_state, config=config, stream_mode="updates"):
                if self.stop_flag.is_set():
                    self.event_q.put(("log", ("[HUD] Run aborted by operator.", "warn")))
                    break

                for node_name, delta in update.items():
                    if not isinstance(delta, dict):
                        continue
                    if "world_state" in delta:
                        self.event_q.put(("world", (delta["world_state"], delta.get("arm_diagnostics"))))

                    if node_name == "supervisor_plan":
                        wave = delta.get("proposed_wave") or []
                        if wave:
                            s = ", ".join(f"{a['arm']}:{a['action']}({a.get('slot_id') or a.get('pad_id') or a.get('block_id') or ''})" for a in wave)
                            self.event_q.put(("log", (f"[SUPERVISOR] {s}", "wave")))
                        elif delta.get("safety_status") == "deadlock":
                            self.event_q.put(("log", (f"[DEADLOCK] {delta.get('safety_reason')}", "err")))

                    elif node_name == "peer_negotiate":
                        for m in delta.get("arm_messages", [])[-3:]:
                            src = m.get("from") or m.get("from_arm") or m.get("sender") or "?"
                            dst = m.get("to") or m.get("to_arm") or m.get("recipient") or "?"
                            self.event_q.put(("log", (f"[PEER] {src}->{dst}: {m.get('type')}", "peer")))

                    elif node_name == "safety_gate":
                        st = delta.get("safety_status")
                        if st != "ok":
                            self.event_q.put(("log", (f"[SAFETY BLOCKED] {delta.get('safety_reason')}", "warn")))

                    elif node_name == "verify_wave":
                        for f in delta.get("wave_failures", []):
                            self.event_q.put(("log", (f"[FAULT] {f['arm']} {f['action']}: {f['error']}", "err")))
                        if not delta.get("wave_failures"):
                            self.event_q.put(("log", ("[VERIFY] Wave completed cleanly.", "ok")))

                    elif "diagnostic" in node_name:
                        for aid, d in (delta.get("arm_diagnostics") or {}).items():
                            if d and d.get("fault_category") != "resolved":
                                self.event_q.put(("log", (f"[DIAG {aid}] {d.get('fault_category')} -> {d.get('recommended_action')}", "warn")))

            final_world = sim_get("/state")
            elapsed = time.time() - t0
            bp = final_world.get("blueprint", [])
            v = sum(1 for s in bp if s.get("status") == "verified")
            self.event_q.put(("world", (final_world, {})))
            self.event_q.put(("log", (f"[DONE] {v}/{len(bp)} verified | mean XY={compute_mean_xy_error_mm(final_world):.2f}mm | {elapsed:.1f}s", "ok" if v == len(bp) else "warn")))
        except Exception as exc:
            self.event_q.put(("log", (f"[RUN ERROR] {exc}", "err")))
        finally:
            self.event_q.put(("done", None))

    def _poll_queue(self) -> None:
        while not self.event_q.empty():
            kind, data = self.event_q.get_nowait()
            if kind == "log":
                self._log(data[0], data[1])
            elif kind == "world":
                self._render_world(data[0], data[1])
            elif kind == "done":
                self.running = False
                self.run_btn.configure(state="normal")
                self.status_var.set("IDLE — Run finished")
        self.root.after(100, self._poll_queue)

    def run(self) -> None:
        self.root.mainloop()


# ---------------------------------------------------------------------------
# Mode 2: Automated Multi-Seed Stress Benchmark
# ---------------------------------------------------------------------------
def run_benchmark(
    blueprints: list[str],
    seeds: list[int],
    include_clean: bool = True,
    slip_rate: float = 0.12,
    stall_rate: float = 0.12,
    perturb_rate: float = 0.08,
    out_prefix: str = "benchmark",
    auto_unjam: bool = False,
) -> None:
    model = aa.build_model()
    graph = aa.build_assembly_graph(model)

    profiles: list[tuple[str, dict[str, Any]]] = []
    if include_clean:
        profiles.append(("clean", {"probs": {}}))
    profiles.append(
        (
            f"noisy_{slip_rate}_{stall_rate}_{perturb_rate}",
            {
                "probs": {
                    "grasp_slip": slip_rate,
                    "gripper_stall": stall_rate,
                    "block_perturbation": perturb_rate,
                }
            },
        )
    )

    rows: list[dict[str, Any]] = []
    run_idx = 0

    for bp_path in blueprints:
        for prof_name, prof_cfg in profiles:
            run_seeds = [0] if prof_name == "clean" else seeds
            for seed in run_seeds:
                run_idx += 1
                print(f"\n=== BENCHMARK {run_idx}: bp={bp_path} | profile={prof_name} | seed={seed} ===")
                sim_post("/reset")
                sim_post("/blueprint", {"path": bp_path})
                sim_post("/fault_profile", {**prof_cfg, "seed": seed})

                world = sim_get("/state")
                total_slots = len(world.get("blueprint", []))
                init_state = make_initial_state("Build the target blueprint and recover from any faults.", world)
                config = {"configurable": {"thread_id": f"bench_{run_idx}"}, "recursion_limit": 1600}

                t0 = time.time()
                waves = 0
                arm_actions = 0
                faults = 0
                operator_interventions = 0
                status = "completed"
                stream_input: Any = init_state

                try:
                    while True:
                        for update in graph.stream(stream_input, config=config, stream_mode="updates"):
                            for node_name, delta in update.items():
                                if not isinstance(delta, dict):
                                    continue
                                if node_name == "verify_wave":
                                    waves += 1
                                    hist = delta.get("executed_history") or []
                                    if hist:
                                        arm_actions = len(hist)
                                    faults += len(delta.get("wave_failures") or [])

                        intr = aa.get_interrupt_payload(graph, config)
                        if intr is None:
                            break

                        reason = intr.get("reason", "deadlock")
                        if not auto_unjam:
                            status = f"escalated:{reason}"
                            break

                        if operator_interventions >= 10:
                            status = f"max_interventions:{reason}"
                            break

                        # Simulated operator: unjam any jammed arms and resume
                        cur_world = sim_get("/state")
                        unjammed = []
                        for aid, info in (cur_world.get("arms") or {}).items():
                            if info.get("jammed"):
                                sim_post("/fault", {"type": "unjam_arm", "arm": aid})
                                unjammed.append(aid)
                        if unjammed:
                            time.sleep(0.15)
                        operator_interventions += 1
                        print(f"  [AUTO-UNJAM #{operator_interventions}] Cleared {unjammed or 'none'} ({reason}) -> resuming")
                        stream_input = Command(resume="retry")

                except Exception as exc:
                    status = f"error:{exc}"

                elapsed = round(time.time() - t0, 2)
                final_world = sim_get("/state")
                verified = sum(1 for s in final_world.get("blueprint", []) if s.get("status") == "verified")
                completed = verified == total_slots
                if not completed and status == "completed":
                    status = "incomplete"

                row = {
                    "blueprint": Path(bp_path).stem,
                    "profile": prof_name,
                    "seed": seed,
                    "completed": completed,
                    "autonomous": completed and operator_interventions == 0,
                    "operator_interventions": operator_interventions,
                    "verified_slots": verified,
                    "total_slots": total_slots,
                    "waves": waves,
                    "arm_actions": arm_actions,
                    "faults_injected": faults,
                    "mean_xy_err_mm": compute_mean_xy_error_mm(final_world),
                    "wall_time_s": elapsed,
                    "status": status,
                }
                rows.append(row)
                print(f"  -> {row}")

    # Export CSV & JSON
    csv_path = f"{out_prefix}.csv"
    json_path = f"{out_prefix}.json"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)

    # Print summary
    comp_rate = (sum(1 for r in rows if r["completed"]) / len(rows) * 100.0) if rows else 0.0
    auto_rate = (sum(1 for r in rows if r["autonomous"]) / len(rows) * 100.0) if rows else 0.0
    avg_int = (sum(r["operator_interventions"] for r in rows) / len(rows)) if rows else 0.0
    print("\n================ BENCHMARK SUMMARY ================")
    print(
        f"Episodes: {len(rows)} | Completed: {comp_rate:.1f}% | Autonomous: {auto_rate:.1f}% "
        f"| Avg Interventions: {avg_int:.2f} | Exported: {csv_path}, {json_path}"
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Arm Assembly Live HUD & Stress Benchmark")
    parser.add_argument("--mode", choices=["hud", "benchmark"], default="hud")
    parser.add_argument("--blueprint", default="blueprints/base4.json", help="Initial blueprint for HUD mode")
    parser.add_argument("--blueprints", nargs="+", default=["blueprints/base4.json", "blueprints/stairs6.json"], help="Blueprints for benchmark mode")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44], help="Random seeds for noisy benchmark runs")
    parser.add_argument("--no-clean", action="store_true", help="Skip clean baseline run in benchmark mode")
    parser.add_argument("--slip", type=float, default=0.12)
    parser.add_argument("--stall", type=float, default=0.12)
    parser.add_argument("--perturb", type=float, default=0.08)
    parser.add_argument("--out", default="benchmark_results", help="Output filename prefix for CSV/JSON")
    parser.add_argument("--auto-unjam", action="store_true", help="Simulate operator unjam + retry on interrupt()")
    args = parser.parse_args()

    if args.mode == "hud":
        AssemblyHUD(args.blueprint).run()
    else:
        run_benchmark(
            blueprints=args.blueprints,
            seeds=args.seeds,
            include_clean=not args.no_clean,
            slip_rate=args.slip,
            stall_rate=args.stall,
            perturb_rate=args.perturb,
            out_prefix=args.out,
            auto_unjam=args.auto_unjam,
        )


if __name__ == "__main__":
    main()