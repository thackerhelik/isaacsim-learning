import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import requests

BASE_DIR = Path(__file__).resolve().parent
BLUEPRINTS_DIR = BASE_DIR / "blueprints"
SIM_URL = "http://127.0.0.1:8000"

COLUMNS = [
    ("nw", "NW (arm_4: yellow)", 0, 0),
    ("ne", "NE (arm_3: green)", 0, 1),
    ("sw", "SW (arm_1: red)", 1, 0),
    ("se", "SE (arm_2: blue)", 1, 1),
]
COL_OWNER_COLOR = {"sw": "red", "se": "blue", "ne": "green", "nw": "yellow"}
RING_INDEX = {"red": 0, "blue": 1, "green": 2, "yellow": 3}

PALETTE = {
    "red": "#e54238",
    "blue": "#388ff0",
    "green": "#33c26b",
    "yellow": "#f2bd29",
    None: "#2a3140",
}
MAX_PER_COLOR = 3


class BlueprintEditor:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("4-Arm Assembly Blueprint Designer (2x2x3)")
        self.root.configure(bg="#181c24")

        self.selected_color: str | None = "red"
        # grid[layer][col] = color or None
        self.grid: dict[int, dict[str, str | None]] = {
            layer: {c: None for c, _, _, _ in COLUMNS} for layer in (1, 2, 3)
        }
        self.buttons: dict[tuple[int, str], tk.Button] = {}

        self._build_ui()
        self._load_default()

    def _build_ui(self) -> None:
        top = tk.Frame(self.root, bg="#181c24", pady=8, padx=12)
        top.pack(fill="x")

        tk.Label(top, text="Blueprint Name:", fg="#dce3ef", bg="#181c24", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.name_var = tk.StringVar(value="custom_shape")
        tk.Entry(top, textvariable=self.name_var, width=20, font=("Segoe UI", 10)).pack(side="left", padx=8)

        tk.Button(top, text="Load JSON", command=self.load_json, bg="#334155", fg="white", relief="flat", padx=8).pack(side="left", padx=4)
        tk.Button(top, text="Save JSON", command=self.save_json, bg="#2563eb", fg="white", relief="flat", padx=8).pack(side="left", padx=4)
        tk.Button(top, text="Send to Sim", command=self.send_to_sim, bg="#059669", fg="white", relief="flat", padx=8).pack(side="left", padx=4)
        tk.Button(top, text="Clear All", command=self.clear_all, bg="#7f1d1d", fg="white", relief="flat", padx=8).pack(side="right")

        # Palette selector
        pal = tk.Frame(self.root, bg="#181c24", pady=6, padx=12)
        pal.pack(fill="x")
        tk.Label(pal, text="Brush:", fg="#dce3ef", bg="#181c24", font=("Segoe UI", 10, "bold")).pack(side="left", padx=(0, 8))
        self.brush_btns: dict[str | None, tk.Button] = {}
        for color, label in [
            ("red", "Red (arm_1)"),
            ("blue", "Blue (arm_2)"),
            ("green", "Green (arm_3)"),
            ("yellow", "Yellow (arm_4)"),
            (None, "Eraser"),
        ]:
            btn = tk.Button(
                pal,
                text=label,
                bg=PALETTE[color],
                fg="#111" if color == "yellow" else "white",
                font=("Segoe UI", 9, "bold"),
                relief="raised",
                padx=10,
                pady=4,
                command=lambda c=color: self.select_color(c),
            )
            btn.pack(side="left", padx=4)
            self.brush_btns[color] = btn

        # Three side-by-side 2x2 grids for Layers 1, 2, 3
        layers_frame = tk.Frame(self.root, bg="#181c24", pady=10, padx=12)
        layers_frame.pack()

        for layer in (1, 2, 3):
            lf = tk.LabelFrame(
                layers_frame,
                text=f" Layer {layer} (z={0.025 + (layer - 1) * 0.05:.3f}m) ",
                fg="#cbd5e1",
                bg="#1e2430",
                font=("Segoe UI", 10, "bold"),
                padx=10,
                pady=10,
            )
            lf.pack(side="left", padx=8)
            for col, title, r, c in COLUMNS:
                btn = tk.Button(
                    lf,
                    text=f"{col.upper()}\n(empty)",
                    width=13,
                    height=4,
                    bg=PALETTE[None],
                    fg="#cbd5e1",
                    font=("Segoe UI", 9, "bold"),
                    command=lambda l=layer, k=col: self.paint_cell(l, k),
                )
                btn.grid(row=r, column=c, padx=5, pady=5)
                btn.bind("<Button-3>", lambda _e, l=layer, k=col: self.erase_cell(l, k))
                self.buttons[(layer, col)] = btn

        self.status_var = tk.StringVar(value="")
        tk.Label(
            self.root,
            textvariable=self.status_var,
            fg="#93c5fd",
            bg="#11151d",
            font=("Consolas", 9),
            anchor="w",
            padx=12,
            pady=8,
        ).pack(fill="x", side="bottom")

        self.select_color("red")

    def select_color(self, color: str | None) -> None:
        self.selected_color = color
        for c, btn in self.brush_btns.items():
            btn.configure(bd=4 if c == color else 1)

    def _color_counts(self) -> dict[str, int]:
        counts = {"red": 0, "blue": 0, "green": 0, "yellow": 0}
        for layer in (1, 2, 3):
            for val in self.grid[layer].values():
                if val in counts:
                    counts[val] += 1
        return counts

    def paint_cell(self, layer: int, col: str) -> None:
        color = self.selected_color
        if color is None:
            self.erase_cell(layer, col)
            return
        if layer > 1 and self.grid[layer - 1][col] is None:
            messagebox.showwarning("Floating Block", f"Place a block on {col.upper()} Layer {layer - 1} first.")
            return

        counts = self._color_counts()
        prev = self.grid[layer][col]
        if prev != color and counts[color] >= MAX_PER_COLOR:
            messagebox.showwarning("Supply Limit", f"Each arm only has {MAX_PER_COLOR} {color} blocks in its bin.")
            return

        self.grid[layer][col] = color
        self._refresh()

    def erase_cell(self, layer: int, col: str) -> None:
        for l in range(layer, 4):
            self.grid[l][col] = None
        self._refresh()

    def clear_all(self) -> None:
        for l in (1, 2, 3):
            for c in self.grid[l]:
                self.grid[l][c] = None
        self._refresh()

    def _refresh(self) -> None:
        counts = self._color_counts()
        hops_1 = 0
        hops_2 = 0
        total = 0

        for layer in (1, 2, 3):
            for col, _, _, _ in COLUMNS:
                val = self.grid[layer][col]
                btn = self.buttons[(layer, col)]
                if val is None:
                    btn.configure(text=f"{col.upper()}\n(empty)", bg=PALETTE[None], fg="#94a3b8")
                else:
                    total += 1
                    owner_col = COL_OWNER_COLOR[col]
                    diff = abs(RING_INDEX[val] - RING_INDEX[owner_col])
                    hops = min(diff, 4 - diff)
                    if hops == 1:
                        hops_1 += 1
                    elif hops == 2:
                        hops_2 += 1
                    hop_tag = "local" if hops == 0 else f"{hops}-hop"
                    btn.configure(
                        text=f"{col.upper()} ({hop_tag})\n{val.upper()}",
                        bg=PALETTE[val],
                        fg="#111" if val == "yellow" else "white",
                    )

        spares = {k: MAX_PER_COLOR - v for k, v in counts.items()}
        self.status_var.set(
            f"Blocks: {total} | Relays: {hops_1}x 1-hop, {hops_2}x 2-hop diagonal | "
            f"Spares left -> R:{spares['red']} B:{spares['blue']} G:{spares['green']} Y:{spares['yellow']}"
        )

    def build_blueprint_dict(self) -> dict:
        slots = []
        for layer in (1, 2, 3):
            for col in ("sw", "se", "ne", "nw"):
                color = self.grid[layer][col]
                if color is not None:
                    slots.append(
                        {
                            "slot_id": f"{col}_L{layer}",
                            "column": col,
                            "layer": layer,
                            "color": color,
                            "depends_on": None if layer == 1 else f"{col}_L{layer - 1}",
                        }
                    )
        return {
            "name": self.name_var.get().strip() or "custom_shape",
            "description": "Custom blueprint created with blueprint_editor.py",
            "arms_required": 4,
            "slots": slots,
        }

    def _load_blueprint_dict(self, bp: dict) -> None:
        self.clear_all()
        self.name_var.set(bp.get("name", "custom_shape"))
        for slot in bp.get("slots", []):
            layer = int(slot["layer"])
            col = slot["column"]
            if layer in self.grid and col in self.grid[layer]:
                self.grid[layer][col] = slot["color"]
        self._refresh()

    def _load_default(self) -> None:
        default_path = BLUEPRINTS_DIR / "tower8.json"
        if default_path.exists():
            self._load_blueprint_dict(json.loads(default_path.read_text(encoding="utf-8")))
        else:
            self._refresh()

    def load_json(self) -> None:
        path = filedialog.askopenfilename(initialdir=str(BLUEPRINTS_DIR), filetypes=[("JSON", "*.json")])
        if not path:
            return
        self._load_blueprint_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save_json(self) -> None:
        BLUEPRINTS_DIR.mkdir(exist_ok=True)
        bp = self.build_blueprint_dict()
        if not bp["slots"]:
            messagebox.showwarning("Empty Blueprint", "Place at least one block before saving.")
            return
        out = BLUEPRINTS_DIR / f"{bp['name']}.json"
        out.write_text(json.dumps(bp, indent=2), encoding="utf-8")
        messagebox.showinfo("Saved", f"Saved blueprint to:\n{out}")

    def send_to_sim(self) -> None:
        bp = self.build_blueprint_dict()
        if not bp["slots"]:
            messagebox.showwarning("Empty Blueprint", "Place at least one block first.")
            return
        try:
            resp = requests.post(f"{SIM_URL}/blueprint", json={"blueprint": bp}, timeout=3)
            resp.raise_for_status()
            messagebox.showinfo("Sent", f"Loaded '{bp['name']}' into running MuJoCo workcell.")
        except Exception as exc:
            messagebox.showerror("Connection Error", f"Could not reach {SIM_URL}:\n{exc}")


if __name__ == "__main__":
    root = tk.Tk()
    BlueprintEditor(root)
    root.mainloop()