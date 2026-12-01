"""
SignLearn - Data Studio (desktop app)
---------------------------------------
One window that replaces BOTH collect_landmarks.py and collect_dynamic.py.
Live camera with hand landmarks, big buttons, a counter per sign, undo.

RUN (in venv_collect, from the same folder as dynamic_config.py):
    python collect_gui.py

Tkinter comes with Python on Windows, so nothing extra to install.
(mediapipe 0.10.14 and opencv-python are already in venv_collect.)

TWO MODES
  Still sign   - one hand pose (A, B, 1, 2, ...). Saved into
                 landmarks_data_<category>.csv, the SAME file and columns
                 collect_landmarks.py used, so train_model.py works unchanged.
                 "Save sample" takes one snapshot; "Burst x10" takes 10 in a
                 second (move your hand a little while it runs).
  Moving sign  - a 1.5 s clip (J, Z, Hello...). 2 s countdown, then it records.
                 Saved into dynamic_data/<label>/<time>.npy, the SAME as
                 collect_dynamic.py, so train_dynamic.py works unchanged.

KEYS (when you are not typing in the label box)
    Space = Save sample / Record clip      B = Burst x10      U = Undo last
"""

import csv
import os
import sys
import time
from collections import Counter

import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
import mediapipe as mp

try:
    from dynamic_config import SEQ_LEN, SAMPLE_HZ, MAX_HANDS, FEATURES, DATA_DIR
except ImportError:
    # dynamic_config.py is missing: use the same defaults so the app still opens.
    print("NOTE: dynamic_config.py not found next to collect_gui.py - using default settings.")
    SEQ_LEN, SAMPLE_HZ, MAX_HANDS, DATA_DIR = 30, 20, 2, "dynamic_data"
    FEATURES = MAX_HANDS * 21 * 3

# Saved data goes next to this script - or next to the .exe once built with PyInstaller
# (inside an .exe, __file__ points into a hidden temporary folder).
if getattr(sys, "frozen", False):
    BASE = os.path.dirname(sys.executable)
else:
    BASE = os.path.dirname(os.path.abspath(__file__))
DYN_DIR = os.path.join(BASE, DATA_DIR)

CATEGORIES = ["alphabet", "number", "word"]
CSV_HEADER = ["label"] + [f"h{h}_{a}{i}" for h in range(MAX_HANDS) for i in range(21) for a in "xyz"]

GET_READY_SECONDS = 2.0
MIN_HAND_FRACTION = 0.6        # a moving clip with hands in fewer snapshots is rejected
BURST_COUNT = 10
BURST_GAP = 0.1                # seconds between burst samples
BURST_TIMEOUT = 5.0            # give up a burst if no hand shows up for this long
VIEW_W, VIEW_H = 640, 480

# Same look as the website
BG, CARD, INK, MUTED = "#EAF4FF", "#FFFFFF", "#2D2A4A", "#7B84AC"
PINK, PINK_D, PURPLE, MINT, YELLOW, CORAL = "#FF6FA5", "#E8548A", "#8C7AE6", "#4ECDC4", "#FFC93C", "#FF7A6B"

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


# ---------------------------------------------------------------
# Storage (no GUI in here)
# ---------------------------------------------------------------

def csv_path(category):
    return os.path.join(BASE, f"landmarks_data_{category}.csv")


def load_rows(category):
    """Existing still samples as [label, 126 floats]."""
    path = csv_path(category)
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)                       # header
        for r in reader:
            if len(r) == len(CSV_HEADER):
                rows.append([r[0]] + [float(v) for v in r[1:]])
    return rows


def append_row(category, row):
    path = csv_path(category)
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(CSV_HEADER)
        w.writerow(row)


def rewrite_rows(category, rows):
    with open(csv_path(category), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        w.writerows(rows)


def clip_files(label):
    folder = os.path.join(DYN_DIR, label)
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.endswith(".npy"))


def dynamic_counts():
    counts = {}
    if os.path.isdir(DYN_DIR):
        for lab in sorted(os.listdir(DYN_DIR)):
            if os.path.isdir(os.path.join(DYN_DIR, lab)):
                counts[lab] = len(clip_files(lab))
    return counts


def save_clip(label, clip):
    folder = os.path.join(DYN_DIR, label)
    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, f"{int(time.time() * 1000)}.npy"), np.array(clip, dtype=np.float32))


def delete_last_clip(label):
    files = clip_files(label)
    if not files:
        return False
    os.remove(os.path.join(DYN_DIR, label, files[-1]))
    return True


def hands_to_vector(hands):
    """126 values: hand 1 then hand 2, a missing hand padded with zeros."""
    vec = []
    for h in range(MAX_HANDS):
        if h < len(hands):
            for lm in hands[h].landmark:
                vec += [lm.x, lm.y, lm.z]
        else:
            vec += [0.0] * (21 * 3)
    return vec


# ---------------------------------------------------------------
# The app
# ---------------------------------------------------------------

class DataStudio:
    def __init__(self, root):
        self.root = root
        root.title("SignLearn - Data Studio")
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.mode = tk.StringVar(value="still")
        self.category = tk.StringVar(value="alphabet")
        self.label = tk.StringVar()
        self.cam_index = tk.StringVar(value="0")

        self.rows = load_rows(self.category.get())     # still samples of the chosen category
        self.cap = None
        self.hands = mp_hands.Hands(static_image_mode=False, max_num_hands=MAX_HANDS,
                                    min_detection_confidence=0.6, min_tracking_confidence=0.5)

        # live state
        self.vec = [0.0] * FEATURES
        self.num_hands = 0
        self.photo = None
        # burst
        self.burst_left = 0
        self.burst_next = 0.0
        self.burst_deadline = 0.0
        # moving clip: idle -> countdown -> recording -> idle
        self.state = "idle"
        self.state_start = 0.0
        self.next_sample = 0.0
        self.clip, self.hands_seen = [], 0

        self.build_ui()
        self.open_camera()
        self.refresh_counts()
        self.on_mode_change()
        self.tick()

    # ---------- UI ----------

    def build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground="#F5F9FF", padding=4)
        style.configure("Treeview", rowheight=24, font=("Segoe UI", 10), background=CARD, fieldbackground=CARD)
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
        style.configure("Pink.Horizontal.TProgressbar", troughcolor="#F0F4FC", background=PINK)

        left = tk.Frame(self.root, bg=BG)
        left.grid(row=0, column=0, padx=(18, 9), pady=18, sticky="n")

        self.view = tk.Label(left, bg="#1d1b33", width=VIEW_W, height=VIEW_H, bd=0)
        self.view.pack()
        self.view.configure(image=self.blank_photo(), width=VIEW_W, height=VIEW_H)

        self.status = tk.Label(left, text="", bg=BG, fg=INK, font=("Segoe UI", 12, "bold"),
                               anchor="w", wraplength=VIEW_W, justify="left")
        self.status.pack(fill="x", pady=(10, 0))
        self.hand_info = tk.Label(left, text="", bg=BG, fg=MUTED, font=("Segoe UI", 10), anchor="w")
        self.hand_info.pack(fill="x")

        right = tk.Frame(self.root, bg=CARD, bd=0, highlightthickness=3,
                         highlightbackground="#C9DEF7", highlightcolor="#C9DEF7")
        right.grid(row=0, column=1, padx=(9, 18), pady=18, sticky="ns")
        pad = {"padx": 16}

        tk.Label(right, text="Data Studio", bg=CARD, fg=PINK_D, font=("Segoe UI", 18, "bold")).pack(anchor="w", pady=(10, 0), **pad)
        tk.Label(right, text="record signs for SignLearn", bg=CARD, fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w", **pad)

        tk.Label(right, text="What are you recording?", bg=CARD, fg=PURPLE, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 2), **pad)
        mrow = tk.Frame(right, bg=CARD)
        mrow.pack(fill="x", **pad)
        for text, val in (("Still sign", "still"), ("Moving sign", "moving")):
            tk.Radiobutton(mrow, text=text, value=val, variable=self.mode, command=self.on_mode_change,
                           bg=CARD, activebackground=CARD, fg=INK, selectcolor="#F1EDFF",
                           font=("Segoe UI", 10, "bold"), indicatoron=False, padx=12, pady=6, bd=0,
                           relief="flat").pack(side="left", padx=(0, 8))

        self.cat_row = tk.Frame(right, bg=CARD)
        self.cat_row.pack(fill="x", pady=(8, 0), **pad)
        tk.Label(self.cat_row, text="Category", bg=CARD, fg=PURPLE, font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.cat_box = ttk.Combobox(self.cat_row, textvariable=self.category, values=CATEGORIES, state="readonly")
        self.cat_box.pack(fill="x", pady=(2, 0))
        self.cat_box.bind("<<ComboboxSelected>>", self.on_category_change)

        self.label_title = tk.Label(right, text="Sign label (type it, or pick from the list)", bg=CARD, fg=PURPLE,
                                    font=("Segoe UI", 10, "bold"))
        self.label_title.pack(anchor="w", pady=(8, 2), **pad)
        self.label_box = ttk.Combobox(right, textvariable=self.label, font=("Segoe UI", 12))
        self.label_box.pack(fill="x", **pad)
        self.label_box.bind("<Return>", lambda e: self.root.focus_set())
        self.label_box.bind("<<ComboboxSelected>>", lambda e: self.root.focus_set())

        self.main_btn = tk.Button(right, text="", command=self.on_main_action, bg=PINK, fg="white",
                                  activebackground=PINK_D, activeforeground="white", relief="flat", bd=0,
                                  font=("Segoe UI", 13, "bold"), pady=8, cursor="hand2", takefocus=0)
        self.main_btn.pack(fill="x", pady=(12, 0), **pad)

        self.burst_btn = tk.Button(right, text=f"Burst x{BURST_COUNT}   (B)", command=self.start_burst, bg=PURPLE,
                                   fg="white", activebackground="#6E5AC7", activeforeground="white",
                                   relief="flat", bd=0, font=("Segoe UI", 11, "bold"), pady=7, cursor="hand2", takefocus=0)
        self.burst_btn.pack(fill="x", pady=(8, 0), **pad)

        self.undo_btn = tk.Button(right, text="Undo last   (U)", command=self.undo_last, bg="#F5F9FF", fg=CORAL,
                                  activebackground="#FFE9E6", relief="flat", bd=0,
                                  font=("Segoe UI", 10, "bold"), pady=6, cursor="hand2", takefocus=0)
        self.undo_btn.pack(fill="x", pady=(8, 0), **pad)

        self.progress = ttk.Progressbar(right, style="Pink.Horizontal.TProgressbar", maximum=100)
        self.progress.pack(fill="x", pady=(8, 0), **pad)

        tk.Label(right, text="Saved so far (click a row to use it)", bg=CARD, fg=PURPLE,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 2), **pad)
        tf = tk.Frame(right, bg=CARD)
        tf.pack(fill="both", expand=True, **pad)
        self.tree = ttk.Treeview(tf, columns=("label", "count"), show="headings", height=4)
        self.tree.heading("label", text="Sign")
        self.tree.heading("count", text="Samples")
        self.tree.column("label", width=150)
        self.tree.column("count", width=80, anchor="e")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self.on_tree_pick)
        self.total_lbl = tk.Label(right, text="", bg=CARD, fg=MUTED, font=("Segoe UI", 10))
        self.total_lbl.pack(anchor="w", pady=(4, 0), **pad)

        crow = tk.Frame(right, bg=CARD)
        crow.pack(fill="x", pady=(6, 10), **pad)
        tk.Label(crow, text="Camera", bg=CARD, fg=MUTED, font=("Segoe UI", 10)).pack(side="left")
        cam = ttk.Combobox(crow, textvariable=self.cam_index, values=["0", "1", "2", "3"], width=4, state="readonly")
        cam.pack(side="left", padx=6)
        cam.bind("<<ComboboxSelected>>", lambda e: (self.open_camera(), self.root.focus_set()))

        self.root.bind("<space>", lambda e: self.key_action(self.on_main_action))
        self.root.bind("<b>", lambda e: self.key_action(self.start_burst))
        self.root.bind("<u>", lambda e: self.key_action(self.undo_last))
        self.root.bind("<B>", lambda e: self.key_action(self.start_burst))
        self.root.bind("<U>", lambda e: self.key_action(self.undo_last))

    def blank_photo(self):
        self._blank = tk.PhotoImage(width=1, height=1)
        return self._blank

    def key_action(self, fn):
        """Keyboard shortcuts must not fire while typing in a box."""
        focus = self.root.focus_get()
        if isinstance(focus, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return
        fn()

    def set_status(self, text, kind="info"):
        color = {"ok": "#1F9D8F", "bad": CORAL, "info": INK}[kind]
        self.status.configure(text=text, fg=color)

    # ---------- camera ----------

    def open_camera(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(int(self.cam_index.get()))
        if not self.cap.isOpened():
            self.set_status("Could not open the camera. Close other apps using it, or try another camera number.", "bad")

    # ---------- modes / lists ----------

    def current_label(self):
        return self.label.get().strip()

    def on_mode_change(self):
        moving = self.mode.get() == "moving"
        if moving:
            # a moving sign has no category and no burst
            self.cat_row.pack_forget()
            self.burst_btn.pack_forget()
            self.main_btn.configure(text="Record clip   (Space)")
        else:
            self.cat_row.pack(fill="x", pady=(8, 0), padx=16, before=self.label_title)
            self.burst_btn.pack(fill="x", pady=(8, 0), padx=16, after=self.main_btn)
            self.main_btn.configure(text="Save sample   (Space)")
        self.cancel_activity()
        self.refresh_counts()
        self.set_status("Moving sign: press Record, then do the whole movement during REC (about 1.5 seconds)."
                        if moving else "Still sign: show your hand, then press Save sample.")

    def on_category_change(self, _event=None):
        self.rows = load_rows(self.category.get())
        self.refresh_counts()
        self.root.focus_set()

    def refresh_counts(self):
        if self.mode.get() == "moving":
            counts = dynamic_counts()
        else:
            counts = Counter(r[0] for r in self.rows)
        self.tree.delete(*self.tree.get_children())
        for lab in sorted(counts, key=str):
            self.tree.insert("", "end", values=(lab, counts[lab]))
        self.label_box.configure(values=sorted(counts, key=str))
        unit = "clips" if self.mode.get() == "moving" else "samples"
        self.total_lbl.configure(text=f"Total: {sum(counts.values())} {unit} across {len(counts)} signs")

    def on_tree_pick(self, _event=None):
        sel = self.tree.selection()
        if sel:
            self.label.set(str(self.tree.item(sel[0], "values")[0]))

    # ---------- actions ----------

    def on_main_action(self):
        if self.mode.get() == "moving":
            self.start_clip()
        else:
            self.save_sample()

    def need_label(self):
        if not self.current_label():
            self.set_status("Type a sign label first (for example A or Hello).", "bad")
            self.label_box.focus_set()
            return False
        return True

    def cancel_activity(self):
        self.burst_left = 0
        self.state = "idle"
        self.progress["value"] = 0

    def save_sample(self, quiet=False):
        """Saves the current hand pose. Returns True if saved."""
        if not self.need_label():
            return False
        if self.num_hands == 0:
            if not quiet:
                self.set_status("No hand detected - move your hand into the picture and try again.", "bad")
            return False
        label = self.current_label()
        row = [label] + list(self.vec)
        try:
            append_row(self.category.get(), row)
        except PermissionError:
            self.burst_left = 0
            self.set_status(f"Cannot write {os.path.basename(csv_path(self.category.get()))} - close it in Excel "
                            "or any other program, then try again.", "bad")
            return False
        self.rows.append(row)
        n = sum(1 for r in self.rows if r[0] == label)
        if not quiet:
            self.set_status(f"Saved sample #{n} for '{label}' ({self.num_hands} hand(s)).", "ok")
        self.refresh_counts()
        return True

    def start_burst(self):
        if self.mode.get() != "still" or not self.need_label():
            return
        self.burst_left = BURST_COUNT
        self.burst_next = time.time()
        self.burst_deadline = time.time() + BURST_TIMEOUT
        self.set_status(f"Burst: keep your hand in view and move it a little... (0/{BURST_COUNT})")

    def start_clip(self):
        if self.state != "idle" or not self.need_label():
            return
        self.state, self.state_start = "countdown", time.time()
        self.set_status("Get ready...")

    def undo_last(self):
        label = self.current_label()
        if not label:
            self.set_status("Type or pick the sign label you want to undo.", "bad")
            return
        if self.mode.get() == "moving":
            ok = delete_last_clip(label)
        else:
            idx = next((i for i in range(len(self.rows) - 1, -1, -1) if self.rows[i][0] == label), None)
            ok = idx is not None
            if ok:
                removed = self.rows.pop(idx)
                try:
                    rewrite_rows(self.category.get(), self.rows)
                except PermissionError:
                    self.rows.insert(idx, removed)
                    self.set_status("Cannot change the CSV file - close it in Excel first.", "bad")
                    return
        self.set_status(f"Removed the last sample of '{label}'." if ok else f"Nothing to undo for '{label}'.",
                        "ok" if ok else "bad")
        self.refresh_counts()

    # ---------- main loop ----------

    def tick(self):
        frame = None
        if self.cap is not None and self.cap.isOpened():
            ok, frame = self.cap.read()
            if not ok:
                frame = None

        if frame is not None:
            frame = cv2.flip(frame, 1)                         # mirror, same as the old scripts
            results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hands = list(results.multi_hand_landmarks) if results.multi_hand_landmarks else []
            self.num_hands = len(hands)
            self.vec = hands_to_vector(hands)
            for hl in hands:
                mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

            now = time.time()
            self.step_burst(now)
            self.step_clip(now, frame)
            self.show(frame)
            self.hand_info.configure(text=f"Hands detected: {self.num_hands}")

        self.root.after(10, self.tick)

    def step_burst(self, now):
        if self.burst_left <= 0:
            return
        if now > self.burst_deadline:
            self.burst_left = 0
            self.progress["value"] = 0
            self.set_status("Burst stopped - no hand detected for a while.", "bad")
            return
        if now >= self.burst_next and self.save_sample(quiet=True):
            self.burst_left -= 1
            done = BURST_COUNT - self.burst_left
            self.burst_next = now + BURST_GAP
            self.burst_deadline = now + BURST_TIMEOUT
            self.progress["value"] = done / BURST_COUNT * 100
            if self.burst_left == 0:
                n = sum(1 for r in self.rows if r[0] == self.current_label())
                self.set_status(f"Burst done: {BURST_COUNT} samples saved. '{self.current_label()}' now has {n}.", "ok")
                self.progress["value"] = 0
            else:
                self.set_status(f"Burst: {done}/{BURST_COUNT}")

    def step_clip(self, now, frame):
        if self.state == "countdown":
            remaining = GET_READY_SECONDS - (now - self.state_start)
            if remaining <= 0:
                self.state, self.next_sample, self.clip, self.hands_seen = "recording", now, [], 0
                self.set_status("Recording - do the whole movement now!")
            else:
                self.progress["value"] = 0
                cv2.putText(frame, f"Get ready... {remaining:.1f}", (150, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 200, 255), 3)

        elif self.state == "recording":
            if now >= self.next_sample:
                self.clip.append(list(self.vec))
                self.hands_seen += 1 if self.num_hands else 0
                self.next_sample += 1.0 / SAMPLE_HZ
            self.progress["value"] = len(self.clip) / SEQ_LEN * 100
            cv2.circle(frame, (28, 36), 11, (0, 0, 255), -1)
            cv2.putText(frame, f"REC {len(self.clip)}/{SEQ_LEN}", (50, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            if len(self.clip) >= SEQ_LEN:
                frac = self.hands_seen / SEQ_LEN
                label = self.current_label()
                if frac >= MIN_HAND_FRACTION:
                    save_clip(label, self.clip)
                    self.set_status(f"Saved clip #{len(clip_files(label))} for '{label}'. Press Space to record another.", "ok")
                else:
                    self.set_status(f"Rejected - your hand was visible in only {frac * 100:.0f}% of the clip. Try again.", "bad")
                self.state = "idle"
                self.progress["value"] = 0
                self.refresh_counts()

    def show(self, frame):
        h, w = frame.shape[:2]
        scale = min(VIEW_W / w, VIEW_H / h)
        if scale != 1:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # PPM bytes go straight into Tk - no Pillow needed.
        self.photo = tk.PhotoImage(width=w, height=h, data=b"P6 %d %d 255\n" % (w, h) + rgb.tobytes(), format="PPM")
        self.view.configure(image=self.photo, width=w, height=h)

    def on_close(self):
        if self.cap is not None:
            self.cap.release()
        self.hands.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    DataStudio(root)
    root.mainloop()


if __name__ == "__main__":
    main()
