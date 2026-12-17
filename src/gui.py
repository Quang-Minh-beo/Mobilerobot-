"""
Giao diện người dùng Desktop (RestaurantApp) bằng Tkinter, ttk và Matplotlib (FigureCanvasTkAgg).

Nguyên tắc kiến trúc bắt buộc:
1. TÁCH BIỆT HOÀN TOÀN LOGIC THUẬT TOÁN: GUI tuyệt đối KHÔNG chứa bất kỳ phép tính động học,
   A*, Dijkstra, DWA, ray casting, kiểm tra va chạm hay phân công đơn hàng nào.
2. Mọi tương tác của người dùng chỉ gọi API lệnh công khai của Simulation; mọi dữ liệu hiển thị
   chỉ đọc từ simulation.get_snapshot() và hình học tĩnh thống nhất của Restaurant.
3. Tái sử dụng Matplotlib Artists (set_data, set_xy, set_offsets, set_visible, set_facecolor),
   tuyệt đối không gọi ax.clear() mỗi chu kỳ; giới hạn tần số vẽ <= 10 Hz (canvas) và <= 5 Hz (bảng).
4. An toàn Manual Mode: dừng lệnh Manual ngay lập tức khi nhả phím (<KeyRelease>), mất tiêu điểm
   cửa sổ (<FocusOut>), đổi robot đang chọn hoặc chuyển từ MANUAL sang AUTO.
"""

from __future__ import annotations

import math
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Optional

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np

import config
from src.models import PlannerType, RobotMode, RobotStatus
from src.simulation import Simulation


class RestaurantApp:
    """Ứng dụng giao diện trực quan 3 khung nhìn cho Hệ thống Robot Tự hành Phục vụ Nhà hàng."""

    TABLE_STATE_COLORS: dict[str, str] = {
        "IDLE": config.TABLE_COLOR_IDLE,
        "WAITING": config.TABLE_COLOR_WAITING,
        "SERVING": config.TABLE_COLOR_SERVING,
        "SERVED": config.TABLE_COLOR_SERVED,
    }

    TABLE_STATE_LABELS_VI: dict[str, str] = {
        "IDLE": "Rảnh",
        "WAITING": "Chờ phục vụ",
        "SERVING": "Đang phục vụ",
        "SERVED": "Đã phục vụ",
    }

    def __init__(self, root: tk.Tk, simulation: Simulation) -> None:
        self.root: tk.Tk = root
        self.sim: Simulation = simulation

        self.root.title("Hệ thống Mô phỏng Robot Tự hành Phục vụ Nhà hàng (30 × 24 m)")
        self.root.geometry(f"{config.WINDOW_WIDTH}x{config.WINDOW_HEIGHT}")
        self.root.minsize(1240, 760)

        # Quản lý vòng lặp đơn luồng Tkinter.after() và giới hạn tần số render
        self._after_id: Optional[str] = None
        self._closing: bool = False
        self._last_canvas_render_wall: float = 0.0
        self._last_info_render_wall: float = 0.0
        self._canvas_interval_sec: float = 1.0 / max(1.0, config.RENDER_MAX_HZ)
        self._info_interval_sec: float = 1.0 / max(1.0, config.INFO_MAX_HZ)
        self._syncing_controls: bool = False

        # Tập phím mũi tên đang giữ cho chế độ Manual
        self._pressed_manual_keys: set[str] = set()

        # Biến trạng thái Tkinter cho điều khiển và 6 lớp bật/tắt trên World View
        self.var_selected_robot = tk.StringVar(value=self.sim.fleet.selected_robot_id or "")
        self.var_mode = tk.StringVar(value=RobotMode.AUTO.value)
        self.var_planner = tk.StringVar(value=PlannerType.ASTAR_DWA.value)

        self.layer_vars: dict[str, tk.BooleanVar] = {
            "global_path": tk.BooleanVar(value=True),
            "trajectory": tk.BooleanVar(value=True),
            "dwa_pred": tk.BooleanVar(value=True),
            "lidar_scan": tk.BooleanVar(value=True),
            "destination": tk.BooleanVar(value=True),
            "occupancy_grid": tk.BooleanVar(value=False),
        }

        # Bể chứa Matplotlib Artists được tái sử dụng xuyên suốt phiên chạy
        self.table_patches: dict[str, Any] = {}
        self.table_labels: dict[str, Any] = {}
        self.person_artists: dict[str, dict[str, Any]] = {}
        self.robot_artists: dict[str, dict[str, Any]] = {}
        self.occupancy_img: Optional[Any] = None

        # Artists trên World View cho tia LiDAR của robot đang chọn
        self.world_lidar_lines: Optional[LineCollection] = None
        self.world_lidar_hits: Optional[Any] = None

        # Artists trên LiDAR View (Robot Frame) và Local Map View (World Frame)
        self.lidar_view_rays: Optional[LineCollection] = None
        self.lidar_view_static_scatter: Optional[Any] = None
        self.lidar_view_dyn_scatter: Optional[Any] = None

        self.local_map_static_scatter: Optional[Any] = None
        self.local_map_dyn_scatter: Optional[Any] = None
        self.local_map_robot_marker: Optional[Any] = None

        # Nút gọi bàn nhanh trên Tab 1
        self.table_buttons: dict[str, tk.Button] = {}

        # Khởi tạo bố cục giao diện, đồ thị tĩnh/động và sự kiện bàn phím/chuột
        self._configure_ttk_styles()
        self._build_layout()
        self._init_matplotlib_views()
        self._bind_events()

        # Render trạng thái khởi đầu ngay lập tức và kích hoạt vòng lặp after()
        self.refresh_all(force=True)
        self._schedule_next_tick()

    # -------------------------------------------------------------------------
    # 1. THIẾT KẾ BỐ CỤC GIAO DIỆN TKINTER / TTK (~1500 x 900)
    # -------------------------------------------------------------------------
    def _configure_ttk_styles(self) -> None:
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Title.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("StatKey.TLabel", font=("Segoe UI", 9, "bold"))
        style.configure("StatVal.TLabel", font=("Consolas", 9))
        style.configure("StatusBanner.TLabel", font=("Segoe UI", 9), foreground="#1a5276")
        style.configure("Action.TButton", font=("Segoe UI", 9, "bold"), padding=4)

    def _build_layout(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=0, minsize=430)
        self.root.rowconfigure(0, weight=1)

        # Khung trái: chứa Figure 3 góc nhìn (World View + LiDAR View + Local Map View)
        self.left_frame = ttk.Frame(self.root, padding=(6, 6, 3, 6))
        self.left_frame.grid(row=0, column=0, sticky="nsew")
        self.left_frame.rowconfigure(0, weight=1)
        self.left_frame.columnconfigure(0, weight=1)

        # Khung phải: bảng điều khiển, robot, lớp hiển thị và 3 tab nghiệp vụ
        self.right_frame = ttk.Frame(self.root, padding=(4, 6, 6, 6), width=435)
        self.right_frame.grid(row=0, column=1, sticky="nsew")
        self.right_frame.grid_propagate(False)
        self.right_frame.columnconfigure(0, weight=1)
        self.right_frame.rowconfigure(3, weight=1)

        self._build_sim_control_panel(self.right_frame)
        self._build_robot_control_panel(self.right_frame)
        self._build_layer_toggle_panel(self.right_frame)
        self._build_notebook_tabs(self.right_frame)

    def _build_sim_control_panel(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Điều khiển Mô phỏng", padding=6)
        box.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        for col in range(4):
            box.columnconfigure(col, weight=1)

        self.btn_start = ttk.Button(box, text="▶ Start", style="Action.TButton", command=self.on_start)
        self.btn_pause = ttk.Button(box, text="⏸ Pause", style="Action.TButton", command=self.on_pause)
        self.btn_stop_all = ttk.Button(box, text="⏹ Stop All", style="Action.TButton", command=self.on_stop_all)
        self.btn_reset = ttk.Button(box, text="↺ Reset", style="Action.TButton", command=self.on_reset)

        self.btn_start.grid(row=0, column=0, sticky="ew", padx=2)
        self.btn_pause.grid(row=0, column=1, sticky="ew", padx=2)
        self.btn_stop_all.grid(row=0, column=2, sticky="ew", padx=2)
        self.btn_reset.grid(row=0, column=3, sticky="ew", padx=2)

        info_row = ttk.Frame(box)
        info_row.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(5, 2))
        info_row.columnconfigure(1, weight=1)

        self.lbl_sim_time = ttk.Label(info_row, text="SimTime: 00:00.0 (0.0s)", style="Title.TLabel")
        self.lbl_sim_time.grid(row=0, column=0, sticky="w")

        self.lbl_run_state = ttk.Label(info_row, text="PAUSED", font=("Segoe UI", 9, "bold"), foreground="#b9770e")
        self.lbl_run_state.grid(row=0, column=1, sticky="e")

        self.lbl_status_msg = ttk.Label(
            box,
            text="Hệ thống sẵn sàng.",
            style="StatusBanner.TLabel",
            wraplength=405,
        )
        self.lbl_status_msg.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(2, 0))

    def _build_robot_control_panel(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Đội Robot & Điều khiển Robot Đang Chọn", padding=6)
        box.grid(row=1, column=0, sticky="ew", pady=(0, 5))
        box.columnconfigure(1, weight=1)

        # Hàng 1: Chọn robot + Thêm / Xóa / Gỡ BLOCKED
        ttk.Label(box, text="Robot:").grid(row=0, column=0, sticky="w", padx=(0, 4))
        sel_frame = ttk.Frame(box)
        sel_frame.grid(row=0, column=1, sticky="ew")
        sel_frame.columnconfigure(0, weight=1)

        self.cmb_robot = ttk.Combobox(
            sel_frame,
            textvariable=self.var_selected_robot,
            state="readonly",
            width=8,
        )
        self.cmb_robot.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.cmb_robot.bind("<<ComboboxSelected>>", self._on_robot_combo_selected)

        ttk.Button(sel_frame, text="+ Thêm", width=7, command=self.on_add_robot).grid(row=0, column=1, padx=1)
        ttk.Button(sel_frame, text="- Xóa", width=7, command=self.on_remove_robot).grid(row=0, column=2, padx=1)
        self.btn_unblock = ttk.Button(sel_frame, text="Gỡ Kẹt", width=7, command=self.on_unblock_robot)
        self.btn_unblock.grid(row=0, column=3, padx=(1, 0))

        # Hàng 2: Chế độ Auto / Manual
        ttk.Label(box, text="Chế độ:").grid(row=1, column=0, sticky="w", pady=(5, 0))
        mode_frame = ttk.Frame(box)
        mode_frame.grid(row=1, column=1, sticky="w", pady=(5, 0))
        ttk.Radiobutton(
            mode_frame,
            text="Auto (Tự hành)",
            value=RobotMode.AUTO.value,
            variable=self.var_mode,
            command=self._on_mode_changed,
        ).pack(side="left", padx=(0, 12))
        ttk.Radiobutton(
            mode_frame,
            text="Manual (Bàn phím)",
            value=RobotMode.MANUAL.value,
            variable=self.var_mode,
            command=self._on_mode_changed,
        ).pack(side="left")

        # Hàng 3: Thuật toán A* + DWA / Dijkstra + DWA
        ttk.Label(box, text="Planner:").grid(row=2, column=0, sticky="w", pady=(5, 0))
        plan_frame = ttk.Frame(box)
        plan_frame.grid(row=2, column=1, sticky="w", pady=(5, 0))
        ttk.Radiobutton(
            plan_frame,
            text="A* + DWA",
            value=PlannerType.ASTAR_DWA.value,
            variable=self.var_planner,
            command=self._on_planner_changed,
        ).pack(side="left", padx=(0, 14))
        ttk.Radiobutton(
            plan_frame,
            text="Dijkstra + DWA",
            value=PlannerType.DIJKSTRA_DWA.value,
            variable=self.var_planner,
            command=self._on_planner_changed,
        ).pack(side="left")

        # Hàng 4: Phím hướng dẫn Manual
        ttk.Label(
            box,
            text="Manual: Phím ↑ Tiến | ↓ Lùi | ← Quay trái | → Quay phải | Space: Dừng ngay",
            font=("Segoe UI", 8),
            foreground="#566573",
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))

    def _build_layer_toggle_panel(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Lớp Hiển thị World View (6 lớp bật/tắt)", padding=6)
        box.grid(row=2, column=0, sticky="ew", pady=(0, 5))
        for col in range(2):
            box.columnconfigure(col, weight=1)

        items = [
            ("global_path", "1. Global Path (A*/Dijkstra)"),
            ("trajectory", "2. Actual Trajectory (Quỹ đạo)"),
            ("dwa_pred", "3. DWA Prediction (Dự đoán 2s)"),
            ("lidar_scan", "4. LiDAR Scan (Tia quét)"),
            ("destination", "5. Destination (Đích đến)"),
            ("occupancy_grid", "6. Occupancy Grid (Inflation)"),
        ]
        for idx, (key, label) in enumerate(items):
            r, c = divmod(idx, 2)
            ttk.Checkbutton(
                box,
                text=label,
                variable=self.layer_vars[key],
                command=self._on_layer_toggled,
            ).grid(row=r, column=c, sticky="w", padx=2, pady=1)

    def _build_notebook_tabs(self, parent: ttk.Frame) -> None:
        self.notebook = ttk.Notebook(parent)
        self.notebook.grid(row=3, column=0, sticky="nsew")

        # Tab 1: Gọi bàn phục vụ (T1..T10)
        tab_tables = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_tables, text="Gọi Bàn (T1..T10)")
        self._build_tab_tables(tab_tables)

        # Tab 2: Hàng đợi chờ & Lịch sử phục vụ
        tab_orders = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_orders, text="Hàng Đợi & Lịch Sử")
        self._build_tab_orders(tab_orders)

        # Tab 3: Thống kê trực tiếp & PlannerStats
        tab_stats = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_stats, text="Thống Kê & Planner")
        self._build_tab_stats(tab_stats)

    def _build_tab_tables(self, tab: ttk.Frame) -> None:
        for col in range(2):
            tab.columnconfigure(col, weight=1)

        ttk.Label(
            tab,
            text="Nhấp nút bên dưới hoặc nhấp trực tiếp vào bàn trên World View để gọi robot:",
            font=("Segoe UI", 8),
            wraplength=395,
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))

        table_ids = list(self.sim.restaurant.tables.keys())
        for idx, tid in enumerate(table_ids):
            r, c = divmod(idx, 2)
            btn = tk.Button(
                tab,
                text=f"{tid} — Rảnh",
                font=("Segoe UI", 9, "bold"),
                bg=config.TABLE_COLOR_IDLE,
                fg="#ffffff",
                activebackground="#5b7bb2",
                activeforeground="#ffffff",
                relief="raised",
                height=2,
                command=lambda t=tid: self.on_call_table(t),
            )
            btn.grid(row=r + 1, column=c, sticky="ew", padx=3, pady=3)
            self.table_buttons[tid] = btn

        ttk.Button(
            tab,
            text="📢 Gọi đồng thời cả 10 bàn (T1 .. T10)",
            style="Action.TButton",
            command=self.on_call_all_tables,
        ).grid(row=7, column=0, columnspan=2, sticky="ew", padx=3, pady=(8, 4))

        legend_txt = (
            "Mã màu bàn:  Xanh lam = Rảnh  |  Cam = Chờ phục vụ  |  "
            "Tím = Đang phục vụ (5s)  |  Xanh lá = Đã phục vụ"
        )
        ttk.Label(tab, text=legend_txt, font=("Segoe UI", 8), wraplength=395).grid(
            row=8, column=0, columnspan=2, sticky="w", pady=(4, 0)
        )

    def _build_tab_orders(self, tab: ttk.Frame) -> None:
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        tab.rowconfigure(4, weight=1)

        ttk.Label(tab, text="Đơn đang chờ / đang thực hiện (FIFO):", style="StatKey.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        cols_active = ("order_id", "table_id", "status", "robot_id")
        self.tree_active = ttk.Treeview(tab, columns=cols_active, show="headings", height=6)
        self.tree_active.heading("order_id", text="Mã đơn")
        self.tree_active.heading("table_id", text="Bàn")
        self.tree_active.heading("status", text="Trạng thái")
        self.tree_active.heading("robot_id", text="Robot")
        self.tree_active.column("order_id", width=95, anchor="center")
        self.tree_active.column("table_id", width=55, anchor="center")
        self.tree_active.column("status", width=115, anchor="center")
        self.tree_active.column("robot_id", width=65, anchor="center")
        self.tree_active.grid(row=1, column=0, sticky="nsew", pady=(2, 4))

        ttk.Button(
            tab,
            text="✕ Hủy đơn PENDING đang chọn",
            command=self.on_cancel_selected_order,
        ).grid(row=2, column=0, sticky="ew", pady=(0, 6))

        ttk.Label(tab, text="Lịch sử đơn đã hoàn thành (SERVED):", style="StatKey.TLabel").grid(
            row=3, column=0, sticky="w"
        )
        cols_hist = ("order_id", "table_id", "robot_id", "served_at")
        self.tree_history = ttk.Treeview(tab, columns=cols_hist, show="headings", height=6)
        self.tree_history.heading("order_id", text="Mã đơn")
        self.tree_history.heading("table_id", text="Bàn")
        self.tree_history.heading("robot_id", text="Robot")
        self.tree_history.heading("served_at", text="Hoàn thành lúc")
        self.tree_history.column("order_id", width=95, anchor="center")
        self.tree_history.column("table_id", width=50, anchor="center")
        self.tree_history.column("robot_id", width=60, anchor="center")
        self.tree_history.column("served_at", width=125, anchor="center")
        self.tree_history.grid(row=4, column=0, sticky="nsew", pady=(2, 0))

    def _build_tab_stats(self, tab: ttk.Frame) -> None:
        tab.columnconfigure(1, weight=1)
        self.stat_labels: dict[str, ttk.Label] = {}

        rows_spec = [
            ("rob_summary", "Robot chọn / Mode:"),
            ("rob_status", "Trạng thái / Đơn:"),
            ("rob_pose", "Tư thế (x, y, θ):"),
            ("rob_vel", "Vận tốc (v, ω):"),
            ("rob_wheels", "Bánh xe (v_l, v_r):"),
            ("rob_serving", "Đếm ngược phục vụ:"),
            ("rob_lmap", "LocalMap (ô tĩnh):"),
            ("plan_algo", "Planner gần nhất:"),
            ("plan_nodes", "Số ô đã duyệt:"),
            ("plan_cost", "Chi phí đường (m):"),
            ("plan_time", "TG tìm đường (ms):"),
            ("sys_orders", "Đơn Chờ / Đã xong:"),
            ("sys_events", "Replan / Dừng / Kẹt:"),
            ("sys_tick", "Xung đột / Chu kỳ tick:"),
        ]
        for idx, (key, title) in enumerate(rows_spec):
            ttk.Label(tab, text=title, style="StatKey.TLabel").grid(
                row=idx, column=0, sticky="w", padx=(0, 6), pady=2
            )
            lbl = ttk.Label(tab, text="—", style="StatVal.TLabel")
            lbl.grid(row=idx, column=1, sticky="w", pady=2)
            self.stat_labels[key] = lbl

    # -------------------------------------------------------------------------
    # 2. KHỞI TẠO 3 KHUNG NHÌN MATPLOTLIB VÀ ARTISTS TÁI SỬ DỤNG
    # -------------------------------------------------------------------------
    def _init_matplotlib_views(self) -> None:
        self.fig = Figure(figsize=(10.5, 8.6), dpi=100, facecolor="#f4f6f8")
        gs = GridSpec(
            2,
            2,
            figure=self.fig,
            height_ratios=[2.05, 1.0],
            hspace=0.24,
            wspace=0.20,
            left=0.05,
            right=0.98,
            top=0.96,
            bottom=0.05,
        )
        self.ax_world = self.fig.add_subplot(gs[0, :])
        self.ax_lidar = self.fig.add_subplot(gs[1, 0])
        self.ax_local = self.fig.add_subplot(gs[1, 1])

        self._setup_world_view_static()
        self._setup_lidar_view_static()
        self._setup_local_map_view_static()

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.left_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.grid(row=0, column=0, sticky="nsew")
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)

    def _setup_world_view_static(self) -> None:
        ax = self.ax_world
        ax.set_title("WORLD VIEW — Bản đồ Nhà hàng 30 × 24 m (Nhấp Robot để chọn | Nhấp Bàn để gọi)", fontsize=10, fontweight="bold")
        ax.set_xlim(0.0, config.MAP_WIDTH)
        ax.set_ylim(0.0, config.MAP_HEIGHT)
        ax.set_aspect("equal", adjustable="box")
        ax.set_facecolor("#fbfaf5")
        ax.set_xlabel("X (m)", fontsize=8)
        ax.set_ylabel("Y (m)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.45, color="#bdc3c7")

        # Nền khu vực Nhà bếp (lớp thông tin chức năng, không phải vật cản)
        ax.add_patch(
            Rectangle(
                (0.2, config.KITCHEN_Y_MIN),
                config.MAP_WIDTH - 0.4,
                config.KITCHEN_Y_MAX - config.KITCHEN_Y_MIN,
                facecolor="#eef2f5",
                edgecolor="none",
                zorder=1,
            )
        )
        ax.text(
            1.2,
            0.65,
            "KITCHEN (NHÀ BẾP)",
            fontsize=8,
            fontweight="bold",
            color="#5d6d7e",
            zorder=2,
        )

        # Đánh dấu 2 cửa nhà bếp và các bãi đỗ robot
        for door in self.sim.restaurant.kitchen.doors:
            dx_mid = 0.5 * (float(door["x_min"]) + float(door["x_max"]))
            ax.plot(
                [door["x_min"], door["x_max"]],
                [4.3, 4.3],
                linestyle="--",
                linewidth=1.2,
                color="#27ae60",
                alpha=0.75,
                zorder=2,
            )
            ax.text(dx_mid, 4.58, door["id"], fontsize=6.5, ha="center", color="#1e8449", zorder=2)

        for slot in self.sim.restaurant.get_parking_slots():
            sx, sy = float(slot.pose[0]), float(slot.pose[1])
            ax.add_patch(
                Rectangle(
                    (sx - 0.42, sy - 0.42),
                    0.84,
                    0.84,
                    facecolor="none",
                    edgecolor="#7f8c8d",
                    linestyle="--",
                    linewidth=0.9,
                    zorder=2,
                )
            )
            ax.text(sx, sy - 0.62, slot.slot_id, fontsize=6.5, ha="center", color="#566573", zorder=2)

        # Lớp Occupancy Grid bán trong suốt (tạo 1 lần từ simulation.grid.inflated_grid)
        occ = self.sim.grid.inflated_grid
        rgba = np.zeros((occ.shape[0], occ.shape[1], 4), dtype=np.float32)
        rgba[occ, 0] = 0.90  # Đỏ cam bán trong suốt biểu diễn vùng mở rộng an toàn 0.475 m
        rgba[occ, 1] = 0.30
        rgba[occ, 2] = 0.20
        rgba[occ, 3] = 0.26
        self.occupancy_img = ax.imshow(
            rgba,
            origin="lower",
            extent=[0.0, config.MAP_WIDTH, 0.0, config.MAP_HEIGHT],
            interpolation="nearest",
            visible=self.layer_vars["occupancy_grid"].get(),
            zorder=2.5,
        )

        # Vẽ toàn bộ vật cản tĩnh trực tiếp từ nguồn Obstacle thống nhất của Restaurant
        for obs in self.sim.restaurant.get_static_obstacles():
            fc = obs.style.get("facecolor", "#95a5a6")
            ec = obs.style.get("edgecolor", "#2c3e50")
            z = 4 if obs.category == "table" else 3

            if obs.shape_type == "rectangle":
                patch = Rectangle(
                    (obs.x, obs.y),
                    obs.width,
                    obs.height,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=1.1,
                    zorder=z,
                )
            elif obs.shape_type == "circle":
                patch = Circle(
                    (float(obs.center[0]), float(obs.center[1])),
                    obs.radius,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=1.1,
                    zorder=z,
                )
            else:
                patch = Polygon(
                    obs.vertices,
                    closed=True,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=1.3,
                    zorder=z,
                )
            ax.add_patch(patch)

            if obs.category == "table":
                self.table_patches[obs.obstacle_id] = patch
            elif obs.category in ("aquarium", "cashier", "kitchen_equipment"):
                cx, cy = float(obs.center[0]), float(obs.center[1])
                ax.text(cx, cy, obs.obstacle_id, fontsize=7.5, fontweight="bold", ha="center", va="center", color="#1b2631", zorder=5)

        # Vẽ lớp trang trí không phải vật cản (Ellipse mặt nước bên trong hồ cá 48 cạnh A1)
        for dec in self.sim.restaurant.decorative_elements:
            if dec.get("shape") == "ellipse":
                st = dec.get("style", {})
                ax.add_patch(
                    Ellipse(
                        dec["center"],
                        width=float(dec["width"]) * 0.94,
                        height=float(dec["height"]) * 0.94,
                        facecolor=st.get("facecolor", "#4fc3f7"),
                        edgecolor=st.get("edgecolor", "#0288d1"),
                        alpha=float(st.get("alpha", 0.65)),
                        zorder=3.5,
                    )
                )

        # Nhãn tên bàn và điểm phục vụ mảnh bên cạnh mỗi bàn
        for tid, table in self.sim.restaurant.tables.items():
            tx, ty = float(table.center[0]), float(table.center[1])
            lbl = ax.text(
                tx,
                ty,
                tid,
                fontsize=8,
                fontweight="bold",
                ha="center",
                va="center",
                color="#ffffff",
                zorder=5,
            )
            self.table_labels[tid] = lbl
            spx, spy = float(table.service_point[0]), float(table.service_point[1])
            ax.plot(spx, spy, marker="o", markersize=3.2, color="#7f8c8d", alpha=0.65, zorder=2.8)

        # Lớp tia LiDAR của robot đang chọn trên World View
        self.world_lidar_lines = LineCollection([], colors="#2ecc71", linewidths=0.65, alpha=0.42, zorder=5.2)
        ax.add_collection(self.world_lidar_lines)
        self.world_lidar_hits = ax.scatter([], [], s=10, c="#e74c3c", alpha=0.85, zorder=5.5)

        # Tạo sẵn artists cho 6 người di chuyển động
        for p in self.sim.restaurant.get_dynamic_obstacles():
            px, py = float(p.position[0]), float(p.position[1])
            p_circle = Circle(
                (px, py),
                p.radius,
                facecolor="#f39c12",
                edgecolor="#7e5109",
                linewidth=1.1,
                zorder=6.5,
            )
            ax.add_patch(p_circle)
            (p_dir,) = ax.plot(
                [px, px + 0.35 * math.cos(p.heading)],
                [py, py + 0.35 * math.sin(p.heading)],
                color="#7e5109",
                linewidth=1.3,
                zorder=6.6,
            )
            p_txt = ax.text(
                px,
                py + p.radius + 0.16,
                p.person_id,
                fontsize=6.8,
                ha="center",
                color="#7e5109",
                fontweight="bold",
                zorder=6.7,
            )
            self.person_artists[p.person_id] = {
                "circle": p_circle,
                "heading": p_dir,
                "label": p_txt,
            }

    def _setup_lidar_view_static(self) -> None:
        ax = self.ax_lidar
        lim = config.LIDAR_MAX_RANGE + 0.6
        ax.set_title("LIDAR VIEW (Robot Frame: +Xr hướng mũi)", fontsize=9, fontweight="bold")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_facecolor("#101820")
        ax.set_xlabel("X_robot (m)", fontsize=7.5)
        ax.set_ylabel("Y_robot (m)", fontsize=7.5)
        ax.tick_params(labelsize=7.5)

        # Các vòng tròn cự ly tham chiếu 2m, 4m, 6m, 8m
        for r_ring in (2.0, 4.0, 6.0, config.LIDAR_MAX_RANGE):
            ax.add_patch(
                Circle(
                    (0.0, 0.0),
                    r_ring,
                    facecolor="none",
                    edgecolor="#2c3e50",
                    linestyle="--",
                    linewidth=0.7,
                    zorder=1,
                )
            )
        ax.axhline(0.0, color="#2c3e50", linewidth=0.6, zorder=1)
        ax.axvline(0.0, color="#2c3e50", linewidth=0.6, zorder=1)

        # Thân robot cố định tại gốc (0, 0) hướng dọc +X_robot
        hl = 0.5 * config.ROBOT_LENGTH
        hw = 0.5 * config.ROBOT_WIDTH
        ax.add_patch(
            Rectangle(
                (-hl, -hw),
                config.ROBOT_LENGTH,
                config.ROBOT_WIDTH,
                facecolor="#3498db",
                edgecolor="#ffffff",
                linewidth=1.2,
                zorder=5,
            )
        )
        ax.plot([0.0, hl + 0.35], [0.0, 0.0], color="#f1c40f", linewidth=1.8, zorder=6)

        self.lidar_view_rays = LineCollection([], colors="#2ecc71", linewidths=0.55, alpha=0.35, zorder=2)
        ax.add_collection(self.lidar_view_rays)
        self.lidar_view_static_scatter = ax.scatter([], [], s=9, c="#00e5ff", label="Tĩnh", zorder=4)
        self.lidar_view_dyn_scatter = ax.scatter([], [], s=15, c="#ff5252", label="Động", zorder=4.5)
        ax.legend(loc="upper right", fontsize=6.5, facecolor="#1c2833", labelcolor="#ecf0f1")

    def _setup_local_map_view_static(self) -> None:
        ax = self.ax_local
        ax.set_title("LOCAL MAP VIEW (Tích lũy Tĩnh & Động 0.5s)", fontsize=9, fontweight="bold")
        ax.set_xlim(0.0, config.MAP_WIDTH)
        ax.set_ylim(0.0, config.MAP_HEIGHT)
        ax.set_aspect("equal", adjustable="box")
        ax.set_facecolor("#f8f9f9")
        ax.set_xlabel("X (m)", fontsize=7.5)
        ax.set_ylabel("Y (m)", fontsize=7.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)

        self.local_map_static_scatter = ax.scatter([], [], s=3.5, c="#2c3e50", label="Ô tĩnh", zorder=3)
        self.local_map_dyn_scatter = ax.scatter([], [], s=12.0, c="#e74c3c", label="Động (0.5s)", zorder=4)
        (self.local_map_robot_marker,) = ax.plot(
            [], [], marker="o", markersize=6.5, color="#2980b9", markeredgecolor="#111111", zorder=5
        )
        ax.legend(loc="upper right", fontsize=6.5)

    def _ensure_robot_artists(self, rid: str, r_snap: dict[str, Any]) -> dict[str, Any]:
        """Tạo một lần bộ artists riêng cho robot rid nếu chưa tồn tại trên World View."""
        if rid in self.robot_artists:
            return self.robot_artists[rid]

        ax = self.ax_world
        color = r_snap["color"]

        (global_line,) = ax.plot(
            [], [], linestyle="--", linewidth=1.35, color=color, alpha=0.80, zorder=5.0
        )
        (traj_line,) = ax.plot(
            [], [], linestyle="-", linewidth=1.1, color=color, alpha=0.50, zorder=4.8
        )
        (dwa_line,) = ax.plot(
            [], [], linestyle="-", linewidth=2.0, color="#00b894", alpha=0.90, zorder=6.2
        )
        (dest_marker,) = ax.plot(
            [],
            [],
            marker="*",
            markersize=10.5,
            color=color,
            markeredgecolor="#111111",
            markeredgewidth=0.8,
            linestyle="None",
            zorder=6.0,
        )

        body_poly = Polygon(
            r_snap["corners"],
            closed=True,
            facecolor=color,
            edgecolor="#111111",
            linewidth=1.3,
            alpha=0.92,
            zorder=7.0,
        )
        ax.add_patch(body_poly)

        (heading_line,) = ax.plot([], [], color="#ffffff", linewidth=1.8, zorder=7.2)
        label_txt = ax.text(
            float(r_snap["pose"][0]),
            float(r_snap["pose"][1]) + config.ROBOT_BOUNDING_RADIUS + 0.18,
            rid,
            fontsize=7.8,
            fontweight="bold",
            ha="center",
            va="bottom",
            color="#111111",
            zorder=7.5,
        )

        bundle = {
            "body": body_poly,
            "heading": heading_line,
            "label": label_txt,
            "global_path": global_line,
            "trajectory": traj_line,
            "dwa_pred": dwa_line,
            "destination": dest_marker,
        }
        self.robot_artists[rid] = bundle
        return bundle

    def _prune_removed_robot_artists(self, active_rids: set[str]) -> None:
        """Gỡ sạch artists của robot đã bị người dùng xóa khỏi đội."""
        stale = [rid for rid in self.robot_artists if rid not in active_rids]
        for rid in stale:
            bundle = self.robot_artists.pop(rid)
            for artist in bundle.values():
                try:
                    artist.remove()
                except ValueError:
                    pass

    # -------------------------------------------------------------------------
    # 3. CẬP NHẬT ĐỒ HỌA (<= 10 HZ) VÀ BẢNG THÔNG TIN (<= 5 HZ) TỪ SNAPSHOT
    # -------------------------------------------------------------------------
    def refresh_all(self, force: bool = False) -> None:
        now = time.perf_counter()
        snap = self.sim.get_snapshot()

        if force or (now - self._last_canvas_render_wall) >= self._canvas_interval_sec:
            self._update_canvas_from_snapshot(snap)
            self._last_canvas_render_wall = now

        if force or (now - self._last_info_render_wall) >= self._info_interval_sec:
            self._update_panels_from_snapshot(snap)
            self._last_info_render_wall = now

    def _update_canvas_from_snapshot(self, snap: dict[str, Any]) -> None:
        selected_rid: Optional[str] = snap["selected_robot_id"]
        show_gpath = self.layer_vars["global_path"].get()
        show_traj = self.layer_vars["trajectory"].get()
        show_dwa = self.layer_vars["dwa_pred"].get()
        show_lidar = self.layer_vars["lidar_scan"].get()
        show_dest = self.layer_vars["destination"].get()
        show_occ = self.layer_vars["occupancy_grid"].get()

        if self.occupancy_img is not None:
            self.occupancy_img.set_visible(show_occ)

        # 1. Cập nhật màu trạng thái 10 bàn ăn trên World View
        for tid, t_info in snap["tables"].items():
            st = t_info["service_state"]
            col = self.TABLE_STATE_COLORS.get(st, config.TABLE_COLOR_IDLE)
            patch = self.table_patches.get(tid)
            if patch is not None:
                patch.set_facecolor(col)

        # 2. Cập nhật vị trí & mũi hướng của 6 người di chuyển
        for p_info in snap["people"]:
            pid = p_info["person_id"]
            art = self.person_artists.get(pid)
            if art is None:
                continue
            px, py = float(p_info["position"][0]), float(p_info["position"][1])
            th = float(p_info["heading"])
            art["circle"].center = (px, py)
            art["heading"].set_data([px, px + 0.34 * math.cos(th)], [py, py + 0.34 * math.sin(th)])
            art["label"].set_position((px, py + float(p_info["radius"]) + 0.15))

        # 3. Cập nhật đội robot và các lớp đường đi/quỹ đạo/đích đến
        robots_snap: dict[str, dict[str, Any]] = snap["robots"]
        self._prune_removed_robot_artists(set(robots_snap.keys()))

        for rid, r_info in robots_snap.items():
            bundle = self._ensure_robot_artists(rid, r_info)
            is_sel = rid == selected_rid

            # Thân robot: tô viền đen đậm nổi bật cho robot đang chọn
            body = bundle["body"]
            body.set_xy(r_info["corners"])
            if r_info["status"] == RobotStatus.BLOCKED:
                body.set_edgecolor("#c0392b")
                body.set_linewidth(2.8)
            elif is_sel:
                body.set_edgecolor("#000000")
                body.set_linewidth(2.6)
            else:
                body.set_edgecolor("#2c3e50")
                body.set_linewidth(1.1)

            rx, ry, rth = float(r_info["pose"][0]), float(r_info["pose"][1]), float(r_info["pose"][2])
            hx = rx + 0.32 * math.cos(rth)
            hy = ry + 0.32 * math.sin(rth)
            bundle["heading"].set_data([rx, hx], [ry, hy])

            status_short = r_info["status"].value
            tag = f"{rid}*" if is_sel else rid
            if r_info["target_table_id"]:
                tag = f"{tag}[{r_info['target_table_id']}]"
            elif status_short == "BLOCKED":
                tag = f"{tag}[KẸT]"
            bundle["label"].set_text(tag)
            bundle["label"].set_position((rx, ry + config.ROBOT_BOUNDING_RADIUS + 0.14))

            # Lớp Global Path
            gpath = r_info["global_path"]
            if show_gpath and gpath is not None and len(gpath) > 0:
                bundle["global_path"].set_data(gpath[:, 0], gpath[:, 1])
                bundle["global_path"].set_linewidth(2.0 if is_sel else 1.15)
                bundle["global_path"].set_visible(True)
            else:
                bundle["global_path"].set_visible(False)

            # Lớp Actual Trajectory
            traj = r_info["trajectory"]
            if show_traj and traj is not None and len(traj) > 1:
                bundle["trajectory"].set_data(traj[:, 0], traj[:, 1])
                bundle["trajectory"].set_visible(True)
            else:
                bundle["trajectory"].set_visible(False)

            # Lớp DWA Prediction (2s)
            dwa_t = r_info["dwa_trajectory"]
            if show_dwa and dwa_t is not None and len(dwa_t) > 1:
                bundle["dwa_pred"].set_data(dwa_t[:, 0], dwa_t[:, 1])
                bundle["dwa_pred"].set_visible(True)
            else:
                bundle["dwa_pred"].set_visible(False)

            # Lớp Destination Marker
            goal_xy = r_info["goal_xy"]
            if show_dest and goal_xy is not None:
                bundle["destination"].set_data([float(goal_xy[0])], [float(goal_xy[1])])
                bundle["destination"].set_visible(True)
            else:
                bundle["destination"].set_visible(False)

        # 4. Cập nhật LiDAR trên World View + LiDAR View + Local Map View cho robot đang chọn
        sel_info = robots_snap.get(selected_rid) if selected_rid else None
        self._update_selected_sensor_views(sel_info, show_world_lidar=show_lidar)

        self.canvas.draw_idle()

    def _update_selected_sensor_views(
        self,
        sel_info: Optional[dict[str, Any]],
        show_world_lidar: bool,
    ) -> None:
        assert self.world_lidar_lines is not None
        assert self.world_lidar_hits is not None
        assert self.lidar_view_rays is not None
        assert self.lidar_view_static_scatter is not None
        assert self.lidar_view_dyn_scatter is not None
        assert self.local_map_static_scatter is not None
        assert self.local_map_dyn_scatter is not None
        assert self.local_map_robot_marker is not None

        empty_xy = np.empty((0, 2), dtype=np.float64)

        if sel_info is None:
            self.world_lidar_lines.set_segments([])
            self.world_lidar_hits.set_offsets(empty_xy)
            self.lidar_view_rays.set_segments([])
            self.lidar_view_static_scatter.set_offsets(empty_xy)
            self.lidar_view_dyn_scatter.set_offsets(empty_xy)
            self.local_map_static_scatter.set_offsets(empty_xy)
            self.local_map_dyn_scatter.set_offsets(empty_xy)
            self.local_map_robot_marker.set_data([], [])
            return

        rid = sel_info["robot_id"]
        rx, ry = float(sel_info["pose"][0]), float(sel_info["pose"][1])
        scan = sel_info["lidar_scan"]

        self.ax_lidar.set_title(f"LIDAR VIEW — {rid} (Robot Frame)", fontsize=9, fontweight="bold")
        self.ax_local.set_title(f"LOCAL MAP VIEW — {rid} (World Frame)", fontsize=9, fontweight="bold")

        if scan is not None:
            # World View LiDAR (chỉ vẽ bước nhảy mỗi 2 tia để thoáng mắt nhưng đủ 360°; điểm hit vẽ đủ 100%)
            if show_world_lidar:
                origin_w = np.array([rx, ry], dtype=np.float64)
                pts_w = scan.points_world[::2]
                segs_w = np.stack([np.repeat(origin_w[None, :], len(pts_w), axis=0), pts_w], axis=1)
                self.world_lidar_lines.set_segments(segs_w)
                hit_w = scan.points_world[scan.hit_mask] if bool(np.any(scan.hit_mask)) else empty_xy
                self.world_lidar_hits.set_offsets(hit_w)
                self.world_lidar_lines.set_visible(True)
                self.world_lidar_hits.set_visible(True)
            else:
                self.world_lidar_lines.set_visible(False)
                self.world_lidar_hits.set_visible(False)

            # LiDAR View trong Robot Frame [-8.5, 8.5] m
            origin_r = np.zeros((1, 2), dtype=np.float64)
            pts_r = scan.points_robot
            segs_r = np.stack([np.repeat(origin_r, len(pts_r), axis=0), pts_r], axis=1)
            self.lidar_view_rays.set_segments(segs_r)

            if bool(np.any(scan.hit_mask)):
                hit_idx = np.flatnonzero(scan.hit_mask)
                stat_r = [pts_r[int(i)] for i in hit_idx if scan.hit_types[int(i)] == "static"]
                dyn_r = [pts_r[int(i)] for i in hit_idx if scan.hit_types[int(i)] in ("person", "robot")]
                self.lidar_view_static_scatter.set_offsets(
                    np.asarray(stat_r, dtype=np.float64) if stat_r else empty_xy
                )
                self.lidar_view_dyn_scatter.set_offsets(
                    np.asarray(dyn_r, dtype=np.float64) if dyn_r else empty_xy
                )
            else:
                self.lidar_view_static_scatter.set_offsets(empty_xy)
                self.lidar_view_dyn_scatter.set_offsets(empty_xy)
        else:
            self.world_lidar_lines.set_segments([])
            self.world_lidar_hits.set_offsets(empty_xy)
            self.lidar_view_rays.set_segments([])
            self.lidar_view_static_scatter.set_offsets(empty_xy)
            self.lidar_view_dyn_scatter.set_offsets(empty_xy)

        # Local Map View: tách rõ ô tĩnh tích lũy và điểm động TTL 0.5 s
        stat_pts = sel_info["local_map_static"]
        dyn_pts = sel_info["local_map_dynamic"]
        self.local_map_static_scatter.set_offsets(stat_pts if len(stat_pts) > 0 else empty_xy)
        self.local_map_dyn_scatter.set_offsets(dyn_pts if len(dyn_pts) > 0 else empty_xy)
        self.local_map_robot_marker.set_data([rx], [ry])

    def _update_panels_from_snapshot(self, snap: dict[str, Any]) -> None:
        # 1. Đồng hồ mô phỏng và trạng thái phiên
        sim_t = float(snap["sim_time"])
        mins = int(sim_t // 60)
        secs = sim_t - 60.0 * mins
        self.lbl_sim_time.config(text=f"SimTime: {mins:02d}:{secs:04.1f} ({sim_t:.1f}s)")

        if not snap["running"]:
            self.lbl_run_state.config(text="PAUSED", foreground="#b9770e")
        elif snap["robots_halted"]:
            self.lbl_run_state.config(text="STOP ALL (Người vẫn đi)", foreground="#c0392b")
        else:
            self.lbl_run_state.config(text="RUNNING", foreground="#1e8449")

        self.lbl_status_msg.config(text=snap["status_message"])

        # 2. Đồng bộ danh sách chọn Robot, Mode và Planner
        robots_snap: dict[str, dict[str, Any]] = snap["robots"]
        rids = list(robots_snap.keys())
        sel_rid = snap["selected_robot_id"]

        self._syncing_controls = True
        try:
            if list(self.cmb_robot["values"]) != rids:
                self.cmb_robot["values"] = rids
            if sel_rid and self.var_selected_robot.get() != sel_rid:
                self.var_selected_robot.set(sel_rid)
            elif not sel_rid:
                self.var_selected_robot.set("")

            if sel_rid and sel_rid in robots_snap:
                r_info = robots_snap[sel_rid]
                self.var_mode.set(r_info["mode"].value)
                self.var_planner.set(r_info["planner_type"].value)
                self.btn_unblock.state(["!disabled"] if r_info["status"] == RobotStatus.BLOCKED else ["disabled"])
            else:
                self.btn_unblock.state(["disabled"])
        finally:
            self._syncing_controls = False

        # 3. Cập nhật màu và chữ trên 10 nút gọi bàn (Tab 1)
        for tid, t_info in snap["tables"].items():
            btn = self.table_buttons.get(tid)
            if btn is not None:
                st = t_info["service_state"]
                col = self.TABLE_STATE_COLORS.get(st, config.TABLE_COLOR_IDLE)
                vi_lbl = self.TABLE_STATE_LABELS_VI.get(st, st)
                btn.configure(text=f"{tid} — {vi_lbl}", bg=col)

        # 4. Cập nhật bảng Hàng đợi đơn & Lịch sử phục vụ (Tab 2)
        selected_tree_Order = None
        sel_items = self.tree_active.selection()
        if sel_items:
            vals = self.tree_active.item(sel_items[0], "values")
            if vals:
                selected_tree_Order = vals[0]

        self.tree_active.delete(*self.tree_active.get_children())
        for o in snap["active_orders"]:
            iid = self.tree_active.insert(
                "",
                "end",
                values=(o["order_id"], o["table_id"], o["status"], o["assigned_robot_id"] or "—"),
            )
            if selected_tree_Order and o["order_id"] == selected_tree_Order:
                self.tree_active.selection_set(iid)

        self.tree_history.delete(*self.tree_history.get_children())
        for o in reversed(snap["served_orders"][-40:]):
            served_ts = str(o.get("served_at") or "—")
            if "T" in served_ts:
                served_ts = served_ts.split("T", 1)[1][:8]
            self.tree_history.insert(
                "",
                "end",
                values=(
                    o["order_id"],
                    o["table_id"],
                    o["assigned_robot_id"] or "—",
                    served_ts,
                ),
            )

        # 5. Cập nhật Tab 3: Thống kê trực tiếp & PlannerStats
        stats = snap["stats"]
        if sel_rid and sel_rid in robots_snap:
            ri = robots_snap[sel_rid]
            px, py, pth = float(ri["pose"][0]), float(ri["pose"][1]), math.degrees(float(ri["pose"][2]))
            self.stat_labels["rob_summary"].config(
                text=f"{sel_rid} | {ri['mode'].value} | {ri['planner_type'].value}"
            )
            ord_txt = ri["current_order_id"] or "Không"
            tbl_txt = f" ({ri['target_table_id']})" if ri["target_table_id"] else ""
            self.stat_labels["rob_status"].config(text=f"{ri['status'].value} | Đơn: {ord_txt}{tbl_txt}")
            self.stat_labels["rob_pose"].config(text=f"({px:5.2f} m, {py:5.2f} m, {pth:6.1f}°)")
            self.stat_labels["rob_vel"].config(text=f"v = {ri['v']:+.2f} m/s,  ω = {ri['omega']:+.2f} rad/s")
            self.stat_labels["rob_wheels"].config(
                text=f"v_l = {ri['v_l']:+.2f} m/s,  v_r = {ri['v_r']:+.2f} m/s"
            )
            self.stat_labels["rob_serving"].config(
                text=f"{ri['serving_remaining']:.1f} s" if ri["status"] == RobotStatus.SERVING else "—"
            )
            self.stat_labels["rob_lmap"].config(
                text=f"{ri['local_map_static_count']} / {config.LOCAL_MAP_MAX_STATIC_CELLS} ô"
            )

            pstats = ri["planner_stats"]
            if pstats is not None and pstats.success:
                self.stat_labels["plan_algo"].config(text=pstats.planner_name)
                self.stat_labels["plan_nodes"].config(text=f"{pstats.expanded_nodes} ô")
                self.stat_labels["plan_cost"].config(
                    text=f"{pstats.path_cost:.2f} m (dài {pstats.path_length:.2f} m)"
                )
                self.stat_labels["plan_time"].config(text=f"{pstats.elapsed_time * 1000.0:.3f} ms")
            else:
                self.stat_labels["plan_algo"].config(text="—")
                self.stat_labels["plan_nodes"].config(text="—")
                self.stat_labels["plan_cost"].config(text="—")
                self.stat_labels["plan_time"].config(text="—")
        else:
            for k in (
                "rob_summary",
                "rob_status",
                "rob_pose",
                "rob_vel",
                "rob_wheels",
                "rob_serving",
                "rob_lmap",
                "plan_algo",
                "plan_nodes",
                "plan_cost",
                "plan_time",
            ):
                self.stat_labels[k].config(text="—")

        self.stat_labels["sys_orders"].config(
            text=f"Chờ: {stats['pending_count']} | Đã phục vụ: {stats['served_count']}"
        )
        self.stat_labels["sys_events"].config(
            text=f"Replan: {stats['total_replans']} | Dừng: {stats['total_stops']} | Kẹt: {stats['blocked_count']}"
        )
        self.stat_labels["sys_tick"].config(
            text=f"Xung đột: {stats['conflicts_resolved']} | Tick: {stats['last_tick_wall_ms']:.1f} ms"
        )

    # -------------------------------------------------------------------------
    # 4. VÒNG LẶP ĐƠN LUỒNG TKINTER.AFTER() & SỰ KIỆN CHUỘT / BÀN PHÍM
    # -------------------------------------------------------------------------
    def _schedule_next_tick(self) -> None:
        if self._closing:
            return
        delay_ms = int(round(config.DT * 1000.0))
        self._after_id = self.root.after(delay_ms, self._on_timer_tick)

    def _on_timer_tick(self) -> None:
        if self._closing:
            return
        t0 = time.perf_counter()
        if self.sim.running:
            self.sim.step()
        self.refresh_all(force=False)
        elapsed_ms = int((time.perf_counter() - t0) * 1000.0)
        next_delay = max(10, int(round(config.DT * 1000.0)) - elapsed_ms)
        self._after_id = self.root.after(next_delay, self._on_timer_tick)

    def _bind_events(self) -> None:
        self.root.bind("<KeyPress>", self._on_key_press)
        self.root.bind("<KeyRelease>", self._on_key_release)
        self.root.bind("<FocusOut>", self._on_focus_out)

    def _stop_manual_immediately(self) -> None:
        """Bắt buộc dừng ngay lập tức lệnh Manual của robot đang chọn."""
        self._pressed_manual_keys.clear()
        self.sim.set_manual_command(None, 0.0, 0.0)

    def _apply_manual_from_pressed_keys(self) -> None:
        sel_rid = self.sim.fleet.selected_robot_id
        if not sel_rid or sel_rid not in self.sim.fleet.robots:
            return
        if self.sim.fleet.robots[sel_rid].mode != RobotMode.MANUAL:
            return

        v_cmd = 0.0
        w_cmd = 0.0
        if "Up" in self._pressed_manual_keys and "Down" not in self._pressed_manual_keys:
            v_cmd = config.V_MAX
        elif "Down" in self._pressed_manual_keys and "Up" not in self._pressed_manual_keys:
            v_cmd = config.V_MIN

        if "Left" in self._pressed_manual_keys and "Right" not in self._pressed_manual_keys:
            w_cmd = 0.85 * config.OMEGA_MAX
        elif "Right" in self._pressed_manual_keys and "Left" not in self._pressed_manual_keys:
            w_cmd = -0.85 * config.OMEGA_MAX

        self.sim.set_manual_command(sel_rid, v_cmd, w_cmd)

    def _on_key_press(self, event: tk.Event) -> None:
        keysym = str(event.keysym)
        if keysym == "space":
            self._stop_manual_immediately()
            self.refresh_all(force=True)
            return

        if keysym in ("Up", "Down", "Left", "Right"):
            self._pressed_manual_keys.add(keysym)
            self._apply_manual_from_pressed_keys()

    def _on_key_release(self, event: tk.Event) -> None:
        keysym = str(event.keysym)
        if keysym in ("Up", "Down", "Left", "Right"):
            self._pressed_manual_keys.discard(keysym)
            if not self._pressed_manual_keys:
                self._stop_manual_immediately()
            else:
                self._apply_manual_from_pressed_keys()

    def _on_focus_out(self, event: tk.Event) -> None:
        # Chỉ dừng khi cửa sổ chính hoặc vùng hiển thị mất focus sang ứng dụng/cửa sổ khác
        if event.widget is self.root:
            self._stop_manual_immediately()

    def _on_canvas_click(self, event: Any) -> None:
        """Xử lý nhấp chuột trực tiếp trên World View: ưu tiên chọn Robot, tiếp theo gọi Bàn ăn."""
        if event.inaxes != self.ax_world or event.xdata is None or event.ydata is None:
            return
        cx, cy = float(event.xdata), float(event.ydata)
        snap = self.sim.get_snapshot()

        # 1. Kiểm tra nhấp trúng thân / vùng bao robot
        best_rid: Optional[str] = None
        best_dist = config.ROBOT_BOUNDING_RADIUS + 0.30
        for rid, r_info in snap["robots"].items():
            d = math.hypot(float(r_info["pose"][0]) - cx, float(r_info["pose"][1]) - cy)
            if d <= best_dist:
                best_dist = d
                best_rid = rid

        if best_rid is not None:
            self._stop_manual_immediately()
            self.sim.select_robot(best_rid)
            self.refresh_all(force=True)
            return

        # 2. Kiểm tra nhấp trúng một trong 10 bàn ăn -> gọi robot phục vụ bàn đó
        for tid, table in self.sim.restaurant.tables.items():
            d_center = math.hypot(float(table.center[0]) - cx, float(table.center[1]) - cy)
            if table.table_obstacle.contains_point((cx, cy)) or d_center <= 0.85:
                self.on_call_table(tid)
                return

    # -------------------------------------------------------------------------
    # 5. CÁC CALLBACK ĐIỀU KHIỂN GỬI LỆNH THUẦN XUỐNG SIMULATION
    # -------------------------------------------------------------------------
    def on_start(self) -> None:
        self.sim.start()
        self.refresh_all(force=True)

    def on_pause(self) -> None:
        self._stop_manual_immediately()
        self.sim.pause()
        self.refresh_all(force=True)

    def on_stop_all(self) -> None:
        self._stop_manual_immediately()
        self.sim.stop_all()
        self.refresh_all(force=True)

    def on_reset(self) -> None:
        self._stop_manual_immediately()
        self.sim.reset()
        self.refresh_all(force=True)

    def on_add_robot(self) -> None:
        ptype = PlannerType(self.var_planner.get())
        new_rid = self.sim.add_robot(planner_type=ptype)
        if new_rid is None:
            messagebox.showinfo("Thông báo bãi đỗ", self.sim.last_status_message, parent=self.root)
        else:
            self._stop_manual_immediately()
            self.sim.select_robot(new_rid)
        self.refresh_all(force=True)

    def on_remove_robot(self) -> None:
        sel_rid = self.sim.fleet.selected_robot_id
        if not sel_rid:
            return
        self._stop_manual_immediately()
        ok = self.sim.remove_robot(sel_rid)
        if not ok:
            messagebox.showwarning("Không thể xóa robot", self.sim.last_status_message, parent=self.root)
        self.refresh_all(force=True)

    def on_unblock_robot(self) -> None:
        sel_rid = self.sim.fleet.selected_robot_id
        if sel_rid:
            self.sim.unblock_robot(sel_rid)
            self.refresh_all(force=True)

    def _on_robot_combo_selected(self, _event: Optional[tk.Event] = None) -> None:
        if self._syncing_controls:
            return
        rid = self.var_selected_robot.get()
        self._stop_manual_immediately()
        if rid:
            self.sim.select_robot(rid)
        self.refresh_all(force=True)

    def _on_mode_changed(self) -> None:
        if self._syncing_controls:
            return
        sel_rid = self.sim.fleet.selected_robot_id
        if not sel_rid:
            return
        self._stop_manual_immediately()
        self.sim.set_robot_mode(sel_rid, self.var_mode.get())
        self.refresh_all(force=True)

    def _on_planner_changed(self) -> None:
        if self._syncing_controls:
            return
        sel_rid = self.sim.fleet.selected_robot_id
        if not sel_rid:
            return
        self.sim.set_robot_planner(sel_rid, self.var_planner.get())
        self.refresh_all(force=True)

    def _on_layer_toggled(self) -> None:
        self.refresh_all(force=True)

    def on_call_table(self, table_id: str) -> None:
        self.sim.call_table(table_id)
        self.refresh_all(force=True)

    def on_call_all_tables(self) -> None:
        for tid in self.sim.restaurant.tables:
            self.sim.call_table(tid)
        self.refresh_all(force=True)

    def on_cancel_selected_order(self) -> None:
        sel = self.tree_active.selection()
        if not sel:
            messagebox.showinfo("Hủy đơn", "Vui lòng chọn một đơn ở trạng thái PENDING trong bảng.", parent=self.root)
            return
        vals = self.tree_active.item(sel[0], "values")
        if not vals:
            return
        oid = str(vals[0])
        ok = self.sim.cancel_order(oid)
        if not ok:
            messagebox.showwarning("Không thể hủy đơn", self.sim.last_status_message, parent=self.root)
        self.refresh_all(force=True)

    # -------------------------------------------------------------------------
    # 6. ĐÓNG ỨNG DỤNG AN TOÀN (HỦY AFTER, LƯU JSON NGUYÊN TỬ, GIẢI PHÓNG FIGURE)
    # -------------------------------------------------------------------------
    def shutdown(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._stop_manual_immediately()
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

        # Bảo toàn trạng thái đơn hàng ra file JSON nếu file không bị khóa do lỗi hỏng trước đó
        if not self.sim.orders.persistence_locked_due_to_corrupt_file:
            self.sim.orders.save_json()

        plt.close(self.fig)
        try:
            self.root.destroy()
        except tk.TclError:
            pass
