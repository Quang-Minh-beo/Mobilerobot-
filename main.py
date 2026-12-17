"""
Điểm khởi chạy chính (main.py) của Hệ thống Mô phỏng Robot Tự hành Phục vụ Nhà hàng.

Cách chạy giao diện Desktop trên Windows:
    D:\\Conda_Envs\\mobilerobot\\python.exe main.py

Cách chạy kiểm tra khởi tạo nhanh không giữ vòng lặp chặn (smoke test):
    D:\\Conda_Envs\\mobilerobot\\python.exe main.py --smoke-test
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import tkinter as tk

import config
from src.gui import RestaurantApp
from src.models import PlannerType
from src.simulation import Simulation


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hệ thống Mô phỏng Robot Tự hành Phục vụ Nhà hàng (30 x 24 m)"
    )
    parser.add_argument(
        "--robots",
        type=int,
        default=config.DEFAULT_NUM_ROBOTS,
        help="Số lượng robot khởi tạo ban đầu trong nhà bếp (mặc định: 5).",
    )
    parser.add_argument(
        "--planner",
        type=str,
        choices=[PlannerType.ASTAR_DWA.value, PlannerType.DIJKSTRA_DWA.value],
        default=PlannerType.ASTAR_DWA.value,
        help="Tổ hợp thuật toán quy hoạch mặc định cho đội robot.",
    )
    parser.add_argument(
        "--orders-json",
        type=str,
        default=None,
        help="Đường dẫn tùy chọn tới file lưu trữ đơn hàng JSON (mặc định: data/orders.json).",
    )
    parser.add_argument(
        "--lidar-noise",
        action="store_true",
        default=config.LIDAR_NOISE_ENABLED,
        help="Bật nhiễu Gaussian (sigma = 0.05 m) cho cảm biến LiDAR.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.DEFAULT_SEED,
        help="Seed ngẫu nhiên phục vụ tái hiện kết quả.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Khởi tạo GUI, bước thử vài chu kỳ rồi tự đóng sạch để xác minh tích hợp.",
    )
    return parser.parse_args(argv)


def _run_with_orders_path(args: argparse.Namespace, orders_path: Path) -> int:
    sim = Simulation(
        num_robots=args.robots,
        default_planner=PlannerType(args.planner),
        orders_json_path=orders_path,
        lidar_noise_enabled=bool(args.lidar_noise),
        seed=args.seed,
        auto_load_orders=not args.smoke_test,
    )

    root = tk.Tk()
    app = RestaurantApp(root=root, simulation=sim)
    root.protocol("WM_DELETE_WINDOW", app.shutdown)

    if args.smoke_test:
        # Chạy kiểm tra khói: gọi thử 2 bàn, Start, cập nhật vài bước, kiểm tra 6 lớp rồi đóng sạch
        app.on_call_table("T1")
        app.on_call_table("T2")
        app.on_start()
        for _ in range(5):
            sim.step()
        for var in app.layer_vars.values():
            var.set(not var.get())
        app.refresh_all(force=True)
        root.update_idletasks()
        app.shutdown()
        print("GUI smoke test: OK")
        return 0

    root.mainloop()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.orders_json is not None:
        return _run_with_orders_path(args, Path(args.orders_json))
    if args.smoke_test:
        with tempfile.TemporaryDirectory() as tmpdir:
            return _run_with_orders_path(args, Path(tmpdir) / "orders_smoke.json")
    return _run_with_orders_path(args, config.ORDERS_JSON_PATH)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
