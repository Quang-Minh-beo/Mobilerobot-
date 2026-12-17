"""
Kiểm thử Hiệu năng, So sánh thực đo A* vs Dijkstra và Độ bền 30 phút mô phỏng (Giai đoạn 8):
1. So sánh thực đo A* và Dijkstra trên toàn bộ 50 cặp (bãi đỗ, điểm phục vụ):
   - Cùng chi phí đường tối ưu trong sai số <= 1e-9.
   - A* mở rộng trung bình ít ô lưới hơn hẳn Dijkstra nhờ hàm heuristic octile chấp nhận được.
2. Đo hiệu năng thời gian thực mỗi tick (5 robot đang hoạt động + 6 người di chuyển + LiDAR + DWA):
   - Khẳng định phân vị thứ 95: p95(t_tick) < 100.0 ms.
3. Kiểm thử độ bền chạy dài (Endurance >= 30 phút mô phỏng = 18.000 ticks với dt = 0.1 s) trên
   NHIỀU SEED (seed=42 và seed=101):
   - Kiểm tra 0 va chạm hình học ở mọi tick.
   - Kiểm tra giới hạn cứng bộ nhớ: LocalMap <= 10.000 ô tĩnh/robot, trajectory <= 3.000 điểm/robot.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
from typing import Optional
import unittest

import numpy as np

import config
from src.models import PlannerType, RobotStatus
from src.occupancy_grid import OccupancyGrid
from src.planners.astar import AStarPlanner
from src.planners.dijkstra import DijkstraPlanner
from src.restaurant import Restaurant
from src.simulation import Simulation


class TestPerformanceAndEndurance(unittest.TestCase):
    """Bộ kiểm thử hiệu năng tính toán, tối ưu thuật toán và độ bền dài hạn."""

    @staticmethod
    def _fast_check_zero_overlap(sim: Simulation) -> Optional[str]:
        """Kiểm tra nhanh không giao cắt hình học ở mỗi tick cho kịch bản chạy dài 18.000 ticks."""
        robots = list(sim.fleet.robots.values())
        people = sim.restaurant.get_dynamic_obstacles()

        for rob in robots:
            hit = sim.checker.find_pose_static_collision(rob.pose[:2], radius=rob.bounding_radius - 1e-6)
            if hit is not None:
                return f"Robot {rob.robot_id} giao cắt vật cản tĩnh {hit} tại t={sim.sim_time:.1f}s"

        for p in people:
            hit_p = sim.checker.find_pose_static_collision(p.position, radius=p.radius - 1e-6)
            if hit_p is not None:
                return f"Người {p.person_id} giao cắt vật cản tĩnh {hit_p} tại t={sim.sim_time:.1f}s"

        if len(robots) >= 2:
            r_pos = np.array([r.pose[:2] for r in robots], dtype=np.float64)
            diff_rr = r_pos[:, None, :] - r_pos[None, :, :]
            dist_rr = np.hypot(diff_rr[:, :, 0], diff_rr[:, :, 1])
            np.fill_diagonal(dist_rr, np.inf)
            min_rr = float(np.min(dist_rr))
            if min_rr < 2.0 * config.ROBOT_BOUNDING_RADIUS - 1e-5:
                return f"Va chạm robot-robot (d_min={min_rr:.4f}m) tại t={sim.sim_time:.1f}s"

            if people:
                p_pos = np.array([p.position for p in people], dtype=np.float64)
                diff_rp = r_pos[:, None, :] - p_pos[None, :, :]
                dist_rp = np.hypot(diff_rp[:, :, 0], diff_rp[:, :, 1])
                min_rp = float(np.min(dist_rp))
                if min_rp < config.ROBOT_BOUNDING_RADIUS + config.PERSON_RADIUS - 1e-5:
                    return f"Va chạm robot-người (d_min={min_rp:.4f}m) tại t={sim.sim_time:.1f}s"

        return None

    def test_astar_vs_dijkstra_empirical_comparison_50_pairs(self) -> None:
        """So sánh thực đo A* và Dijkstra trên 50 cặp bãi đỗ - bàn ăn."""
        restaurant = Restaurant(seed=42)
        grid = OccupancyGrid(
            obstacles=restaurant.get_static_obstacles(),
            width=config.MAP_WIDTH,
            height=config.MAP_HEIGHT,
            grid_res=config.GRID_RESOLUTION,
            inflation_radius=config.ROBOT_INFLATION_RADIUS,
        )
        astar = AStarPlanner(grid)
        dijkstra = DijkstraPlanner(grid)

        astar_nodes: list[int] = []
        dijk_nodes: list[int] = []
        astar_ms: list[float] = []
        dijk_ms: list[float] = []

        for slot in restaurant.get_parking_slots():
            for tid, table in restaurant.tables.items():
                p_a = astar.plan(slot.pose[:2], table.service_point)
                p_d = dijkstra.plan(slot.pose[:2], table.service_point)
                self.assertIsNotNone(p_a, f"A* thất bại trên cặp {slot.slot_id}->{tid}")
                self.assertIsNotNone(p_d, f"Dijkstra thất bại trên cặp {slot.slot_id}->{tid}")

                st_a = astar.last_stats
                st_d = dijkstra.last_stats
                assert st_a is not None and st_d is not None
                self.assertLessEqual(abs(st_a.path_cost - st_d.path_cost), 1e-9)

                astar_nodes.append(st_a.expanded_nodes)
                dijk_nodes.append(st_d.expanded_nodes)
                astar_ms.append(st_a.elapsed_time * 1000.0)
                dijk_ms.append(st_d.elapsed_time * 1000.0)

        mean_a_nodes = float(np.mean(astar_nodes))
        mean_d_nodes = float(np.mean(dijk_nodes))
        self.assertLess(
            mean_a_nodes,
            mean_d_nodes,
            f"A* ({mean_a_nodes:.1f} ô) phải duyệt trung bình ít ô hơn Dijkstra ({mean_d_nodes:.1f} ô)!",
        )

    def test_tick_latency_p95_under_100ms(self) -> None:
        """Đo thời gian tính toán mỗi tick với 5 robot đang chạy + 6 người: p95 < 100.0 ms."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sim = Simulation(
                num_robots=5,
                default_planner=PlannerType.ASTAR_DWA,
                orders_json_path=Path(tmpdir) / "orders_perf.json",
                seed=42,
                auto_load_orders=False,
            )
            for idx in range(1, 11):
                sim.call_table(f"T{idx}")
            sim.start()

            tick_ms: list[float] = []
            for _ in range(500):
                t0 = time.perf_counter()
                sim.step()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                tick_ms.append(dt_ms)

            arr = np.asarray(tick_ms, dtype=np.float64)
            p95_ms = float(np.percentile(arr, 95))
            mean_ms = float(np.mean(arr))
            self.assertLess(
                p95_ms,
                100.0,
                f"Vi phạm ngưỡng hiệu năng: p95 = {p95_ms:.2f} ms >= 100.0 ms (mean = {mean_ms:.2f} ms)!",
            )

    def test_30_minute_endurance_multiple_seeds_and_memory_bounds(self) -> None:
        """
        Chạy độ bền >= 30 phút mô phỏng (18.000 ticks x 0.1 s = 1800.0 s) trên NHIỀU SEED (42, 101):
        - Định kỳ phát sinh lại đơn cho các bàn rảnh để 5 robot hoạt động xuyên suốt 30 phút.
        - Xác nhận ở mọi tick: 0 giao cắt hình học, LocalMap <= 10.000 ô/robot, trajectory <= 3.000 điểm/robot.
        """
        target_ticks = 18000  # Đúng 30.0 phút mô phỏng (1800.0 s)

        for seed in (42, 101):
            with self.subTest(seed=seed):
                with tempfile.TemporaryDirectory() as tmpdir:
                    sim = Simulation(
                        num_robots=5,
                        default_planner=PlannerType.ASTAR_DWA,
                        orders_json_path=Path(tmpdir) / f"orders_endurance_{seed}.json",
                        seed=seed,
                        auto_load_orders=False,
                    )
                    sim.start()

                    table_ring = [f"T{i}" for i in range(1, 11)]
                    ring_cursor = 0
                    # Khởi đầu gọi 5 bàn, sau đó cứ mỗi 25s mô phỏng khách mới gọi thêm 2 bàn rảnh
                    for init_i in range(5):
                        sim.call_table(table_ring[init_i])
                    ring_cursor = 5

                    for tick_idx in range(target_ticks):
                        if tick_idx > 0 and tick_idx % 250 == 0:
                            added = 0
                            for _ in range(10):
                                tid = table_ring[ring_cursor % 10]
                                ring_cursor += 1
                                if not sim.orders.has_active_order(tid):
                                    sim.call_table(tid)
                                    added += 1
                                    if added >= 2:
                                        break

                        sim.step()

                        err = self._fast_check_zero_overlap(sim)
                        self.assertIsNone(err, f"[seed={seed}] {err}")

                        for rid, rob in sim.fleet.robots.items():
                            lmap = sim.fleet.local_maps[rid]
                            self.assertLessEqual(
                                len(lmap.static_cells),
                                config.LOCAL_MAP_MAX_STATIC_CELLS,
                                f"[seed={seed}] LocalMap của {rid} vượt ngưỡng 10.000 ô!",
                            )
                            self.assertLessEqual(
                                len(rob.trajectory),
                                config.MAX_TRAJECTORY_POINTS,
                                f"[seed={seed}] Quỹ đạo của {rid} vượt ngưỡng 3.000 điểm!",
                            )

                    self.assertGreaterEqual(sim.sim_time, 1800.0 - 1e-6)
                    self.assertGreaterEqual(
                        len(sim.orders.get_served_history()),
                        40,
                        f"[seed={seed}] Số đơn hoàn thành trong 30 phút quá thấp!",
                    )


if __name__ == "__main__":
    unittest.main()
