"""
Integration Test cho Giai đoạn 6:
- Quản lý đội nhiều robot (thêm/xóa/chọn, không giới hạn cứng 5 robot, chỉ xóa IDLE tại bãi đỗ).
- Hành vi điều khiển phiên: Manual, Pause, Stop All (dừng robot, giữ đơn, 6 người vẫn đi), Reset.
- Tương tác nhiều robot tại cửa bếp / đầu vách hẹp (nhường đường, không va chạm dây chuyền).
- Nghiệm thu phục vụ đủ 10/10 bàn ăn và TẤT CẢ robot quay về đúng bãi đỗ bếp (IDLE):
  + Kịch bản tĩnh (0 người động).
  + Kịch bản động đầy đủ: 5 robot + 6 người di chuyển + 10 bàn gọi đồng thời, kiểm chứng trên
    CẢ HAI lựa chọn quy hoạch: A* + DWA và Dijkstra + DWA (0 giao cắt hình học ở mọi tick!).
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

import config
from src.models import OrderStatus, PlannerType, RobotMode, RobotStatus
from src.simulation import Simulation


class TestMultiRobotSimulation(unittest.TestCase):
    """Kiểm thử tích hợp toàn diện FleetManager và vòng lặp 10 bước của Simulation."""

    def _assert_zero_geometric_overlap(self, sim: Simulation) -> None:
        """Giám sát bất biến an toàn ở mọi tick: 0 va chạm tĩnh, robot-người, robot-robot, người-tĩnh."""
        robots = list(sim.fleet.robots.values())
        people = sim.restaurant.get_dynamic_obstacles()

        for rob in robots:
            self.assertFalse(
                sim.checker.check_pose_static(rob.pose[:2], radius=rob.bounding_radius - 1e-6),
                f"Robot {rob.robot_id} giao cắt vật cản tĩnh tại {rob.pose[:2]} (t={sim.sim_time:.1f}s)!",
            )

        for person in people:
            self.assertFalse(
                sim.checker.check_pose_static(person.position, radius=person.radius - 1e-6),
                f"Người {person.person_id} đi xuyên vật cản tĩnh tại {person.position} (t={sim.sim_time:.1f}s)!",
            )

        for i in range(len(robots)):
            for j in range(i + 1, len(robots)):
                d_rr = float(np.linalg.norm(robots[i].pose[:2] - robots[j].pose[:2]))
                self.assertGreaterEqual(
                    d_rr,
                    2.0 * config.ROBOT_BOUNDING_RADIUS - 1e-5,
                    f"Va chạm giữa {robots[i].robot_id} và {robots[j].robot_id} (d={d_rr:.3f}m, t={sim.sim_time:.1f}s)!",
                )

        for rob in robots:
            for person in people:
                d_rp = float(np.linalg.norm(rob.pose[:2] - person.position))
                self.assertGreaterEqual(
                    d_rp,
                    config.ROBOT_BOUNDING_RADIUS + person.radius - 1e-5,
                    f"Va chạm giữa {rob.robot_id} và người {person.person_id} (d={d_rp:.3f}m, t={sim.sim_time:.1f}s)!",
                )

    def test_fleet_capacity_not_hardcoded_and_safe_remove_rules(self) -> None:
        """
        Kiểm tra:
        - Cấu hình 6 bãi đỗ cho phép tạo 6 robot (> 5, không hard-code 5).
        - Từ chối xóa robot đang bận (TO_TABLE / RETURNING); chỉ xóa được robot IDLE tại bãi đỗ.
        """
        extra_slots = list(config.PARKING_SLOTS) + [
            {"slot_id": "P_R6", "default_robot_id": "R6", "x": 6.0, "y": 2.2, "theta": math.pi / 2.0}
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            sim = Simulation(
                num_robots=5,
                orders_json_path=Path(tmpdir) / "orders.json",
                parking_slots_cfg=extra_slots,
            )
            self.assertEqual(len(sim.fleet.robots), 5)
            # Thêm robot thứ 6 thành công
            r6_id = sim.add_robot()
            self.assertEqual(r6_id, "R6")
            self.assertEqual(len(sim.fleet.robots), 6)
            # Hết bãi đỗ -> từ chối thêm robot thứ 7
            self.assertIsNone(sim.add_robot())

            # Giao đơn cho 1 robot -> không được phép xóa robot đang bận
            sim.call_table("T1")
            sim.start()
            sim.step()
            busy_rids = [r.robot_id for r in sim.fleet.robots.values() if r.status != RobotStatus.IDLE]
            self.assertEqual(len(busy_rids), 1)
            self.assertFalse(sim.remove_robot(busy_rids[0]))

            # Xóa robot IDLE tại bãi đỗ thành công
            idle_rids = [r.robot_id for r in sim.fleet.robots.values() if r.status == RobotStatus.IDLE]
            self.assertTrue(sim.remove_robot(idle_rids[0]))
            self.assertEqual(len(sim.fleet.robots), 5)

    def test_pause_stop_all_manual_and_reset_preserve_order_invariants(self) -> None:
        """
        Kiểm tra ngữ nghĩa:
        - Pause: đóng băng sim_time, robot và người.
        - Stop All: dừng robot và giữ đơn, nhưng 6 người VẪN DI CHUYỂN khi simulation đang chạy.
        - Manual: bảo toàn đơn, tạm dừng đồng hồ phục vụ; quay lại Auto tiếp tục hoàn thành.
        - Reset: xếp lại đơn chưa xong về PENDING, giữ nguyên lịch sử SERVED.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            sim = Simulation(orders_json_path=Path(tmpdir) / "orders.json", seed=42)
            oid = sim.call_table("T1")
            self.assertIsNotNone(oid)
            sim.start()

            for _ in range(15):
                sim.step()

            # Kiểm tra Pause đóng băng hoàn toàn
            t_before = sim.sim_time
            p0_before = sim.restaurant.get_dynamic_obstacles()[0].position.copy()
            sim.pause()
            sim.step()
            self.assertEqual(sim.sim_time, t_before)
            np.testing.assert_allclose(sim.restaurant.get_dynamic_obstacles()[0].position, p0_before)

            # Kiểm tra Stop All: robot đứng yên giữ đơn, nhưng người vẫn bước đi!
            sim.start()
            assigned_rob = next(r for r in sim.fleet.robots.values() if r.current_order_id == oid)
            r_pose_before = assigned_rob.pose.copy()
            people_before = [p.position.copy() for p in sim.restaurant.get_dynamic_obstacles()]

            sim.stop_all()
            for _ in range(10):
                sim.step()

            np.testing.assert_allclose(assigned_rob.pose, r_pose_before, atol=1e-12)
            self.assertEqual(assigned_rob.current_order_id, oid)
            people_moved = any(
                float(np.linalg.norm(p.position - pb)) > 0.05
                for p, pb in zip(sim.restaurant.get_dynamic_obstacles(), people_before)
            )
            self.assertTrue(people_moved, "Khi Stop All mà simulation đang chạy, 6 người vẫn phải di chuyển!")

            # Nhấn Start trở lại -> khôi phục robot tiếp tục nhiệm vụ; thử chuyển Manual rồi về Auto
            sim.start()
            self.assertTrue(sim.set_robot_mode(assigned_rob.robot_id, RobotMode.MANUAL))
            self.assertEqual(assigned_rob.current_order_id, oid)
            sim.step()
            self.assertTrue(sim.set_robot_mode(assigned_rob.robot_id, RobotMode.AUTO))
            self.assertEqual(assigned_rob.current_order_id, oid)

            # Kiểm tra Reset xếp lại đơn chưa xong về PENDING
            sim.reset()
            self.assertFalse(sim.running)
            self.assertEqual(len(sim.orders.get_pending_orders()), 1)
            self.assertEqual(sim.orders.get_pending_orders()[0].order_id, oid)

    def test_doorway_conflict_yielding_and_no_chain_collision(self) -> None:
        """Hai robot đi ngược chiều qua cùng cửa bếp trái và robot thứ 3 nối đuôi không va chạm."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sim = Simulation(num_robots=3, orders_json_path=Path(tmpdir) / "orders.json")
            sim.restaurant.dynamic_obstacles.clear()  # Cô lập kiểm thử xung đột thuần robot-robot

            r1 = sim.fleet.robots["R1"]
            r2 = sim.fleet.robots["R2"]
            r3 = sim.fleet.robots["R3"]

            # R1 từ dưới bếp đi lên qua cửa trái; R2 đang ở trên cửa trái đi xuống bếp; R3 đi ngay sau R1
            r1.pose = np.array([6.2, 3.3, math.pi / 2.0], dtype=np.float64)
            r3.pose = np.array([6.2, 2.1, math.pi / 2.0], dtype=np.float64)
            r2.pose = np.array([6.2, 5.4, -math.pi / 2.0], dtype=np.float64)

            r1.status = RobotStatus.TO_TABLE
            r3.status = RobotStatus.TO_TABLE
            r2.status = RobotStatus.RETURNING
            sim.fleet.controllers["R1"].set_goal((3.8, 5.9), robot=r1)
            sim.fleet.controllers["R3"].set_goal((10.0, 6.7), robot=r3)
            sim.fleet.controllers["R2"].set_goal(r2.parking_pose[:2], robot=r2)

            sim.start()
            for _ in range(350):
                sim.step()
                self._assert_zero_geometric_overlap(sim)
                if (
                    float(np.linalg.norm(r1.pose[:2] - np.array([3.8, 5.9]))) <= 0.20
                    and r2.status == RobotStatus.IDLE
                ):
                    break

            self.assertEqual(r2.status, RobotStatus.IDLE)

    def _run_10_tables_scenario(
        self,
        planner_type: PlannerType,
        with_people: bool,
        seed: int = 42,
        max_sim_seconds: float = 600.0,
    ) -> dict[str, float]:
        with tempfile.TemporaryDirectory() as tmpdir:
            sim = Simulation(
                num_robots=5,
                default_planner=planner_type,
                orders_json_path=Path(tmpdir) / "orders.json",
                seed=seed,
                auto_load_orders=False,
            )
            if not with_people:
                sim.restaurant.dynamic_obstacles.clear()

            # Gọi đồng thời cả 10 bàn T1..T10
            for idx in range(1, 11):
                oid = sim.call_table(f"T{idx}")
                self.assertIsNotNone(oid)

            sim.start()
            max_ticks = int(round(max_sim_seconds / config.DT))
            completed = False

            for _ in range(max_ticks):
                sim.step()
                self._assert_zero_geometric_overlap(sim)

                if any(r.status == RobotStatus.BLOCKED for r in sim.fleet.robots.values()):
                    break

                served_count = len(sim.orders.get_served_history())
                all_idle_home = all(
                    r.status == RobotStatus.IDLE
                    and r.current_order_id is None
                    and float(np.linalg.norm(r.pose[:2] - r.parking_pose[:2])) <= config.GOAL_TOLERANCE + 1e-6
                    for r in sim.fleet.robots.values()
                )
                if served_count == 10 and all_idle_home:
                    completed = True
                    break

            blocked_robots = [r.robot_id for r in sim.fleet.robots.values() if r.status == RobotStatus.BLOCKED]
            self.assertEqual(
                blocked_robots,
                [],
                f"[{planner_type.value}, people={with_people}] Phát hiện robot rơi vào BLOCKED: {blocked_robots}",
            )
            self.assertTrue(
                completed,
                f"[{planner_type.value}, people={with_people}] Chưa hoàn thành 10/10 bàn & về bếp sau "
                f"{sim.sim_time:.1f}s (served={len(sim.orders.get_served_history())}/10)!",
            )
            return {"sim_time": sim.sim_time, "replans": float(sim.get_snapshot()["stats"]["total_replans"])}

    def test_static_10_tables_served_and_returned_to_kitchen(self) -> None:
        """Kịch bản không có người động: 5 robot phục vụ đủ 10/10 bàn và về đúng bãi đỗ bếp."""
        metrics = self._run_10_tables_scenario(PlannerType.ASTAR_DWA, with_people=False, max_sim_seconds=450.0)
        self.assertLess(metrics["sim_time"], 450.0)

    def test_dynamic_5_robots_6_people_10_tables_astar_and_dijkstra(self) -> None:
        """
        Tiêu chí nghiệm thu cốt lõi: 5 robot + 6 người di chuyển + 10 bàn gọi đồng thời,
        phục vụ đủ 10/10 bàn và toàn bộ robot về đúng bãi đỗ IDLE trên CẢ HAI bộ quy hoạch
        A* + DWA và Dijkstra + DWA với 0 va chạm ở mọi tick!
        """
        res_astar = self._run_10_tables_scenario(
            PlannerType.ASTAR_DWA, with_people=True, seed=42, max_sim_seconds=900.0
        )
        res_dijkstra = self._run_10_tables_scenario(
            PlannerType.DIJKSTRA_DWA, with_people=True, seed=42, max_sim_seconds=900.0
        )
        self.assertLess(res_astar["sim_time"], 900.0)
        self.assertLess(res_dijkstra["sim_time"], 900.0)


if __name__ == "__main__":
    unittest.main()
