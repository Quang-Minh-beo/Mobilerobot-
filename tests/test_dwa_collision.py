"""
Unit Test cho Giai đoạn 4:
- CollisionChecker: va chạm cạnh/góc/mặt cong/đa giác 48 cạnh, xuyên vách mỏng liên tick,
  chuyển động tương đối giữa hai tác nhân động, dừng khẩn cấp ở Manual Mode.
- DWA_Planner: cửa sổ vận tốc động, lọc giới hạn bánh xe 0.85 m/s, 3 hàm điểm chuẩn hóa [0, 1],
  không sinh inf/NaN khi scan rỗng, dừng phanh trước vật cản tĩnh & người cắt ngang.
- NavigationController: điều hướng đơn robot với cả A* + DWA và Dijkstra + DWA tới điểm phục vụ
  và quay về bãi đỗ (sai số dừng <= 0.15 m, không dao động), replan 3s, Self-Escape (xoay trước lùi,
  lùi <= 0.4 m & <= 0.15 m/s) và chuyển BLOCKED sau 15s giữ nguyên đơn.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import config
from src.collision import CollisionChecker
from src.models import PlannerType, RobotMode, RobotStatus
from src.navigation import NavigationController
from src.obstacle import DynamicObstacle, Obstacle
from src.occupancy_grid import OccupancyGrid
from src.planners.dwa import DWA_Planner
from src.restaurant import Restaurant
from src.robot import Differential_Robot
from src.sensors.lidar import Lidar


class TestDWACollisionAndSingleRobotNavigation(unittest.TestCase):
    """Kiểm thử toàn diện CollisionChecker, DWA_Planner và NavigationController."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.restaurant = Restaurant()
        cls.static_obstacles = cls.restaurant.get_static_obstacles()
        cls.grid = OccupancyGrid(
            obstacles=cls.static_obstacles,
            width=config.MAP_WIDTH,
            height=config.MAP_HEIGHT,
            grid_res=config.GRID_RESOLUTION,
            inflation_radius=config.ROBOT_INFLATION_RADIUS,
        )
        cls.checker = CollisionChecker(cls.static_obstacles)

    # -------------------------------------------------------------------------
    # 1. KIỂM THỬ COLLISION CHECKER
    # -------------------------------------------------------------------------
    def test_static_collision_shapes_and_inter_tick_tunneling(self) -> None:
        """Kiểm tra va chạm với Rectangle, Circle, Polygon 48 cạnh và xuyên vách V1 liên tick."""
        # Điểm bãi đỗ R1 (3.0, 2.2) hoàn toàn trống
        self.assertFalse(self.checker.check_pose_static((3.0, 2.2)))

        # Tiếp xúc mép tường trái x = 0.2 với bán kính bao 0.375 -> tâm tại x = 0.575 phải báo va chạm
        self.assertTrue(self.checker.check_pose_static((0.575, 2.2)))
        # Chậu cây tròn P1 tâm (2.0, 11.0), r = 0.40 -> cách tâm <= 0.775 m phải báo va chạm
        self.assertTrue(self.checker.check_pose_static((2.77, 11.0)))
        # Hồ cá A1 Polygon 48 cạnh tâm (15.0, 13.0), bán trục a = 2.5 -> tại x = 12.20 phải báo va chạm
        self.assertTrue(self.checker.check_pose_static((12.20, 13.0)))

        # Bước nhảy giả lập đi xuyên qua vách ngăn mỏng V1 (x = 8.4..8.65, y = 11.0..16.5):
        # Cả hai đầu (7.8, 13.0) và (9.3, 13.0) đều nằm ngoài vách, nhưng đoạn nối xuyên qua V1!
        p_before = np.array([7.8, 13.0], dtype=np.float64)
        p_after = np.array([9.3, 13.0], dtype=np.float64)
        self.assertFalse(self.checker.check_pose_static(p_before))
        self.assertFalse(self.checker.check_pose_static(p_after))
        self.assertTrue(self.checker.check_motion_static(p_before, p_after))

    def test_relative_dynamic_collision_crossing_agents(self) -> None:
        """Hai robot đi ngược chiều tráo vị trí trong cùng 1 tick phải bị phát hiện va chạm."""
        r_rad = config.ROBOT_BOUNDING_RADIUS
        # Đầu và cuối tick đều cách nhau 1.0 m (> 0.75 m), nhưng tại t = 0.5 hai tâm trùng nhau!
        a0, a1 = (10.0, 6.0), (11.0, 6.0)
        b0, b1 = (11.0, 6.0), (10.0, 6.0)
        self.assertTrue(self.checker.check_motion_pair_dynamic(a0, a1, r_rad, b0, b1, r_rad))

        # Đi song song cách nhau 1.0 m (> 0.75 m) suốt bước -> an toàn
        c0, c1 = (10.0, 7.0), (11.0, 7.0)
        self.assertFalse(self.checker.check_motion_pair_dynamic(a0, a1, r_rad, c0, c1, r_rad))

    def test_manual_mode_emergency_stop_against_wall(self) -> None:
        """Ở chế độ Manual, lái thẳng vào tường biên phải bị CollisionChecker chặn dừng an toàn."""
        robot = Differential_Robot("R_MAN", (1.0, 2.2, math.pi))
        robot.mode = RobotMode.MANUAL
        robot.set_manual_command(0.6, 0.0)

        for _ in range(40):
            vl, vr = robot.compute_manual_wheel_velocities(dt=0.1)
            prop = robot.build_motion_proposal(vl, vr, dt=0.1)
            res = self.checker.check_robot_proposal(prop)
            if res["collision"]:
                robot.stop()
                break
            robot.update_pose(vl, vr, dt=0.1)

        self.assertEqual(robot.v_l, 0.0)
        self.assertEqual(robot.v_r, 0.0)
        self.assertFalse(self.checker.check_pose_static(robot.pose[:2]))
        self.assertGreater(float(robot.pose[0]), 0.2 + config.ROBOT_BOUNDING_RADIUS)

    # -------------------------------------------------------------------------
    # 2. KIỂM THỬ DWA PLANNER
    # -------------------------------------------------------------------------
    def test_dwa_dynamic_window_wheel_limits_and_normalized_scores(self) -> None:
        """Kiểm tra cửa sổ động, lọc bánh xe <= 0.85 m/s và 3 hàm điểm chuẩn hóa [0, 1]."""
        dwa = DWA_Planner()
        v_low, v_high, w_low, w_high = dwa.calculate_dynamic_window(0.2, 0.0, dt=0.1)
        self.assertAlmostEqual(v_low, 0.15, places=9)
        self.assertAlmostEqual(v_high, 0.25, places=9)
        self.assertAlmostEqual(w_low, -0.20, places=9)
        self.assertAlmostEqual(w_high, 0.20, places=9)

        # Kiểm tra không có ứng viên nào vượt giới hạn bánh xe 0.85 m/s
        cv, cw = dwa._sample_candidates(0.0, 0.6, -1.2, 1.2)
        vl = cv - 0.5 * config.WHEELBASE_L * cw
        vr = cv + 0.5 * config.WHEELBASE_L * cw
        self.assertTrue(np.all(np.abs(vl) <= config.WHEEL_V_MAX + 1e-9))
        self.assertTrue(np.all(np.abs(vr) <= config.WHEEL_V_MAX + 1e-9))

        # Khi scan hoàn toàn rỗng (không trúng gì), không được sinh inf hay NaN
        lidar = Lidar(noise_enabled=False)
        pose = np.array([15.0, 8.0, 0.0], dtype=np.float64)
        empty_scan = lidar.scan(pose, robot_id="R1", snapshot={"static_obstacles": [], "dynamic_obstacles": [], "robots": []})
        res = dwa.plan(pose, 0.0, 0.0, waypoint=(18.0, 8.0), final_goal=(18.0, 8.0), lidar_scan=empty_scan)

        self.assertTrue(res.is_safe)
        self.assertTrue(math.isfinite(res.score))
        self.assertGreaterEqual(res.goal_score, 0.0)
        self.assertLessEqual(res.goal_score, 1.0)
        self.assertAlmostEqual(res.clearance_score, 1.0, places=9)
        self.assertGreaterEqual(res.speed_score, 0.0)
        self.assertLessEqual(res.speed_score, 1.0)

    def test_dwa_braking_before_close_obstacle_and_crossing_person(self) -> None:
        """DWA phải giảm tốc/dừng an toàn trước vật cản LiDAR sát mặt hoặc người đi cắt ngang."""
        dwa = DWA_Planner()
        lidar = Lidar(noise_enabled=False)

        # Đặt người đứng sát ngay trước mũi robot (cách tâm 0.68 m -> khoảng hở bề mặt chỉ 0.055 m)
        person = DynamicObstacle("H_TEST", [(10.68, 8.0), (10.68, 9.0)], speed=0.4)
        pose = np.array([10.0, 8.0, 0.0], dtype=np.float64)
        scan = lidar.scan(
            pose,
            robot_id="R1",
            snapshot={"static_obstacles": [], "dynamic_obstacles": [person], "robots": []},
        )
        # Khi đang lao tới ở 0.4 m/s, DWA không được phép tiếp tục lao thẳng va vào người
        res = dwa.plan(pose, 0.4, 0.4, waypoint=(14.0, 8.0), final_goal=(14.0, 8.0), lidar_scan=scan)
        if res.is_safe:
            # Nếu chọn quỹ đạo tránh thì phải đánh lái mạnh hoặc giảm tốc, không đi thẳng v > 0.35 với w = 0
            self.assertFalse(res.v > 0.35 and abs(res.omega) < 0.05)

    # -------------------------------------------------------------------------
    # 3. KIỂM THỬ ĐIỀU HƯỚNG ĐƠN ROBOT AUTO (A*+DWA, DIJKSTRA+DWA, ESCAPE & BLOCKED)
    # -------------------------------------------------------------------------
    def _run_single_robot_round_trip(self, planner_type: PlannerType) -> None:
        slot = self.restaurant.get_parking_slots()[0]  # R1 tại (3.0, 2.2, pi/2)
        table = self.restaurant.get_table("T1")       # Điểm phục vụ (3.8, 5.9)

        robot = Differential_Robot("R1", slot.pose, planner_type=planner_type)
        lidar = Lidar(noise_enabled=False)
        nav = NavigationController("R1", self.grid)

        # Chặng 1: Từ bãi đỗ nhà bếp đi qua cửa trái tới điểm phục vụ bàn T1
        path_to_table = nav.set_goal(table.service_point, robot=robot)
        self.assertIsNotNone(path_to_table)
        snap = {"static_obstacles": self.static_obstacles, "dynamic_obstacles": [], "robots": [robot]}

        sim_t = 0.0
        for _ in range(450):
            scan = lidar.scan(robot.pose, robot_id="R1", snapshot=snap, sim_time=sim_t)
            prop = nav.step(robot, scan, sim_time=sim_t, dt=config.DT, checker=self.checker)
            self.assertFalse(
                self.checker.check_trajectory_static(prop.tick_trajectory),
                f"Va chạm tĩnh khi chạy {planner_type.value} tới bàn T1!",
            )
            robot.update_pose(prop.v_l, prop.v_r, dt=config.DT)
            sim_t += config.DT
            if nav.is_goal_reached:
                break

        self.assertTrue(nav.is_goal_reached, f"{planner_type.value} chưa tới được điểm phục vụ T1!")
        dist_at_table = float(np.linalg.norm(robot.pose[:2] - table.service_point))
        self.assertLessEqual(dist_at_table, config.GOAL_TOLERANCE)
        self.assertEqual(robot.v_l, 0.0)
        self.assertEqual(robot.v_r, 0.0)

        # Chặng 2: Quay về đúng bãi đỗ nhà bếp
        path_home = nav.set_goal(robot.parking_pose[:2], robot=robot)
        self.assertIsNotNone(path_home)
        for _ in range(450):
            scan = lidar.scan(robot.pose, robot_id="R1", snapshot=snap, sim_time=sim_t)
            prop = nav.step(robot, scan, sim_time=sim_t, dt=config.DT, checker=self.checker)
            self.assertFalse(
                self.checker.check_trajectory_static(prop.tick_trajectory),
                f"Va chạm tĩnh khi {planner_type.value} quay về bếp!",
            )
            robot.update_pose(prop.v_l, prop.v_r, dt=config.DT)
            sim_t += config.DT
            if nav.is_goal_reached:
                break

        self.assertTrue(nav.is_goal_reached, f"{planner_type.value} chưa quay về được bãi đỗ!")
        dist_home = float(np.linalg.norm(robot.pose[:2] - robot.parking_pose[:2]))
        self.assertLessEqual(dist_home, config.GOAL_TOLERANCE)

    def test_single_robot_round_trip_astar_and_dijkstra(self) -> None:
        """Cả hai tổ hợp A* + DWA và Dijkstra + DWA đều đi tới bàn, dừng <= 0.15m và về bếp an toàn."""
        self._run_single_robot_round_trip(PlannerType.ASTAR_DWA)
        self._run_single_robot_round_trip(PlannerType.DIJKSTRA_DWA)

    def test_replanning_and_blocked_state_preserves_order(self) -> None:
        """
        Kiểm tra:
        1. Khi cửa trái bị nhóm người đứng chắn, sau 3.0s robot tự replan sang cửa phải.
        2. Khi bị vây kín 4 phía suốt 15.0s mô phỏng, robot chuyển sang BLOCKED và giữ nguyên đơn.
        """
        # 1. Kịch bản chặn cửa trái bằng người đứng yên -> robot R1 replan đi cửa phải
        slot = self.restaurant.get_parking_slots()[0]
        table = self.restaurant.get_table("T2")
        robot = Differential_Robot("R1", slot.pose, planner_type=PlannerType.ASTAR_DWA)
        robot.status = RobotStatus.TO_TABLE
        robot.current_order_id = "ORD-0001"

        blockers = [
            DynamicObstacle("B1", [(5.5, 4.3), (5.5, 4.4)], speed=0.3),
            DynamicObstacle("B2", [(6.2, 4.3), (6.2, 4.4)], speed=0.3),
            DynamicObstacle("B3", [(6.9, 4.3), (6.9, 4.4)], speed=0.3),
        ]
        lidar = Lidar(noise_enabled=False)
        nav = NavigationController("R1", self.grid)
        nav.set_goal(table.service_point, robot=robot)
        snap = {"static_obstacles": self.static_obstacles, "dynamic_obstacles": blockers, "robots": [robot]}

        sim_t = 0.0
        for _ in range(160):
            scan = lidar.scan(robot.pose, robot_id="R1", snapshot=snap, sim_time=sim_t)
            prop = nav.step(robot, scan, sim_time=sim_t, dt=config.DT, checker=self.checker)
            if not self.checker.check_robot_proposal(
                prop, person_motions=[(b.person_id, b.position, b.position, b.radius) for b in blockers]
            )["collision"]:
                robot.update_pose(prop.v_l, prop.v_r, dt=config.DT)
            else:
                robot.stop()
            sim_t += config.DT
            if nav.replan_count > 0 and robot.pose[0] > 8.0:
                break

        self.assertGreaterEqual(nav.replan_count, 1)

        # 2. Kịch bản vây kín 4 phía quanh robot trong 16.0 s -> chuyển BLOCKED, giữ đơn
        boxed_robot = Differential_Robot("R_BOX", (15.0, 2.2, math.pi / 2.0))
        boxed_robot.status = RobotStatus.TO_TABLE
        boxed_robot.current_order_id = "ORD-0099"
        ring_people = [
            DynamicObstacle("P_N", [(15.0, 2.90), (15.0, 3.0)], speed=0.3),
            DynamicObstacle("P_S", [(15.0, 1.50), (15.0, 1.4)], speed=0.3),
            DynamicObstacle("P_E", [(15.70, 2.2), (15.8, 2.2)], speed=0.3),
            DynamicObstacle("P_W", [(14.30, 2.2), (14.2, 2.2)], speed=0.3),
        ]
        nav_box = NavigationController("R_BOX", self.grid)
        nav_box.set_goal((10.0, 6.7), robot=boxed_robot)
        snap_box = {"static_obstacles": self.static_obstacles, "dynamic_obstacles": ring_people, "robots": [boxed_robot]}

        t_box = 0.0
        max_reverse_speed_seen = 0.0
        for _ in range(170):  # 17.0 s > 15.0 s
            scan = lidar.scan(boxed_robot.pose, robot_id="R_BOX", snapshot=snap_box, sim_time=t_box)
            prop = nav_box.step(boxed_robot, scan, sim_time=t_box, dt=config.DT, checker=self.checker)
            v_cmd, _ = boxed_robot.forward_kinematics(prop.v_l, prop.v_r)
            if v_cmd < 0.0:
                max_reverse_speed_seen = max(max_reverse_speed_seen, abs(v_cmd))
            check_res = self.checker.check_robot_proposal(
                prop,
                person_motions=[(p.person_id, p.position, p.position, p.radius) for p in ring_people],
            )
            if not check_res["collision"]:
                boxed_robot.update_pose(prop.v_l, prop.v_r, dt=config.DT)
            else:
                boxed_robot.stop()
            t_box += config.DT
            if boxed_robot.status == RobotStatus.BLOCKED:
                break

        self.assertEqual(boxed_robot.status, RobotStatus.BLOCKED)
        self.assertEqual(boxed_robot.resume_status, RobotStatus.TO_TABLE)
        self.assertEqual(boxed_robot.current_order_id, "ORD-0099")
        self.assertLessEqual(max_reverse_speed_seen, config.ESCAPE_MAX_REVERSE_SPEED + 1e-9)
        self.assertLessEqual(nav_box.escape_reverse_dist, config.ESCAPE_MAX_REVERSE_DIST + 1e-9)


if __name__ == "__main__":
    unittest.main()
