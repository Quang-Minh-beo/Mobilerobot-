"""
Unit Test cho Giai đoạn 1: Cấu hình, Hợp đồng dữ liệu và Động học Differential Drive Robot.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import config
from src.models import Order, OrderStatus, PlannerType, RobotMode, RobotStatus
from src.robot import Differential_Robot


class TestKinematicsAndModels(unittest.TestCase):
    """Kiểm thử toàn diện động học Differential_Robot và hợp đồng dữ liệu cơ sở."""

    def setUp(self) -> None:
        self.robot = Differential_Robot(
            robot_id="R1",
            parking_pose=(3.0, 2.2, 0.0),
            color=config.ROBOT_COLORS[0],
        )

    def test_config_validation_and_constants(self) -> None:
        """Kiểm tra các hằng số cốt lõi khớp tuyệt đối với kế hoạch."""
        config.validate_config()
        self.assertAlmostEqual(config.DT, 0.1, places=9)
        self.assertAlmostEqual(config.ROBOT_LENGTH, 0.60, places=9)
        self.assertAlmostEqual(config.ROBOT_WIDTH, 0.45, places=9)
        self.assertAlmostEqual(config.WHEELBASE_L, 0.40, places=9)
        self.assertAlmostEqual(config.ROBOT_BOUNDING_RADIUS, 0.375, places=9)
        self.assertAlmostEqual(config.ROBOT_INFLATION_RADIUS, 0.475, places=9)
        self.assertAlmostEqual(config.WHEEL_V_MAX, 0.85, places=9)

    def test_fk_ik_round_trip(self) -> None:
        """Kiểm tra tính đối xứng hai chiều giữa Forward Kinematics và Inverse Kinematics."""
        test_pairs = [
            (0.0, 0.0),
            (0.6, 0.0),
            (-0.2, 0.0),
            (0.0, 1.2),
            (0.0, -1.2),
            (0.45, 0.8),
            (-0.1, -0.75),
        ]
        for v_in, w_in in test_pairs:
            v_l, v_r = self.robot.inverse_kinematics(v_in, w_in)
            v_out, w_out = self.robot.forward_kinematics(v_l, v_r)
            self.assertAlmostEqual(v_in, v_out, places=9)
            self.assertAlmostEqual(w_in, w_out, places=9)

    def test_straight_line_motion(self) -> None:
        """Khi v_l = v_r = 0.5 m/s, theta = 0, sau 10 bước dt=0.1s robot đi thẳng đúng 0.5 m."""
        for _ in range(10):
            self.robot.update_pose(0.5, 0.5, dt=0.1)
        self.assertAlmostEqual(float(self.robot.pose[0]), 3.5, places=9)
        self.assertAlmostEqual(float(self.robot.pose[1]), 2.2, places=9)
        self.assertAlmostEqual(float(self.robot.pose[2]), 0.0, places=9)

    def test_in_place_rotation(self) -> None:
        """Khi v_r = -v_l = 0.2 m/s (L = 0.4 m), v = 0, omega = 1.0 rad/s, tâm đứng yên."""
        v, omega = self.robot.forward_kinematics(-0.2, 0.2)
        self.assertAlmostEqual(v, 0.0, places=9)
        self.assertAlmostEqual(omega, 1.0, places=9)

        for _ in range(5):
            self.robot.update_pose(-0.2, 0.2, dt=0.1)
        self.assertAlmostEqual(float(self.robot.pose[0]), 3.0, places=9)
        self.assertAlmostEqual(float(self.robot.pose[1]), 2.2, places=9)
        self.assertAlmostEqual(float(self.robot.pose[2]), 0.5, places=9)

    def test_circular_arc_turning_direction(self) -> None:
        """Khi v_r > v_l thì rẽ trái (y tăng, theta dương); khi v_l > v_r thì rẽ phải."""
        for _ in range(5):
            self.robot.update_pose(0.2, 0.4, dt=0.1)
        self.assertGreater(float(self.robot.pose[0]), 3.0)
        self.assertGreater(float(self.robot.pose[1]), 2.2)
        self.assertGreater(float(self.robot.pose[2]), 0.0)

        self.robot.reset()
        for _ in range(5):
            self.robot.update_pose(0.4, 0.2, dt=0.1)
        self.assertGreater(float(self.robot.pose[0]), 3.0)
        self.assertLess(float(self.robot.pose[1]), 2.2)
        self.assertLess(float(self.robot.pose[2]), 0.0)

    def test_normalize_angle_boundaries_and_vectorized(self) -> None:
        """Kiểm tra mọi góc biên sau chuẩn hóa đều nằm trong miền nửa mở [-pi, pi)."""
        angles = [
            0.0,
            math.pi,
            -math.pi,
            3.0 * math.pi,
            -3.0 * math.pi,
            2.0 * math.pi + 1e-6,
            2.0 * math.pi - 1e-6,
            -10.5 * math.pi,
        ]
        for a in angles:
            normed = float(self.robot.normalize_angle(a))
            self.assertGreaterEqual(normed, -math.pi)
            self.assertLess(normed, math.pi)
        # Mốc +pi phải ánh xạ về -pi
        self.assertAlmostEqual(float(self.robot.normalize_angle(math.pi)), -math.pi, places=9)

        arr = np.array(angles, dtype=np.float64)
        arr_norm = self.robot.normalize_angle(arr)
        self.assertIsInstance(arr_norm, np.ndarray)
        self.assertTrue(np.all(arr_norm >= -math.pi))
        self.assertTrue(np.all(arr_norm < math.pi))

    def test_predict_pose_has_no_side_effects(self) -> None:
        """predict_pose() là hàm thuần, không được thay đổi pose, vận tốc hay trajectory."""
        pose_before = self.robot.pose.copy()
        traj_len_before = len(self.robot.trajectory)

        pred = self.robot.predict_pose(0.6, 0.4, dt=0.1)
        self.assertFalse(np.allclose(pred, pose_before))
        np.testing.assert_allclose(self.robot.pose, pose_before, atol=1e-12)
        self.assertEqual(self.robot.v_l, 0.0)
        self.assertEqual(self.robot.v_r, 0.0)
        self.assertEqual(len(self.robot.trajectory), traj_len_before)

    def test_robot_corners_match_bounding_radius(self) -> None:
        """Khoảng cách từ tâm robot đến cả 4 đỉnh bằng đúng R_robot = 0.375 m tại mọi góc."""
        for deg in (0, 30, 90, 145, -60, -179):
            pose = np.array([10.5, 8.2, math.radians(deg)], dtype=np.float64)
            corners = self.robot.get_robot_corners(pose)
            self.assertEqual(corners.shape, (4, 2))
            dists = np.hypot(corners[:, 0] - pose[0], corners[:, 1] - pose[1])
            np.testing.assert_allclose(dists, config.ROBOT_BOUNDING_RADIUS, atol=1e-9)
            # Diện tích đa giác Shoelace phải bằng 0.6 * 0.45 = 0.27 m^2
            x = corners[:, 0]
            y = corners[:, 1]
            area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
            self.assertAlmostEqual(area, config.ROBOT_LENGTH * config.ROBOT_WIDTH, places=9)

    def test_trajectory_history_capped_at_3000(self) -> None:
        """Lịch sử quỹ đạo không vượt quá 3.000 điểm khi chạy dài hạn."""
        for _ in range(3200):
            self.robot.update_pose(0.3, 0.3, dt=0.1)
        self.assertEqual(len(self.robot.trajectory), config.MAX_TRAJECTORY_POINTS)

    def test_manual_control_stop_and_reset(self) -> None:
        """Kiểm tra giới hạn gia tốc Manual, dừng khẩn cấp và reset về bãi đỗ."""
        self.robot.mode = RobotMode.MANUAL
        self.robot.set_manual_command(0.6, 1.2)
        v_l, v_r = self.robot.compute_manual_wheel_velocities(dt=0.1)
        self.assertTrue(self.robot.is_wheels_within_limits(v_l, v_r))
        v, w = self.robot.forward_kinematics(v_l, v_r)
        # Sau 1 tick từ đứng yên: v <= a_max * dt = 0.05, w <= alpha_max * dt = 0.2
        self.assertLessEqual(abs(v), config.A_MAX * 0.1 + 1e-9)
        self.assertLessEqual(abs(w), config.ALPHA_MAX * 0.1 + 1e-9)

        self.robot.update_pose(v_l, v_r, dt=0.1)
        self.robot.stop()
        self.assertEqual(self.robot.v_l, 0.0)
        self.assertEqual(self.robot.v_r, 0.0)

        self.robot.status = RobotStatus.TO_TABLE
        self.robot.current_order_id = "ORD-0001"
        self.robot.planner_type = PlannerType.DIJKSTRA_DWA
        self.robot.reset()
        self.assertEqual(self.robot.status, RobotStatus.IDLE)
        self.assertEqual(self.robot.mode, RobotMode.AUTO)
        self.assertIsNone(self.robot.current_order_id)
        np.testing.assert_allclose(self.robot.pose, self.robot.parking_pose, atol=1e-12)

    def test_order_serialization_contract(self) -> None:
        """Kiểm tra Order.to_dict / from_dict lưu Enum dạng chuỗi thuần."""
        order = Order(
            order_id="ORD-0001",
            table_id="T3",
            created_at="2026-11-26T03:00:00+00:00",
            assigned_robot_id="R2",
            status=OrderStatus.IN_PROGRESS,
            served_at=None,
        )
        payload = order.to_dict()
        self.assertEqual(payload["status"], "IN_PROGRESS")
        restored = Order.from_dict(payload)
        self.assertEqual(restored, order)


if __name__ == "__main__":
    unittest.main()
