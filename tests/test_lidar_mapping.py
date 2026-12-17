"""
Unit Test cho Giai đoạn 3: Cảm biến LiDAR 360° và Bản đồ cục bộ (LocalMap).
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import config
from src.obstacle import DynamicObstacle, Obstacle
from src.restaurant import Restaurant
from src.robot import Differential_Robot
from src.sensors.lidar import Lidar
from src.sensors.local_map import LocalMap


class TestLidarAndLocalMap(unittest.TestCase):
    """Kiểm thử ray casting trên các loại hình học, biến đổi hệ tọa độ, nhiễu và LocalMap."""

    def setUp(self) -> None:
        self.lidar = Lidar(noise_enabled=False, seed=42)
        self.local_map = LocalMap()

    def test_coordinate_frame_transforms_round_trip(self) -> None:
        """Kiểm tra ma trận xoay 2D World <-> Robot Frame khớp trong sai số <= 1e-9."""
        poses = [
            np.array([3.0, 2.2, 0.0]),
            np.array([15.0, 8.5, math.pi / 2.0]),
            np.array([22.4, 18.1, -1.234]),
            np.array([7.5, 14.0, math.pi]),
        ]
        pts_world = np.array(
            [[4.0, 2.2], [15.0, 12.0], [0.5, 23.5], [29.1, 1.0]],
            dtype=np.float64,
        )
        for pose in poses:
            pts_robot = Lidar.world_to_robot_frame(pts_world, pose)
            recovered = Lidar.robot_to_world_frame(pts_robot, pose)
            np.testing.assert_allclose(recovered, pts_world, atol=1e-9)

            # Kiểm tra hàm cho vector đơn (2,)
            single_r = Lidar.world_to_robot_frame(pts_world[0], pose)
            single_w = Lidar.robot_to_world_frame(single_r, pose)
            np.testing.assert_allclose(single_w, pts_world[0], atol=1e-9)

        # Robot tại (10, 10, pi/2): điểm (10, 13) ở phía trước 3m -> robot frame = [3, 0]
        r_pt = Lidar.world_to_robot_frame(np.array([10.0, 13.0]), (10.0, 10.0, math.pi / 2.0))
        np.testing.assert_allclose(r_pt, np.array([3.0, 0.0]), atol=1e-9)

    def test_open_space_excludes_host_robot_and_marks_no_hit(self) -> None:
        """Trong không gian trống, LiDAR loại trừ robot chủ và mọi tia đều hit_mask=False."""
        host = Differential_Robot("R1", (15.0, 12.0, 0.0))
        snapshot = {"static_obstacles": [], "dynamic_obstacles": [], "robots": [host]}
        scan = self.lidar.scan(host.pose, robot_id="R1", snapshot=snapshot, sim_time=1.0)

        self.assertEqual(len(scan.ranges), 120)
        self.assertFalse(bool(np.any(scan.hit_mask)))
        np.testing.assert_allclose(scan.ranges, config.LIDAR_MAX_RANGE, atol=1e-9)

        # LocalMap không được lưu bất kỳ tia no-hit nào thành vật cản
        self.local_map.update(scan, host.pose, sim_time=1.0)
        self.assertEqual(len(self.local_map.static_cells), 0)
        self.assertEqual(len(self.local_map.dynamic_cells), 0)

    def test_ray_casting_rectangle_circle_polygon_and_occlusion(self) -> None:
        """Kiểm tra đo khoảng cách tới Rectangle, Circle, Polygon 48 cạnh và tính che khuất."""
        restaurant = Restaurant()
        # Robot đặt tại (11.0, 13.0, 0.0) hướng thẳng trục +x về phía hồ cá A1 tâm (15.0, 13.0), a=2.5
        # Mép trái hồ cá A1 ở x ≈ 15.0 - 2.5 = 12.5 -> khoảng cách thực ≈ 1.50 m
        pose = np.array([11.0, 13.0, 0.0], dtype=np.float64)
        snapshot = {
            "static_obstacles": restaurant.get_static_obstacles(),
            "dynamic_obstacles": [],
            "robots": [],
        }
        scan = self.lidar.scan(pose, robot_id="R1", snapshot=snapshot, sim_time=0.0)
        # Tia 0 hướng đúng +x (beam_angle = 0)
        self.assertTrue(bool(scan.hit_mask[0]))
        self.assertEqual(scan.hit_ids[0], "A1")
        self.assertAlmostEqual(float(scan.ranges[0]), 1.50, delta=0.06)

        # Kiểm tra che khuất (occlusion): đặt 1 cột tròn gần hơn chắn trước hồ cá trên tia +x
        near_col = Obstacle("NEAR_C", "column", "circle", center=(12.0, 13.0), radius=0.30)
        r_hit, is_hit, htype, hid, _ = self.lidar.ray_cast(
            (11.0, 13.0),
            0.0,
            {"static_obstacles": [near_col, restaurant.aquarium_obstacle], "dynamic_obstacles": [], "robots": []},
        )
        self.assertTrue(is_hit)
        self.assertEqual(htype, "static")
        self.assertEqual(hid, "NEAR_C")
        # Bề mặt gần nhất ở x = 12.0 - 0.30 = 11.70 -> khoảng cách ≈ 0.70 m
        self.assertAlmostEqual(r_hit, 0.70, delta=0.05)

    def test_gaussian_noise_reproducibility_and_bounds(self) -> None:
        """Khi bật nhiễu Gaussian: tái hiện được theo seed, sigma ~ 0.05 m và không nhiễu tia no-hit."""
        wall = Obstacle("W_TEST", "wall", "rectangle", x=13.0, y=8.0, width=0.5, height=8.0)
        snap = {"static_obstacles": [wall], "dynamic_obstacles": [], "robots": []}
        pose = np.array([10.0, 12.0, 0.0], dtype=np.float64)  # Khoảng cách tia 0 = 3.0 m

        lidar_a = Lidar(noise_enabled=True, noise_std=0.05, seed=123)
        lidar_b = Lidar(noise_enabled=True, noise_std=0.05, seed=123)
        scan_a = lidar_a.scan(pose, snapshot=snap)
        scan_b = lidar_b.scan(pose, snapshot=snap)
        np.testing.assert_allclose(scan_a.ranges, scan_b.ranges, atol=1e-12)

        # Tia hướng ngược lại (-x, chỉ số 60) không trúng -> phải giữ đúng 8.0 m không nhiễu
        self.assertFalse(bool(scan_a.hit_mask[60]))
        self.assertAlmostEqual(float(scan_a.ranges[60]), config.LIDAR_MAX_RANGE, places=9)

        # Thu thập 400 phép đo trên tia 0 để kiểm chứng độ lệch chuẩn ~ 0.05 m
        samples = [float(lidar_a.scan(pose, snapshot=snap).ranges[0]) for _ in range(400)]
        self.assertTrue(all(config.LIDAR_MIN_RANGE <= s <= config.LIDAR_MAX_RANGE for s in samples))
        self.assertAlmostEqual(float(np.mean(samples)), 3.0, delta=0.05)
        self.assertAlmostEqual(float(np.std(samples)), 0.05, delta=0.015)

    def test_local_map_separates_static_dynamic_and_caps_memory(self) -> None:
        """
        Xác minh:
        - Người và robot khác chỉ vào lớp động, tự hết hạn sau 0.5 s mô phỏng (không thành tĩnh).
        - Lớp tĩnh bị giới hạn cứng ở tối đa 10.000 ô/robot.
        """
        wall = Obstacle("W_STATIC", "wall", "rectangle", x=14.0, y=9.0, width=0.3, height=6.0)
        person = DynamicObstacle("H1", [(12.0, 12.0), (12.0, 14.0)], speed=0.4)
        other_robot = Differential_Robot("R2", (10.0, 14.5, 0.0))
        host = Differential_Robot("R1", (10.0, 12.0, 0.0))

        snap = {"static_obstacles": [wall], "dynamic_obstacles": [person], "robots": [host, other_robot]}
        scan = self.lidar.scan(host.pose, robot_id="R1", snapshot=snap, sim_time=2.0)
        self.local_map.update(scan, host.pose, sim_time=2.0)

        static_count = len(self.local_map.static_cells)
        self.assertGreater(static_count, 0)
        self.assertGreater(len(self.local_map.dynamic_cells), 0)

        # Tại t = 2.4 s (mới trôi qua 0.4 s <= 0.5 s): điểm động vẫn còn
        self.assertGreater(len(self.local_map.get_dynamic_points(sim_time=2.4)), 0)
        # Tại t = 2.6 s (đã quá 0.5 s): toàn bộ điểm người & robot khác phải biến mất hoàn toàn,
        # và số ô tĩnh không hề tăng thêm từ dữ liệu động!
        self.assertEqual(len(self.local_map.get_dynamic_points(sim_time=2.6)), 0)
        self.assertEqual(len(self.local_map.static_cells), static_count)

        # Kiểm tra giới hạn cứng 10.000 ô tĩnh
        for idx in range(10500):
            self.local_map.add_static_cell_direct(idx // 200, idx % 200, sim_time=3.0)
        self.assertEqual(len(self.local_map.static_cells), config.LOCAL_MAP_MAX_STATIC_CELLS)


if __name__ == "__main__":
    unittest.main()
