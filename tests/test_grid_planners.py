"""
Unit Test & Kiểm chứng bản đồ cho Giai đoạn 2:
- Môi trường nhà hàng 30 x 24 m với nguồn hình học thống nhất
- Kiểm đếm đối tượng, không chồng lấn diện tích, hai cửa bếp, đa giác 48 cạnh ngoại tiếp
- OccupancyGrid, World<->Grid, chống cắt góc
- AStarPlanner vs DijkstraPlanner (cùng chi phí tối ưu <= 1e-9, 50/50 cặp, chặn từng cửa,
  hai nhánh hồ cá A1, lối hẹp và tính hợp lệ tuyến 6 người di chuyển).
"""

from __future__ import annotations

import math
import unittest

import numpy as np

import config
from src.obstacle import Obstacle
from src.occupancy_grid import OccupancyGrid
from src.planners.astar import AStarPlanner
from src.planners.dijkstra import DijkstraPlanner
from src.restaurant import Restaurant


class TestRestaurantGridAndPlanners(unittest.TestCase):
    """Kiểm thử toàn diện môi trường 30 x 24 m, OccupancyGrid, A* và Dijkstra."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.restaurant = Restaurant()
        cls.obstacles = cls.restaurant.get_static_obstacles()
        cls.grid = OccupancyGrid(
            obstacles=cls.obstacles,
            width=config.MAP_WIDTH,
            height=config.MAP_HEIGHT,
            grid_res=config.GRID_RESOLUTION,
            inflation_radius=config.ROBOT_INFLATION_RADIUS,
        )
        cls.astar = AStarPlanner(cls.grid)
        cls.dijkstra = DijkstraPlanner(cls.grid)

    def test_object_counts_and_doors_geometry(self) -> None:
        """Xác minh đủ 10 bàn, 40 ghế, 1 hồ cá 48 cạnh, 5 cây, 3 cột, 2 vách, 1 quầy, 1 thiết bị bếp."""
        by_cat: dict[str, list[Obstacle]] = {}
        for obs in self.obstacles:
            by_cat.setdefault(obs.category, []).append(obs)

        self.assertEqual(len(by_cat.get("wall", [])), 4)
        self.assertEqual(len(by_cat.get("kitchen_wall", [])), 3)
        self.assertEqual(len(by_cat.get("kitchen_equipment", [])), 1)
        self.assertEqual(len(by_cat.get("table", [])), 10)
        self.assertEqual(len(by_cat.get("chair", [])), 40)
        self.assertEqual(len(by_cat.get("aquarium", [])), 1)
        self.assertEqual(len(by_cat.get("plant", [])), 5)
        self.assertEqual(len(by_cat.get("column", [])), 3)
        self.assertEqual(len(by_cat.get("divider", [])), 2)
        self.assertEqual(len(by_cat.get("cashier", [])), 1)

        # Kiểm tra 5 bàn chữ nhật, 5 bàn tròn
        rect_tables = [t for t in self.restaurant.tables.values() if t.shape == "rectangle"]
        circ_tables = [t for t in self.restaurant.tables.values() if t.shape == "circle"]
        self.assertEqual(len(rect_tables), 5)
        self.assertEqual(len(circ_tables), 5)

        # Kiểm tra hai cửa bếp rộng đúng 2.4 m và không có vật cản nào che giữa cửa
        for door in self.restaurant.kitchen.doors:
            width = float(door["x_max"] - door["x_min"])
            self.assertAlmostEqual(width, 2.4, places=9)
            mid_pt = (0.5 * (door["x_min"] + door["x_max"]), 4.3)
            for obs in self.obstacles:
                self.assertFalse(obs.contains_point(mid_pt), f"Cửa {door['id']} bị vật cản {obs.obstacle_id} che!")

        # Kiểm tra hồ cá A1 là đa giác lồi 48 cạnh ngoại tiếp elip (2.5, 1.6)
        aq = self.restaurant.aquarium_obstacle
        self.assertEqual(aq.shape_type, "polygon")
        self.assertEqual(aq.vertices.shape, (48, 2))
        # Mọi điểm lấy mẫu trên biên elip đều phải nằm bên trong đa giác ngoại tiếp
        thetas = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
        for th in thetas:
            ex = 15.0 + 2.5 * math.cos(float(th))
            ey = 13.0 + 1.6 * math.sin(float(th))
            self.assertTrue(aq.contains_point((ex, ey), eps=1e-9))

    def test_no_physical_area_overlap_among_static_obstacles(self) -> None:
        """Xác minh không có chồng lấn diện tích giữa bất kỳ hai vật cản vật lý tĩnh nào."""
        n = len(self.obstacles)
        for i in range(n):
            for j in range(i + 1, n):
                obs_a = self.obstacles[i]
                obs_b = self.obstacles[j]
                self.assertFalse(
                    obs_a.overlaps_area_with(obs_b),
                    f"Phát hiện chồng lấn diện tích giữa {obs_a.obstacle_id} và {obs_b.obstacle_id}!",
                )

    def test_world_grid_conversion_and_out_of_bounds(self) -> None:
        """Kiểm tra chuyển đổi World <-> Grid và mọi ô ngoài biên luôn occupied."""
        self.assertEqual(self.grid.rows, 96)
        self.assertEqual(self.grid.cols, 120)
        for r in (0, 17, 48, 95):
            for c in (0, 23, 60, 119):
                xy = self.grid.grid_to_world(r, c)
                self.assertEqual(self.grid.world_to_grid(float(xy[0]), float(xy[1])), (r, c))

        self.assertTrue(self.grid.is_occupied(-1, 0))
        self.assertTrue(self.grid.is_occupied(0, -1))
        self.assertTrue(self.grid.is_occupied(96, 10))
        self.assertTrue(self.grid.is_occupied(10, 120))

    def test_anti_corner_cutting_rule(self) -> None:
        """Xác minh thuật toán không đi chéo cắt qua khe giữa hai ô vật cản."""
        small_grid = OccupancyGrid(obstacles=[], width=2.0, height=2.0, grid_res=0.25, inflation_radius=0.0)
        # Đặt hai ô bị chiếm ở (2, 3) và (3, 2) -> cấm đi chéo từ (2, 2) sang (3, 3)
        small_grid.inflated_grid[2, 3] = True
        small_grid.inflated_grid[3, 2] = True
        nbrs = {(r, c) for r, c, _ in small_grid.neighbors8(2, 2)}
        self.assertNotIn((3, 3), nbrs)

        # Nếu chỉ 1 bên bị chiếm ở (2, 3) vẫn phải cấm cắt góc sang (3, 3)
        small_grid.inflated_grid[3, 2] = False
        nbrs2 = {(r, c) for r, c, _ in small_grid.neighbors8(2, 2)}
        self.assertNotIn((3, 3), nbrs2)

    def test_parking_and_service_points_valid_and_connectors_safe(self) -> None:
        """Xác minh 5 bãi đỗ, 10 điểm phục vụ và cả 15 đoạn nối thực-tâm ô đều an toàn."""
        key_points: list[tuple[str, np.ndarray]] = []
        for slot in self.restaurant.get_parking_slots():
            key_points.append((slot.slot_id, slot.pose[:2]))
        for tid, table in self.restaurant.tables.items():
            key_points.append((tid, table.service_point))
            # Điểm phục vụ không bao giờ trùng tâm bàn
            self.assertGreater(float(np.linalg.norm(table.service_point - table.center)), 1.0)

        self.assertEqual(len(key_points), 15)
        for name, pt in key_points:
            r, c = self.grid.world_to_grid(float(pt[0]), float(pt[1]))
            self.assertFalse(self.grid.is_occupied(r, c), f"Ô lưới của {name} bị chiếm!")
            center = self.grid.grid_to_world(r, c)
            self.assertTrue(
                self.grid.is_segment_safe(pt, center),
                f"Đoạn nối tọa độ thực -> tâm ô của {name} không giữ đủ khoảng an toàn 0.475 m!",
            )

    def test_50_pairs_connectivity_and_astar_vs_dijkstra_optimality(self) -> None:
        """
        Kiểm tra toàn bộ 50/50 cặp bãi đỗ - điểm phục vụ trên cả A* và Dijkstra:
        - Đều có đường đi hợp lệ.
        - Chi phí tối ưu khớp nhau trong sai số <= 1e-9.
        - A* mở rộng số nút <= Dijkstra trên tuyến dài.
        """
        slots = self.restaurant.get_parking_slots()
        tables = list(self.restaurant.tables.values())
        self.assertEqual(len(slots) * len(tables), 50)

        for slot in slots:
            start_xy = slot.pose[:2]
            for table in tables:
                goal_xy = table.service_point
                path_a = self.astar.plan(start_xy, goal_xy)
                path_d = self.dijkstra.plan(start_xy, goal_xy)

                self.assertIsNotNone(path_a, f"A* không tìm được đường {slot.slot_id} -> {table.table_id}")
                self.assertIsNotNone(path_d, f"Dijkstra không tìm được đường {slot.slot_id} -> {table.table_id}")
                assert path_a is not None and path_d is not None

                self.assertAlmostEqual(
                    self.astar.last_stats.path_cost,
                    self.dijkstra.last_stats.path_cost,
                    delta=1e-9,
                    msg=f"Lệch chi phí tối ưu tại cặp {slot.slot_id} -> {table.table_id}",
                )
                self.assertLessEqual(
                    self.astar.last_stats.expanded_nodes,
                    self.dijkstra.last_stats.expanded_nodes,
                )
                np.testing.assert_allclose(path_a[0], start_xy, atol=1e-9)
                np.testing.assert_allclose(path_a[-1], goal_xy, atol=1e-9)

    def test_door_blocking_and_aquarium_bypass_routes(self) -> None:
        """
        Kiểm tra dự phòng tuyến đường trên bản đồ:
        1. Chặn riêng cửa bếp trái -> vẫn đạt 50/50 cặp.
        2. Chặn riêng cửa bếp phải -> vẫn đạt 50/50 cặp.
        3. Chặn nhánh trên hoặc nhánh dưới hồ cá A1 -> vẫn đi được qua nhánh còn lại.
        """
        slots = self.restaurant.get_parking_slots()
        tables = list(self.restaurant.tables.values())

        def cells_in_box(xmin: float, ymin: float, xmax: float, ymax: float) -> set[tuple[int, int]]:
            r0, c0 = self.grid.world_to_grid(xmin, ymin)
            r1, c1 = self.grid.world_to_grid(xmax, ymax)
            return {
                (r, c)
                for r in range(max(0, r0), min(self.grid.rows - 1, r1) + 1)
                for c in range(max(0, c0), min(self.grid.cols - 1, c1) + 1)
            }

        left_door_block = cells_in_box(4.8, 4.0, 7.6, 4.6)
        right_door_block = cells_in_box(22.4, 4.0, 25.2, 4.6)

        for label, blocked in (("chặn cửa trái", left_door_block), ("chặn cửa phải", right_door_block)):
            for slot in slots:
                for table in tables:
                    p = self.astar.plan(slot.pose[:2], table.service_point, temp_blocked=blocked)
                    self.assertIsNotNone(p, f"Mất kết nối {slot.slot_id}->{table.table_id} khi {label}!")

        # Cặp đối diện hai phía hồ cá A1: từ phía trái (10.5, 13.0) sang phía phải (19.2, 13.5)
        west_pt = np.array([10.5, 13.0], dtype=np.float64)
        east_pt = np.array([19.2, 13.5], dtype=np.float64)
        upper_pond_block = cells_in_box(14.5, 14.5, 15.5, 23.8)
        lower_pond_block = cells_in_box(14.5, 4.4, 15.5, 11.5)

        lower_route = self.astar.plan(west_pt, east_pt, temp_blocked=upper_pond_block)
        upper_route = self.astar.plan(west_pt, east_pt, temp_blocked=lower_pond_block)
        self.assertIsNotNone(lower_route, "Không tồn tại tuyến vòng dưới hồ cá A1!")
        self.assertIsNotNone(upper_route, "Không tồn tại tuyến vòng trên hồ cá A1!")
        assert lower_route is not None and upper_route is not None
        self.assertTrue(np.any(lower_route[:, 1] < 11.4))
        self.assertTrue(np.any(upper_route[:, 1] > 14.6))

    def test_edge_cases_start_equals_goal_and_unreachable(self) -> None:
        """Kiểm tra đầu trùng đích trả đường 1 điểm và đích không hợp lệ trả None."""
        pt = np.array([3.0, 2.2], dtype=np.float64)
        p_a = self.astar.plan(pt, pt)
        p_d = self.dijkstra.plan(pt, pt)
        self.assertIsNotNone(p_a)
        self.assertIsNotNone(p_d)
        assert p_a is not None and p_d is not None
        self.assertEqual(p_a.shape, (1, 2))
        self.assertEqual(p_d.shape, (1, 2))

        # Đích nằm giữa hồ cá A1 (15.0, 13.0) -> phải trả None
        inside_pond = np.array([15.0, 13.0], dtype=np.float64)
        self.assertIsNone(self.astar.plan(pt, inside_pond))
        self.assertIsNone(self.dijkstra.plan(pt, inside_pond))

        # Bao vây kín quanh điểm đích -> trả None
        goal = np.array([15.0, 8.0], dtype=np.float64)
        gr, gc = self.grid.world_to_grid(15.0, 8.0)
        ring = {
            (gr + dr, gc + dc)
            for dr in (-2, -1, 0, 1, 2)
            for dc in (-2, -1, 0, 1, 2)
            if abs(dr) == 2 or abs(dc) == 2
        }
        self.assertIsNone(self.astar.plan(pt, goal, temp_blocked=ring))
        self.assertIsNone(self.dijkstra.plan(pt, goal, temp_blocked=ring))

    def test_six_pedestrian_routes_valid_on_person_grid(self) -> None:
        """Xác minh cả 6 người và toàn bộ waypoint tuần tra đều hợp lệ và nối được trên lưới người."""
        person_grid = OccupancyGrid(
            obstacles=self.obstacles,
            width=config.MAP_WIDTH,
            height=config.MAP_HEIGHT,
            grid_res=config.GRID_RESOLUTION,
            inflation_radius=config.PERSON_INFLATION_RADIUS,
        )
        person_planner = AStarPlanner(person_grid)
        people = self.restaurant.get_dynamic_obstacles()
        self.assertEqual(len(people), 6)

        for person in people:
            n_wp = len(person.waypoints)
            for i in range(n_wp):
                wp_a = person.waypoints[i]
                wp_b = person.waypoints[(i + 1) % n_wp]
                ra, ca = person_grid.world_to_grid(float(wp_a[0]), float(wp_a[1]))
                self.assertFalse(
                    person_grid.is_occupied(ra, ca),
                    f"Waypoint {wp_a} của {person.person_id} bị chiếm trên lưới người!",
                )
                route = person_planner.plan(wp_a, wp_b)
                self.assertIsNotNone(
                    route,
                    f"Không có tuyến tránh vật cản cho {person.person_id} giữa {wp_a} và {wp_b}!",
                )


if __name__ == "__main__":
    unittest.main()
