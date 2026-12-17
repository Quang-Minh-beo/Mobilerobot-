"""
Thuật toán quy hoạch đường đi toàn cục A* (A-Star) trên OccupancyGrid 8 hướng.

Công thức đánh giá:
    f(n) = g(n) + h(n)
    h(n) = hypot(x_goal_cell - x_n, y_goal_cell - y_n)  [đơn vị: mét]

Vì chi phí cạnh 8 hướng dùng khoảng cách Euclidean thực (0.25 m và 0.25*sqrt(2) m),
heuristic Euclidean là admissible và consistent, bảo đảm A* tìm được đường có cùng
chi phí tối ưu với Dijkstra trong sai số số học dấu phẩy động (<= 1e-9).
"""

from __future__ import annotations

import heapq
import math
import time
from typing import Optional

import numpy as np

from src.models import PlannerStats
from src.occupancy_grid import OccupancyGrid


class AStarPlanner:
    """Bộ lập đường toàn cục A* dùng hàng đợi ưu tiên heapq trên lưới 8 hướng không cắt góc."""

    def __init__(self, grid: OccupancyGrid) -> None:
        self.grid: OccupancyGrid = grid
        self.last_stats: PlannerStats = PlannerStats(
            planner_name="A*",
            elapsed_time=0.0,
            expanded_nodes=0,
            path_cost=0.0,
            path_length=0.0,
            success=False,
        )

    @staticmethod
    def heuristic(pos_xy: np.ndarray, goal_xy: np.ndarray) -> float:
        """Heuristic khoảng cách Euclidean tính bằng mét: hypot(dx, dy)."""
        return float(math.hypot(float(goal_xy[0] - pos_xy[0]), float(goal_xy[1] - pos_xy[1])))

    def plan(
        self,
        start_xy: np.ndarray | tuple[float, float],
        goal_xy: np.ndarray | tuple[float, float],
        temp_blocked: Optional[set[tuple[int, int]]] = None,
    ) -> Optional[np.ndarray]:
        """
        Tìm đường đi ngắn nhất từ start_xy tới goal_xy.
        Trả về mảng NumPy shape (N, 2) hoặc None nếu không tồn tại đường đi hợp lệ.
        Thống kê chi tiết được lưu vào self.last_stats.
        """
        t0 = time.perf_counter()
        sx, sy = float(start_xy[0]), float(start_xy[1])
        gx, gy = float(goal_xy[0]), float(goal_xy[1])
        start_pt = np.array([sx, sy], dtype=np.float64)
        goal_pt = np.array([gx, gy], dtype=np.float64)

        s_cell = self.grid.world_to_grid(sx, sy)
        g_cell = self.grid.world_to_grid(gx, gy)

        # Đảm bảo mặt nạ tạm không bao giờ tự khóa ô xuất phát của chính robot
        effective_blocked: Optional[set[tuple[int, int]]] = None
        if temp_blocked:
            effective_blocked = set(temp_blocked)
            effective_blocked.discard(s_cell)

        # 1. Kiểm tra tính hợp lệ của ô đầu, ô đích và đoạn nối tọa độ thực -> tâm ô lưới
        snapped_start = False
        if self.grid.is_occupied(s_cell[0], s_cell[1], temp_blocked=effective_blocked):
            alt_start = self.grid.find_nearest_free_start_cell(start_pt, temp_blocked=effective_blocked)
            if alt_start is None:
                self._record_failure(t0, 0, "Ô xuất phát nằm trong vùng vật cản mở rộng.")
                return None
            s_cell = alt_start
            snapped_start = True
            if effective_blocked is not None:
                effective_blocked.discard(s_cell)

        if self.grid.is_occupied(g_cell[0], g_cell[1], temp_blocked=effective_blocked):
            self._record_failure(t0, 0, "Ô đích nằm trong vùng vật cản mở rộng.")
            return None

        s_center = self.grid.grid_to_world(s_cell[0], s_cell[1])
        g_center = self.grid.grid_to_world(g_cell[0], g_cell[1])
        if self.grid.obstacles:
            start_check_rad = (self.grid.inflation_radius * 0.80) if snapped_start else None
            if not self.grid.is_segment_safe(start_pt, s_center, radius=start_check_rad) or not self.grid.is_segment_safe(
                g_center, goal_pt
            ):
                self._record_failure(t0, 0, "Đoạn nối điểm thực tới tâm ô lưới không an toàn.")
                return None

        # 2. Trường hợp đầu trùng đích
        if math.hypot(gx - sx, gy - sy) <= 1e-9:
            path = np.array([[gx, gy]], dtype=np.float64)
            self.last_stats = PlannerStats(
                planner_name="A*",
                elapsed_time=time.perf_counter() - t0,
                expanded_nodes=1,
                path_cost=0.0,
                path_length=0.0,
                success=True,
                message="Đầu trùng đích.",
            )
            return path

        if s_cell == g_cell:
            path = np.array([[sx, sy], [gx, gy]], dtype=np.float64)
            seg_len = float(math.hypot(gx - sx, gy - sy))
            self.last_stats = PlannerStats(
                planner_name="A*",
                elapsed_time=time.perf_counter() - t0,
                expanded_nodes=1,
                path_cost=0.0,
                path_length=seg_len,
                success=True,
                message="Cùng ô lưới hợp lệ.",
            )
            return path

        # 3. Vòng lặp A* với heapq và loại bỏ phần tử lỗi thời (stale heap entry)
        open_heap: list[tuple[float, float, int, tuple[int, int]]] = []
        g_score: dict[tuple[int, int], float] = {s_cell: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        counter = 0
        expanded = 0

        h0 = self.heuristic(s_center, g_center)
        heapq.heappush(open_heap, (h0, 0.0, counter, s_cell))

        while open_heap:
            _, g_curr, _, current = heapq.heappop(open_heap)
            # Bỏ qua bản ghi cũ trong heap nếu đã tìm được đường ngắn hơn tới current
            if g_curr > g_score.get(current, float("inf")) + 1e-12:
                continue

            expanded += 1
            if current == g_cell:
                path = self._reconstruct_world_path(came_from, current, start_pt, goal_pt)
                length = self._compute_polyline_length(path)
                self.last_stats = PlannerStats(
                    planner_name="A*",
                    elapsed_time=time.perf_counter() - t0,
                    expanded_nodes=expanded,
                    path_cost=float(g_curr),
                    path_length=length,
                    success=True,
                )
                return path

            for nr, nc, step_cost in self.grid.neighbors8(
                current[0], current[1], temp_blocked=effective_blocked
            ):
                neighbor = (nr, nc)
                tentative_g = g_curr + step_cost
                if tentative_g + 1e-12 < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    n_center = self.grid.grid_to_world(nr, nc)
                    f_val = tentative_g + self.heuristic(n_center, g_center)
                    counter += 1
                    heapq.heappush(open_heap, (f_val, tentative_g, counter, neighbor))

        self._record_failure(t0, expanded, "Không tìm thấy đường đi trên lưới.")
        return None

    def _reconstruct_world_path(
        self,
        came_from: dict[tuple[int, int], tuple[int, int]],
        goal_cell: tuple[int, int],
        start_pt: np.ndarray,
        goal_pt: np.ndarray,
    ) -> np.ndarray:
        """Truy vết chuỗi ô từ came_from và kết nối với tọa độ thực đầu–đích."""
        cells: list[tuple[int, int]] = [goal_cell]
        cur = goal_cell
        while cur in came_from:
            cur = came_from[cur]
            cells.append(cur)
        cells.reverse()

        points: list[np.ndarray] = [start_pt]
        for idx, (r, c) in enumerate(cells):
            center = self.grid.grid_to_world(r, c)
            if idx == 0 and float(np.hypot(center[0] - start_pt[0], center[1] - start_pt[1])) <= 1e-6:
                continue
            if idx == len(cells) - 1 and float(np.hypot(center[0] - goal_pt[0], center[1] - goal_pt[1])) <= 1e-6:
                continue
            points.append(center)
        points.append(goal_pt)
        return np.asarray(points, dtype=np.float64)

    @staticmethod
    def _compute_polyline_length(path: np.ndarray) -> float:
        if len(path) < 2:
            return 0.0
        diffs = np.diff(path, axis=0)
        return float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))

    def _record_failure(self, t0: float, expanded: int, reason: str) -> None:
        self.last_stats = PlannerStats(
            planner_name="A*",
            elapsed_time=time.perf_counter() - t0,
            expanded_nodes=expanded,
            path_cost=float("inf"),
            path_length=0.0,
            success=False,
            message=reason,
        )
