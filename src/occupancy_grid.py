"""
Bản đồ lưới chiếm chỗ tĩnh (OccupancyGrid) hỗ trợ mở rộng vật cản và tìm kiếm 8 hướng.

Quy ước:
- Lưới chỉ chứa vật cản vật lý tĩnh (mặt nạ động tạm chỉ truyền riêng khi replan).
- Chỉ số ô lưới là (row, col), trong đó row tăng theo +y và col tăng theo +x.
- Một ô được đánh dấu bị chiếm khi phần diện tích hình vuông của ô giao với vùng vật cản
  đã mở rộng theo bán kính inflation_radius (mặc định 0.475 m = 0.375 m + 0.10 m).
- Mọi ô ngoài biên lưới luôn bị coi là occupied.
- Tìm kiếm 8 hướng có kiểm tra chống cắt góc (anti-corner-cutting).
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np

import config
from src.obstacle import Obstacle


class OccupancyGrid:
    """Lưới chiếm chỗ tĩnh dùng chung cho cả AStarPlanner và DijkstraPlanner."""

    # Tám hướng lân cận: (d_row, d_col, hệ số chiều dài bước)
    _DIRECTIONS_8: tuple[tuple[int, int, float], ...] = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )

    def __init__(
        self,
        obstacles: Optional[Iterable[Obstacle]] = None,
        width: float = config.MAP_WIDTH,
        height: float = config.MAP_HEIGHT,
        grid_res: float = config.GRID_RESOLUTION,
        inflation_radius: float = config.ROBOT_INFLATION_RADIUS,
    ) -> None:
        self.width: float = float(width)
        self.height: float = float(height)
        self.grid_res: float = float(grid_res)
        self.inflation_radius: float = float(inflation_radius)

        self.cols: int = int(round(self.width / self.grid_res))
        self.rows: int = int(round(self.height / self.grid_res))

        self.obstacles: list[Obstacle] = []
        self.raw_grid: np.ndarray = np.zeros((self.rows, self.cols), dtype=bool)
        self.inflated_grid: np.ndarray = np.zeros((self.rows, self.cols), dtype=bool)

        if obstacles is not None:
            self.build_occupancy_grid(obstacles)
            self.inflate_obstacles(self.inflation_radius)

    # -------------------------------------------------------------------------
    # CÁC PHƯƠNG THỨC CÔNG KHAI BẮT BUỘC
    # -------------------------------------------------------------------------
    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """
        Chuyển tọa độ thực (x, y) [m] sang chỉ số ô lưới (row, col):
            col = floor(x / grid_res),  row = floor(y / grid_res)
        """
        col = int(math.floor(float(x) / self.grid_res))
        row = int(math.floor(float(y) / self.grid_res))
        return row, col

    def grid_to_world(self, row: int, col: int) -> np.ndarray:
        """
        Chuyển chỉ số ô lưới (row, col) sang tọa độ thực tâm ô [x, y] (m):
            x = (col + 0.5) * grid_res,  y = (row + 0.5) * grid_res
        """
        x = (int(col) + 0.5) * self.grid_res
        y = (int(row) + 0.5) * self.grid_res
        return np.array([x, y], dtype=np.float64)

    def in_bounds(self, row: int, col: int) -> bool:
        """Kiểm tra chỉ số (row, col) có nằm trong phạm vi lưới hay không."""
        return 0 <= int(row) < self.rows and 0 <= int(col) < self.cols

    def build_occupancy_grid(self, obstacles: Iterable[Obstacle]) -> np.ndarray:
        """
        Rasterize danh sách vật cản vật lý tĩnh lên lưới gốc (chưa mở rộng)
        theo tiêu chí diện tích ô giao với vật cản (khoảng cách ô–vật cản == 0).
        """
        self.obstacles = [obs for obs in obstacles if obs.is_physical]
        self.raw_grid = self._rasterize_with_radius(0.0)
        self.inflated_grid = self.raw_grid.copy()
        return self.raw_grid

    def inflate_obstacles(self, inflation_radius: Optional[float] = None) -> np.ndarray:
        """
        Mở rộng toàn bộ vật cản tĩnh theo bán kính inflation_radius (mặc định 0.475 m).
        Ô lưới bị đánh dấu occupied khi phần diện tích hình vuông của ô giao với vùng
        vật cản đã mở rộng (tức khoảng cách hình học từ ô đến vật cản < inflation_radius).
        """
        if inflation_radius is not None:
            self.inflation_radius = float(inflation_radius)
        self.inflated_grid = self._rasterize_with_radius(self.inflation_radius)
        return self.inflated_grid

    def _rasterize_with_radius(self, radius: float) -> np.ndarray:
        """Hàm nội bộ rasterize chính xác theo giao diện tích ô bằng tiền lọc AABB + NumPy."""
        grid = np.zeros((self.rows, self.cols), dtype=bool)
        r = max(0.0, float(radius))
        eps = 1e-12
        res = self.grid_res

        for obs in self.obstacles:
            ox0, oy0, ox1, oy1 = obs.aabb
            c_min = max(0, int(math.floor((ox0 - r) / res)))
            c_max = min(self.cols - 1, int(math.floor((ox1 + r) / res)))
            r_min = max(0, int(math.floor((oy0 - r) / res)))
            r_max = min(self.rows - 1, int(math.floor((oy1 + r) / res)))
            if c_min > c_max or r_min > r_max:
                continue

            # Vector hóa nhanh cho Rectangle và Circle
            cols_idx = np.arange(c_min, c_max + 1, dtype=np.float64)
            rows_idx = np.arange(r_min, r_max + 1, dtype=np.float64)
            cell_x0 = cols_idx[None, :] * res
            cell_x1 = (cols_idx[None, :] + 1.0) * res
            cell_y0 = rows_idx[:, None] * res
            cell_y1 = (rows_idx[:, None] + 1.0) * res

            if obs.shape_type == "rectangle":
                dx = np.maximum(0.0, np.maximum(cell_x0 - ox1, ox0 - cell_x1))
                dy = np.maximum(0.0, np.maximum(cell_y0 - oy1, oy0 - cell_y1))
                if r <= 0.0:
                    mask = (dx <= eps) & (dy <= eps)
                else:
                    mask = (dx * dx + dy * dy) < (r - eps) ** 2
                grid[r_min : r_max + 1, c_min : c_max + 1] |= mask

            elif obs.shape_type == "circle":
                cx, cy = float(obs.center[0]), float(obs.center[1])
                dx = np.maximum(0.0, np.maximum(cell_x0 - cx, cx - cell_x1))
                dy = np.maximum(0.0, np.maximum(cell_y0 - cy, cy - cell_y1))
                thresh = max(0.0, obs.radius + r - eps)
                mask = (dx * dx + dy * dy) <= thresh * thresh if r <= 0.0 else (dx * dx + dy * dy) < thresh * thresh
                grid[r_min : r_max + 1, c_min : c_max + 1] |= mask

            else:
                # Đa giác lồi (như hồ cá 48 cạnh): chỉ duyệt hộp ứng viên cục bộ
                for rr in range(r_min, r_max + 1):
                    y0 = rr * res
                    y1 = y0 + res
                    for cc in range(c_min, c_max + 1):
                        if grid[rr, cc]:
                            continue
                        x0 = cc * res
                        x1 = x0 + res
                        dist = obs.distance_to_box(x0, y0, x1, y1)
                        if (r <= 0.0 and dist <= eps) or (r > 0.0 and dist < r - eps):
                            grid[rr, cc] = True

        return grid

    def is_occupied(
        self,
        row: int,
        col: int,
        temp_blocked: Optional[set[tuple[int, int]]] = None,
    ) -> bool:
        """
        Kiểm tra ô (row, col) có bị chiếm trên lưới mở rộng hay không.
        Ngoài biên lưới luôn trả về True. Hỗ trợ tập ô chặn tạm thời (không sửa lưới tĩnh).
        """
        if not self.in_bounds(row, col):
            return True
        if bool(self.inflated_grid[row, col]):
            return True
        if temp_blocked is not None and (int(row), int(col)) in temp_blocked:
            return True
        return False

    def neighbors8(
        self,
        row: int,
        col: int,
        temp_blocked: Optional[set[tuple[int, int]]] = None,
    ) -> list[tuple[int, int, float]]:
        """
        Trả về danh sách các ô hàng xóm 8 hướng hợp lệ dạng (next_row, next_col, edge_cost)
        với quy tắc CHỐNG CẮT GÓC:
        - Chi phí cạnh: sqrt(dr^2 + dc^2) * grid_res (mét).
        - Bước chéo (|dr|==1 và |dc|==1) chỉ được phép khi cả hai ô kề thẳng
          (row + dr, col) và (row, col + dc) đều trống.
        """
        result: list[tuple[int, int, float]] = []
        r0, c0 = int(row), int(col)
        for dr, dc, mult in self._DIRECTIONS_8:
            nr = r0 + dr
            nc = c0 + dc
            if self.is_occupied(nr, nc, temp_blocked=temp_blocked):
                continue
            if dr != 0 and dc != 0:
                # Ngăn chặn cắt góc qua khe chéo giữa hai ô vật cản
                if self.is_occupied(r0 + dr, c0, temp_blocked=temp_blocked) or self.is_occupied(
                    r0, c0 + dc, temp_blocked=temp_blocked
                ):
                    continue
            result.append((nr, nc, mult * self.grid_res))
        return result

    def is_point_safe(self, xy: np.ndarray | tuple[float, float], radius: Optional[float] = None) -> bool:
        """Kiểm tra tọa độ thực xy nằm trong bản đồ và giữ đủ khoảng cách an toàn tới mọi vật cản tĩnh."""
        r = self.inflation_radius if radius is None else float(radius)
        px, py = float(xy[0]), float(xy[1])
        if px < r or px > self.width - r or py < r or py > self.height - r:
            return False
        xmin, ymin, xmax, ymax = px - r, py - r, px + r, py + r
        for obs in self.obstacles:
            if not obs.intersects_aabb(xmin, ymin, xmax, ymax):
                continue
            if obs.distance_to_point((px, py)) < r - 1e-9:
                return False
        return True

    def is_segment_safe(
        self,
        p0: np.ndarray | tuple[float, float],
        p1: np.ndarray | tuple[float, float],
        radius: Optional[float] = None,
    ) -> bool:
        """Kiểm tra đoạn thẳng nối p0 -> p1 giữ đủ khoảng an toàn tới mọi vật cản tĩnh."""
        r = self.inflation_radius if radius is None else float(radius)
        ax, ay = float(p0[0]), float(p0[1])
        bx, by = float(p1[0]), float(p1[1])
        if ax < r or ax > self.width - r or ay < r or ay > self.height - r:
            return False
        if bx < r or bx > self.width - r or by < r or by > self.height - r:
            return False
        a = np.array([ax, ay], dtype=np.float64)
        b = np.array([bx, by], dtype=np.float64)
        xmin = min(ax, bx) - r
        xmax = max(ax, bx) + r
        ymin = min(ay, by) - r
        ymax = max(ay, by) + r
        for obs in self.obstacles:
            if not obs.intersects_aabb(xmin, ymin, xmax, ymax):
                continue
            if obs.intersects_segment_inflated(a, b, r, eps=1e-9):
                return False
        return True

    def find_nearest_free_start_cell(
        self,
        start_xy: np.ndarray | tuple[float, float],
        temp_blocked: Optional[set[tuple[int, int]]] = None,
        physical_radius: float = config.ROBOT_BOUNDING_RADIUS + 0.01,
    ) -> Optional[tuple[int, int]]:
        """
        Khi robot tránh vật cản động bằng DWA và lọt nhẹ vào rìa ô lưới bảo thủ (vẫn an toàn vật lý
        với bán kính thân > 0.375 m nhưng ô lưới 0.25 m chứa nó bị đánh dấu inflation 0.475 m),
        tìm ô lưới trống gần nhất trong bán kính 2 ô có đoạn nối thẳng không va chạm vật lý.
        """
        sx, sy = float(start_xy[0]), float(start_xy[1])
        if not self.is_point_safe((sx, sy), radius=physical_radius):
            return None

        r0, c0 = self.world_to_grid(sx, sy)
        if not self.is_occupied(r0, c0, temp_blocked=temp_blocked):
            return (r0, c0)

        best_cell: Optional[tuple[int, int]] = None
        best_dist = float("inf")
        start_arr = np.array([sx, sy], dtype=np.float64)

        for ring in (1, 2):
            for dr in range(-ring, ring + 1):
                for dc in range(-ring, ring + 1):
                    if max(abs(dr), abs(dc)) != ring:
                        continue
                    nr, nc = r0 + dr, c0 + dc
                    if self.is_occupied(nr, nc, temp_blocked=temp_blocked):
                        continue
                    center = self.grid_to_world(nr, nc)
                    if not self.is_segment_safe(start_arr, center, radius=physical_radius):
                        continue
                    d = float(math.hypot(float(center[0] - sx), float(center[1] - sy)))
                    if d < best_dist:
                        best_dist = d
                        best_cell = (nr, nc)
            if best_cell is not None:
                return best_cell
        return None
