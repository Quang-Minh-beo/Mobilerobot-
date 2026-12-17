"""
Bản đồ cục bộ (LocalMap) theo phương pháp Naive Mapping có giới hạn bộ nhớ.

Nguyên tắc bắt buộc:
- Sử dụng trực tiếp pose thật của robot từ mô phỏng (không đồng nhất với SLAM).
- Chỉ tích lũy điểm trúng vật cản TĨNH (hit_mask=True & hit_type="static") vào lớp tĩnh,
  giới hạn cứng tối đa 10.000 ô/robot để chống tăng bộ nhớ không kiểm soát.
- Điểm trúng người hoặc robot khác chỉ lưu vào lớp ĐỘNG tạm thời và tự hết hạn sau 0.5 giây
  thời gian mô phỏng (tuyệt đối không biến thành vật cản tĩnh vĩnh viễn).
- Tia không trúng (hit_mask=False) không bao giờ được ghi nhận thành vật cản.
"""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import Optional

import numpy as np

import config
from src.models import LidarScan


class LocalMap:
    """Bản đồ cảm biến cục bộ riêng của từng robot, tách biệt lớp tĩnh và lớp động."""

    def __init__(
        self,
        cell_res: float = config.LOCAL_MAP_RES,
        max_static_cells: int = config.LOCAL_MAP_MAX_STATIC_CELLS,
        dynamic_ttl: float = config.LOCAL_MAP_DYNAMIC_TTL,
        map_width: float = config.MAP_WIDTH,
        map_height: float = config.MAP_HEIGHT,
    ) -> None:
        self.cell_res: float = float(cell_res)
        self.max_static_cells: int = int(max_static_cells)
        self.dynamic_ttl: float = float(dynamic_ttl)
        self.map_width: float = float(map_width)
        self.map_height: float = float(map_height)

        # OrderedDict giữ thứ tự cập nhật LRU/FIFO để cắt đúng ngưỡng max_static_cells
        self.static_cells: OrderedDict[tuple[int, int], float] = OrderedDict()
        # Lưu ô động: (row, col) -> (x_world, y_world, timestamp, hit_type)
        self.dynamic_cells: dict[tuple[int, int], tuple[float, float, float, str]] = {}
        self._static_pts_cache: Optional[np.ndarray] = None

    def _point_to_cell(self, x: float, y: float) -> tuple[int, int]:
        col = int(math.floor(float(x) / self.cell_res))
        row = int(math.floor(float(y) / self.cell_res))
        return row, col

    def _cell_to_point(self, row: int, col: int) -> tuple[float, float]:
        return (col + 0.5) * self.cell_res, (row + 0.5) * self.cell_res

    def prune_dynamic(self, sim_time: float) -> None:
        """Xóa các điểm vật cản động đã quá thời hạn hiệu lực 0.5 giây mô phỏng."""
        now = float(sim_time)
        expired_keys = [
            key
            for key, (_, _, ts, _) in self.dynamic_cells.items()
            if (now - ts) > self.dynamic_ttl + 1e-12
        ]
        for key in expired_keys:
            del self.dynamic_cells[key]

    def update(
        self,
        scan: LidarScan,
        robot_pose: Optional[np.ndarray] = None,
        sim_time: Optional[float] = None,
    ) -> None:
        """
        Cập nhật bản đồ cục bộ từ kết quả quét LiDAR mới nhất.
        - Bỏ qua toàn bộ tia no-hit (hit_mask == False).
        - Tách rạch ròi điểm tĩnh (static) và điểm động (person / robot).
        """
        now = float(scan.timestamp if sim_time is None else sim_time)
        self.prune_dynamic(now)

        hit_indices = np.flatnonzero(scan.hit_mask)
        for idx in hit_indices:
            i = int(idx)
            px, py = float(scan.points_world[i, 0]), float(scan.points_world[i, 1])
            if px < 0.0 or px > self.map_width or py < 0.0 or py > self.map_height:
                continue

            cell = self._point_to_cell(px, py)
            htype = scan.hit_types[i]

            if htype == "static":
                if cell in self.static_cells:
                    self.static_cells.move_to_end(cell)
                    self.static_cells[cell] = now
                else:
                    self.static_cells[cell] = now
                    self._static_pts_cache = None
                    while len(self.static_cells) > self.max_static_cells:
                        self.static_cells.popitem(last=False)
            elif htype in ("person", "robot"):
                self.dynamic_cells[cell] = (px, py, now, htype)

    def add_static_cell_direct(self, row: int, col: int, sim_time: float = 0.0) -> None:
        """Hỗ trợ kiểm thử trực tiếp cơ chế giới hạn dung lượng 10.000 ô tĩnh."""
        key = (int(row), int(col))
        if key in self.static_cells:
            self.static_cells.move_to_end(key)
            self.static_cells[key] = float(sim_time)
        else:
            self.static_cells[key] = float(sim_time)
            self._static_pts_cache = None
            while len(self.static_cells) > self.max_static_cells:
                self.static_cells.popitem(last=False)

    def get_static_cells(self) -> list[tuple[int, int]]:
        """Trả về danh sách các chỉ số ô tĩnh đang được lưu."""
        return list(self.static_cells.keys())

    def get_static_points(self) -> np.ndarray:
        """Trả về tọa độ tâm (N, 2) của các ô vật cản tĩnh để hiển thị trên Local Map View."""
        if not self.static_cells:
            return np.empty((0, 2), dtype=np.float64)
        if self._static_pts_cache is None:
            rc = np.array(list(self.static_cells.keys()), dtype=np.float64)
            pts = np.empty_like(rc)
            pts[:, 0] = (rc[:, 1] + 0.5) * self.cell_res
            pts[:, 1] = (rc[:, 0] + 0.5) * self.cell_res
            self._static_pts_cache = pts
        return self._static_pts_cache

    def get_dynamic_points(self, sim_time: Optional[float] = None) -> np.ndarray:
        """Trả về tọa độ (M, 2) của các điểm vật cản động còn hiệu lực."""
        if sim_time is not None:
            self.prune_dynamic(sim_time)
        if not self.dynamic_cells:
            return np.empty((0, 2), dtype=np.float64)
        pts = [(x, y) for (x, y, _, _) in self.dynamic_cells.values()]
        return np.asarray(pts, dtype=np.float64)

    def reset(self) -> None:
        """Xóa sạch cả lớp tĩnh và lớp động (khi nhấn nút Reset phiên mô phỏng)."""
        self.static_cells.clear()
        self.dynamic_cells.clear()
        self._static_pts_cache = None
