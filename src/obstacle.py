"""
Mô hình hình học vật cản tĩnh (Obstacle) và người di chuyển động (DynamicObstacle).

Nguyên tắc thiết kế:
- Một nguồn dữ liệu hình học thống nhất (Single Source of Truth) cho GUI, OccupancyGrid,
  LiDAR và CollisionChecker.
- Chỉ dùng Python chuẩn + NumPy (không phụ thuộc Shapely).
- Hỗ trợ 3 kiểu hình học vật lý: rectangle, circle, polygon (đa giác lồi ngược chiều kim đồng hồ).
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

import config


def build_circumscribed_ellipse_polygon(
    center: tuple[float, float],
    semi_a: float,
    semi_b: float,
    num_edges: int = 48,
) -> np.ndarray:
    """
    Sinh các đỉnh đa giác lồi NGOẠI TIẾP hình elip theo thứ tự ngược chiều kim đồng hồ (CCW).

    Công thức toán học:
        s = 1 / cos(pi / N)
        x_k = c_x + a * s * cos(2 * pi * k / N)
        y_k = c_y + b * s * sin(2 * pi * k / N),  k = 0 .. N-1
    Hệ số s đảm bảo trung điểm mỗi cạnh tiếp xúc đúng biên elip, nên toàn bộ elip
    nằm gọn bên trong đa giác lồi (không hở góc/mép).
    """
    cx, cy = float(center[0]), float(center[1])
    n = int(num_edges)
    scale = 1.0 / math.cos(math.pi / n)
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float64)
    xs = cx + float(semi_a) * scale * np.cos(angles)
    ys = cy + float(semi_b) * scale * np.sin(angles)
    return np.column_stack((xs, ys))


def point_to_segment_distance(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Khoảng cách Euclidean ngắn nhất từ điểm pt(2,) tới đoạn thẳng [a, b]."""
    ab = b - a
    denom = float(ab[0] * ab[0] + ab[1] * ab[1])
    if denom <= 1e-15:
        return float(math.hypot(float(pt[0] - a[0]), float(pt[1] - a[1])))
    t = float(((pt[0] - a[0]) * ab[0] + (pt[1] - a[1]) * ab[1]) / denom)
    t = max(0.0, min(1.0, t))
    proj_x = float(a[0] + t * ab[0])
    proj_y = float(a[1] + t * ab[1])
    return float(math.hypot(float(pt[0]) - proj_x, float(pt[1]) - proj_y))


def _ccw_orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Tích có hướng 2D (b - a) x (c - a)."""
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _on_segment(a: np.ndarray, b: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> bool:
    return (
        min(float(a[0]), float(b[0])) - eps <= float(p[0]) <= max(float(a[0]), float(b[0])) + eps
        and min(float(a[1]), float(b[1])) - eps <= float(p[1]) <= max(float(a[1]), float(b[1])) + eps
    )


def segments_intersect(p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> bool:
    """Kiểm tra hai đoạn thẳng [p1, p2] và [q1, q2] có giao nhau hay không."""
    o1 = _ccw_orient(p1, p2, q1)
    o2 = _ccw_orient(p1, p2, q2)
    o3 = _ccw_orient(q1, q2, p1)
    o4 = _ccw_orient(q1, q2, p2)

    if (o1 > 1e-12 and o2 < -1e-12 or o1 < -1e-12 and o2 > 1e-12) and (
        o3 > 1e-12 and o4 < -1e-12 or o3 < -1e-12 and o4 > 1e-12
    ):
        return True
    if abs(o1) <= 1e-12 and _on_segment(p1, p2, q1):
        return True
    if abs(o2) <= 1e-12 and _on_segment(p1, p2, q2):
        return True
    if abs(o3) <= 1e-12 and _on_segment(q1, q2, p1):
        return True
    if abs(o4) <= 1e-12 and _on_segment(q1, q2, p2):
        return True
    return False


def segment_to_segment_distance(p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> float:
    """Khoảng cách ngắn nhất giữa hai đoạn thẳng [p1, p2] và [q1, q2]."""
    if segments_intersect(p1, p2, q1, q2):
        return 0.0
    return min(
        point_to_segment_distance(p1, q1, q2),
        point_to_segment_distance(p2, q1, q2),
        point_to_segment_distance(q1, p1, p2),
        point_to_segment_distance(q2, p1, p2),
    )


class Obstacle:
    """
    Đối tượng vật cản vật lý tĩnh thống nhất dùng cho toàn hệ thống.

    Các kiểu shape_type hợp lệ:
    - "rectangle": params gồm x, y (góc dưới trái), width, height.
    - "circle": params gồm center=(cx, cy), radius.
    - "polygon": params gồm vertices (mảng (N, 2) đa giác lồi CCW).
    """

    def __init__(
        self,
        obstacle_id: str,
        category: str,
        shape_type: str,
        is_physical: bool = True,
        style: Optional[dict[str, Any]] = None,
        **params: Any,
    ) -> None:
        self.obstacle_id: str = str(obstacle_id)
        self.category: str = str(category)
        self.shape_type: str = str(shape_type).lower()
        self.is_physical: bool = bool(is_physical)
        self.style: dict[str, Any] = dict(style or {})
        self.params: dict[str, Any] = dict(params)

        if self.shape_type == "rectangle":
            x = float(params["x"])
            y = float(params["y"])
            w = float(params["width"])
            h = float(params["height"])
            self.x: float = x
            self.y: float = y
            self.width: float = w
            self.height: float = h
            self.center: np.ndarray = np.array([x + 0.5 * w, y + 0.5 * h], dtype=np.float64)
            self.vertices: np.ndarray = np.array(
                [[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64
            )
            self.aabb: tuple[float, float, float, float] = (x, y, x + w, y + h)
        elif self.shape_type == "circle":
            cx, cy = float(params["center"][0]), float(params["center"][1])
            r = float(params["radius"])
            self.center = np.array([cx, cy], dtype=np.float64)
            self.radius: float = r
            self.vertices = np.empty((0, 2), dtype=np.float64)
            self.aabb = (cx - r, cy - r, cx + r, cy + r)
        elif self.shape_type == "polygon":
            verts = np.asarray(params["vertices"], dtype=np.float64)
            if verts.ndim != 2 or verts.shape[0] < 3 or verts.shape[1] != 2:
                raise ValueError(f"Polygon {obstacle_id} cần mảng đỉnh shape (N>=3, 2).")
            self.vertices = verts.copy()
            self.next_vertices: np.ndarray = np.roll(self.vertices, -1, axis=0)
            self.edges: np.ndarray = self.next_vertices - self.vertices
            self.edge_len_sq: np.ndarray = np.sum(self.edges * self.edges, axis=1)
            self.center = np.mean(self.vertices, axis=0)
            self.aabb = (
                float(np.min(self.vertices[:, 0])),
                float(np.min(self.vertices[:, 1])),
                float(np.max(self.vertices[:, 0])),
                float(np.max(self.vertices[:, 1])),
            )
        else:
            raise ValueError(f"Loại hình học không được hỗ trợ: {self.shape_type}")

    def intersects_aabb(self, xmin: float, ymin: float, xmax: float, ymax: float) -> bool:
        """Kiểm tra hộp bao (AABB) của vật cản có giao với hộp [xmin, xmax] x [ymin, ymax] không."""
        ox0, oy0, ox1, oy1 = self.aabb
        return not (ox1 < xmin or ox0 > xmax or oy1 < ymin or oy0 > ymax)

    def contains_point(self, pt: np.ndarray | tuple[float, float], eps: float = 1e-12) -> bool:
        """Kiểm tra điểm pt có nằm trong (hoặc trên biên) vật cản hay không."""
        px, py = float(pt[0]), float(pt[1])
        x0, y0, x1, y1 = self.aabb
        if px < x0 - eps or px > x1 + eps or py < y0 - eps or py > y1 + eps:
            return False

        if self.shape_type == "rectangle":
            return True
        if self.shape_type == "circle":
            dx = px - float(self.center[0])
            dy = py - float(self.center[1])
            return dx * dx + dy * dy <= (self.radius + eps) ** 2
        # Đa giác lồi CCW: điểm nằm trong khi mọi tích có hướng >= -eps
        rel_x = px - self.vertices[:, 0]
        rel_y = py - self.vertices[:, 1]
        cross = self.edges[:, 0] * rel_y - self.edges[:, 1] * rel_x
        return bool(np.all(cross >= -eps))

    def distance_to_point(self, pt: np.ndarray | tuple[float, float]) -> float:
        """Khoảng cách ngắn nhất từ điểm pt đến vật cản (bằng 0 nếu nằm bên trong)."""
        px, py = float(pt[0]), float(pt[1])
        if self.shape_type == "rectangle":
            x0, y0, x1, y1 = self.aabb
            dx = max(x0 - px, 0.0, px - x1)
            dy = max(y0 - py, 0.0, py - y1)
            return float(math.hypot(dx, dy))
        if self.shape_type == "circle":
            d = math.hypot(px - float(self.center[0]), py - float(self.center[1])) - self.radius
            return max(0.0, float(d))

        # Polygon lồi
        if self.contains_point((px, py)):
            return 0.0
        rel_x = px - self.vertices[:, 0]
        rel_y = py - self.vertices[:, 1]
        t = (rel_x * self.edges[:, 0] + rel_y * self.edges[:, 1]) / np.maximum(self.edge_len_sq, 1e-15)
        t = np.clip(t, 0.0, 1.0)
        proj_x = self.vertices[:, 0] + t * self.edges[:, 0]
        proj_y = self.vertices[:, 1] + t * self.edges[:, 1]
        dists_sq = (px - proj_x) ** 2 + (py - proj_y) ** 2
        return float(math.sqrt(float(np.min(dists_sq))))

    def distance_to_box(self, xmin: float, ymin: float, xmax: float, ymax: float) -> float:
        """
        Khoảng cách chính xác giữa ô hình chữ nhật [xmin, xmax] x [ymin, ymax] và vật cản.
        Dùng để rasterize OccupancyGrid theo phần diện tích ô giao với vùng mở rộng.
        """
        if self.shape_type == "rectangle":
            ox0, oy0, ox1, oy1 = self.aabb
            dx = max(xmin - ox1, 0.0, ox0 - xmax)
            dy = max(ymin - oy1, 0.0, oy0 - ymax)
            return float(math.hypot(dx, dy))

        if self.shape_type == "circle":
            cx, cy = float(self.center[0]), float(self.center[1])
            dx = max(xmin - cx, 0.0, cx - xmax)
            dy = max(ymin - cy, 0.0, cy - ymax)
            return max(0.0, float(math.hypot(dx, dy) - self.radius))

        # Polygon lồi
        ox0, oy0, ox1, oy1 = self.aabb
        if xmax < ox0 and xmin < ox0 and ymax < oy0 and ymin < oy0:
            pass  # Vẫn tính tổng quát bên dưới
        box_corners = np.array(
            [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=np.float64
        )
        # 1. Nếu bất kỳ góc ô nào nằm trong đa giác -> giao nhau (khoảng cách = 0)
        for corner in box_corners:
            if self.contains_point(corner):
                return 0.0
        # 2. Nếu bất kỳ đỉnh đa giác nào nằm trong ô -> giao nhau
        in_box = (
            (self.vertices[:, 0] >= xmin)
            & (self.vertices[:, 0] <= xmax)
            & (self.vertices[:, 1] >= ymin)
            & (self.vertices[:, 1] <= ymax)
        )
        if bool(np.any(in_box)):
            return 0.0

        # 3. Kiểm tra giao cắt cạnh-cạnh và khoảng cách nhỏ nhất giữa 4 cạnh ô và N cạnh đa giác
        min_d = float("inf")
        for i in range(4):
            b0 = box_corners[i]
            b1 = box_corners[(i + 1) % 4]
            for k in range(len(self.vertices)):
                v0 = self.vertices[k]
                v1 = self.next_vertices[k]
                d = segment_to_segment_distance(b0, b1, v0, v1)
                if d <= 0.0:
                    return 0.0
                if d < min_d:
                    min_d = d
        return min_d

    def distance_to_segment(self, p0: np.ndarray, p1: np.ndarray) -> float:
        """Khoảng cách ngắn nhất giữa đoạn thẳng [p0, p1] và vật cản."""
        p0_arr = np.asarray(p0, dtype=np.float64)
        p1_arr = np.asarray(p1, dtype=np.float64)

        if self.contains_point(p0_arr) or self.contains_point(p1_arr):
            return 0.0

        if self.shape_type == "circle":
            d = point_to_segment_distance(self.center, p0_arr, p1_arr) - self.radius
            return max(0.0, float(d))

        # Cả rectangle (4 cạnh) và polygon (N cạnh) đều là đa giác lồi
        verts = self.vertices
        n = len(verts)
        min_d = float("inf")
        for k in range(n):
            v0 = verts[k]
            v1 = verts[(k + 1) % n]
            d = segment_to_segment_distance(p0_arr, p1_arr, v0, v1)
            if d <= 0.0:
                return 0.0
            if d < min_d:
                min_d = d
        return min_d

    def intersects_circle(self, center: np.ndarray | tuple[float, float], radius: float) -> bool:
        """Kiểm tra đĩa tròn (center, radius) có giao (diện tích dương) với vật cản không."""
        return self.distance_to_point(center) < float(radius) - 1e-12

    def intersects_segment_inflated(
        self, p0: np.ndarray, p1: np.ndarray, radius: float, eps: float = 1e-12
    ) -> bool:
        """Kiểm tra đoạn chuyển động [p0, p1] của đĩa bán kính radius có chạm vật cản không."""
        return self.distance_to_segment(p0, p1) < float(radius) - eps

    def overlaps_area_with(self, other: Obstacle, eps: float = 1e-6) -> bool:
        """
        Kiểm tra hai vật cản tĩnh có chồng lấn diện tích thực sự hay không
        (tiếp xúc đúng biên với diện tích giao = 0 không bị coi là chồng lấn).
        """
        ax0, ay0, ax1, ay1 = self.aabb
        bx0, by0, bx1, by1 = other.aabb
        if ax1 <= bx0 + eps or ax0 >= bx1 - eps or ay1 <= by0 + eps or ay0 >= by1 - eps:
            return False

        if self.shape_type == "rectangle" and other.shape_type == "rectangle":
            return True  # Đã kiểm tra giao mở AABB ở trên

        if self.shape_type == "circle" and other.shape_type == "circle":
            dist = float(np.hypot(self.center[0] - other.center[0], self.center[1] - other.center[1]))
            return dist < (self.radius + other.radius - eps)

        if self.shape_type == "circle":
            return other.distance_to_point(self.center) < self.radius - eps
        if other.shape_type == "circle":
            return self.distance_to_point(other.center) < other.radius - eps

        # Giữa rectangle/polygon lồi với rectangle/polygon lồi: dùng định lý trục tách (SAT)
        polys = (self.vertices, other.vertices)
        for poly in polys:
            n = len(poly)
            for i in range(n):
                edge = poly[(i + 1) % n] - poly[i]
                normal = np.array([-edge[1], edge[0]], dtype=np.float64)
                norm_len = float(np.hypot(normal[0], normal[1]))
                if norm_len <= 1e-12:
                    continue
                normal /= norm_len
                proj_a = self.vertices @ normal
                proj_b = other.vertices @ normal
                if float(np.max(proj_a)) <= float(np.min(proj_b)) + eps or float(np.max(proj_b)) <= float(np.min(proj_a)) + eps:
                    return False
        return True


class DynamicObstacle:
    """
    Người di chuyển động trong nhà hàng (bán kính 0.25 m, tốc độ 0.3–0.6 m/s).

    - Tuần tra qua danh sách điểm đích hợp lệ trên lưới mở rộng theo bán kính người.
    - Tìm đường bằng A* trên lưới người để tránh bàn ghế, hồ cá, cây, cột, vách và quầy
      (không bao giờ đi thẳng xuyên vật cản tĩnh).
    - Khi bị robot hoặc người khác chắn đường: chờ hoặc lập lại tuyến quanh ô bị chắn.
    """

    def __init__(
        self,
        person_id: str,
        waypoints: list[tuple[float, float]],
        speed: float,
        group: str = "general",
        radius: float = config.PERSON_RADIUS,
    ) -> None:
        self.person_id: str = str(person_id)
        self.group: str = str(group)
        self.radius: float = float(radius)
        self.base_speed: float = float(max(config.PERSON_SPEED_MIN, min(config.PERSON_SPEED_MAX, speed)))
        self.waypoints: list[np.ndarray] = [
            np.asarray(wp, dtype=np.float64).reshape(2) for wp in waypoints
        ]
        if len(self.waypoints) < 2:
            raise ValueError(f"Người di chuyển {person_id} cần ít nhất 2 điểm tuần tra.")

        self.initial_position: np.ndarray = self.waypoints[0].copy()
        self.position: np.ndarray = self.initial_position.copy()
        self.velocity: np.ndarray = np.zeros(2, dtype=np.float64)
        self.heading: float = 0.0

        self.target_wp_idx: int = 1
        self.current_path: Optional[np.ndarray] = None
        self.path_idx: int = 0
        self.wait_timer: float = 0.0

    def reset(self, rng: Optional[np.random.Generator] = None) -> None:
        """Đưa người về vị trí xuất phát ban đầu và làm mới vận tốc/đường đi."""
        self.position = self.initial_position.copy()
        self.velocity = np.zeros(2, dtype=np.float64)
        self.heading = 0.0
        self.target_wp_idx = 1
        self.current_path = None
        self.path_idx = 0
        self.wait_timer = 0.0
        if rng is not None:
            self.base_speed = float(rng.uniform(config.PERSON_SPEED_MIN, config.PERSON_SPEED_MAX))

    def plan_route(
        self,
        planner: Any,
        temp_blocked: Optional[set[tuple[int, int]]] = None,
    ) -> bool:
        """Tìm tuyến tránh vật cản tĩnh từ vị trí hiện tại tới điểm đích tuần tra kế tiếp."""
        goal = self.waypoints[self.target_wp_idx]
        path = planner.plan(self.position, goal, temp_blocked=temp_blocked)
        if path is not None and len(path) > 0:
            self.current_path = path
            self.path_idx = 1 if len(path) > 1 else 0
            return True
        self.current_path = None
        self.path_idx = 0
        return False

    def propose_step(
        self,
        dt: float,
        person_planner: Any,
        temp_blocked: Optional[set[tuple[int, int]]] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Tính vị trí dự kiến kế tiếp (next_pos, velocity) trong 1 tick dt.
        Chưa ghi đè self.position cho tới khi Simulation xác nhận không va chạm.
        """
        goal = self.waypoints[self.target_wp_idx]
        if float(np.hypot(goal[0] - self.position[0], goal[1] - self.position[1])) <= 0.18:
            self.target_wp_idx = (self.target_wp_idx + 1) % len(self.waypoints)
            self.current_path = None

        if self.current_path is None or self.path_idx >= len(self.current_path):
            ok = self.plan_route(person_planner, temp_blocked=temp_blocked)
            if not ok:
                # Đổi sang điểm tuần tra kế tiếp nếu điểm hiện hành đang tạm bị bít
                self.target_wp_idx = (self.target_wp_idx + 1) % len(self.waypoints)
                return self.position.copy(), np.zeros(2, dtype=np.float64)

        assert self.current_path is not None
        while self.path_idx < len(self.current_path) - 1:
            wp = self.current_path[self.path_idx]
            if float(np.hypot(wp[0] - self.position[0], wp[1] - self.position[1])) <= 0.15:
                self.path_idx += 1
            else:
                break

        target = self.current_path[self.path_idx]
        delta = target - self.position
        dist = float(np.hypot(delta[0], delta[1]))
        if dist <= 1e-6:
            return self.position.copy(), np.zeros(2, dtype=np.float64)

        step_len = min(dist, self.base_speed * float(dt))
        direction = delta / dist
        next_pos = self.position + direction * step_len
        vel = direction * (step_len / float(dt))
        return next_pos, vel

    def commit_step(self, next_pos: np.ndarray, vel: np.ndarray) -> None:
        """Xác nhận bước di chuyển hợp lệ sau khi đã qua kiểm tra va chạm."""
        self.position = np.asarray(next_pos, dtype=np.float64).reshape(2).copy()
        self.velocity = np.asarray(vel, dtype=np.float64).reshape(2).copy()
        if float(np.hypot(vel[0], vel[1])) > 1e-6:
            self.heading = float(math.atan2(float(vel[1]), float(vel[0])))
        self.wait_timer = 0.0

    def hold_step(self, dt: float) -> None:
        """Giữ nguyên vị trí khi bị chắn đường và tích lũy thời gian chờ để replan."""
        self.velocity = np.zeros(2, dtype=np.float64)
        self.wait_timer += float(dt)
        if self.wait_timer >= 1.5:
            # Buộc lập lại đường đi ở tick tiếp theo
            self.current_path = None
            self.wait_timer = 0.0
