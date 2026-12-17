"""
Kiểm tra va chạm hình học độc lập nhiều lớp (CollisionChecker).

Công thức toán học áp dụng:
1. Vùng bao robot và người:
   - Đĩa bao thân robot: R_robot = 0.375 m (bao trọn hình chữ nhật 0.6 x 0.45 m tại mọi góc theta).
   - Đĩa bao người di chuyển: R_person = 0.25 m.
2. Va chạm với vật cản tĩnh O (Rectangle / Circle / Polygon 48 cạnh):
   - Tại tư thế p = (x, y): va chạm khi dist(p, O) <= R (hoặc ra ngoài tường biên bản đồ).
   - Suốt bước chuyển động [p0, p1]: va chạm khi dist([p0, p1], O) <= R (loại trừ hoàn toàn
     hiện tượng nhảy xuyên góc bàn hoặc vách ngăn mỏng 0.25 m giữa hai tick).
3. Va chạm chuyển động tương đối liên tick giữa hai đối tượng động A và B trong t in [0, 1]:
   - delta_p0 = p_A0 - p_B0
   - delta_v  = (p_A1 - p_A0) - (p_B1 - p_B0)
   - t* = clip(-(delta_p0 . delta_v) / ||delta_v||^2, 0.0, 1.0)
   - d_min = ||delta_p0 + t* * delta_v||_2
   - Va chạm xảy ra khi d_min <= R_A + R_B (0.75 m cho robot-robot; 0.625 m cho robot-người).
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

import numpy as np

import config
from src.models import MotionProposal
from src.obstacle import Obstacle


class CollisionChecker:
    """
    Bộ kiểm tra va chạm hình học độc lập, hoạt động trực tiếp trên danh sách Obstacle thống nhất
    của Restaurant cùng đề xuất chuyển động của các robot và 6 người di chuyển.
    """

    def __init__(
        self,
        static_obstacles: Iterable[Obstacle],
        map_width: float = config.MAP_WIDTH,
        map_height: float = config.MAP_HEIGHT,
        robot_radius: float = config.ROBOT_BOUNDING_RADIUS,
        person_radius: float = config.PERSON_RADIUS,
    ) -> None:
        self.static_obstacles: list[Obstacle] = [
            obs for obs in static_obstacles if obs.is_physical
        ]
        self.map_width: float = float(map_width)
        self.map_height: float = float(map_height)
        self.robot_radius: float = float(robot_radius)
        self.person_radius: float = float(person_radius)

        # Tiền phân tách mảng NumPy cho Rectangle và Circle để kiểm tra pose cực nhanh (vector hóa)
        rects = [o for o in self.static_obstacles if o.shape_type == "rectangle"]
        circs = [o for o in self.static_obstacles if o.shape_type == "circle"]
        polys = [o for o in self.static_obstacles if o.shape_type == "polygon"]

        if rects:
            self._rect_ids: list[str] = [o.obstacle_id for o in rects]
            aabbs = np.array([o.aabb for o in rects], dtype=np.float64)
            self._rect_x0: np.ndarray = aabbs[:, 0]
            self._rect_y0: np.ndarray = aabbs[:, 1]
            self._rect_x1: np.ndarray = aabbs[:, 2]
            self._rect_y1: np.ndarray = aabbs[:, 3]
        else:
            self._rect_ids = []
            self._rect_x0 = np.empty(0, dtype=np.float64)
            self._rect_y0 = np.empty(0, dtype=np.float64)
            self._rect_x1 = np.empty(0, dtype=np.float64)
            self._rect_y1 = np.empty(0, dtype=np.float64)

        if circs:
            self._circ_ids: list[str] = [o.obstacle_id for o in circs]
            self._circ_cx: np.ndarray = np.array([o.center[0] for o in circs], dtype=np.float64)
            self._circ_cy: np.ndarray = np.array([o.center[1] for o in circs], dtype=np.float64)
            self._circ_r: np.ndarray = np.array([o.radius for o in circs], dtype=np.float64)
        else:
            self._circ_ids = []
            self._circ_cx = np.empty(0, dtype=np.float64)
            self._circ_cy = np.empty(0, dtype=np.float64)
            self._circ_r = np.empty(0, dtype=np.float64)

        self._poly_obstacles: list[Obstacle] = polys

    # -------------------------------------------------------------------------
    # KIỂM TRA VỚI BIÊN BẢN ĐỒ VÀ VẬT CẢN TĨNH
    # -------------------------------------------------------------------------
    def find_pose_static_collision(
        self,
        xy: np.ndarray | tuple[float, float],
        radius: Optional[float] = None,
        eps: float = 1e-12,
    ) -> Optional[str]:
        """
        Trả về mã vật cản tĩnh đầu tiên va chạm với đĩa (xy, radius), hoặc "OUT_OF_BOUNDS"
        nếu vượt biên bản đồ; trả về None nếu tư thế hoàn toàn an toàn.
        """
        r = self.robot_radius if radius is None else float(radius)
        px, py = float(xy[0]), float(xy[1])

        if px - r < -eps or px + r > self.map_width + eps or py - r < -eps or py + r > self.map_height + eps:
            return "OUT_OF_BOUNDS"

        if len(self._rect_ids) > 0:
            dx = np.maximum(0.0, np.maximum(self._rect_x0 - px, px - self._rect_x1))
            dy = np.maximum(0.0, np.maximum(self._rect_y0 - py, py - self._rect_y1))
            hit_rects = np.flatnonzero((dx * dx + dy * dy) <= (r + eps) ** 2)
            if len(hit_rects) > 0:
                return self._rect_ids[int(hit_rects[0])]

        if len(self._circ_ids) > 0:
            dx_c = px - self._circ_cx
            dy_c = py - self._circ_cy
            thresh = self._circ_r + r + eps
            hit_circs = np.flatnonzero((dx_c * dx_c + dy_c * dy_c) <= thresh * thresh)
            if len(hit_circs) > 0:
                return self._circ_ids[int(hit_circs[0])]

        for poly in self._poly_obstacles:
            ox0, oy0, ox1, oy1 = poly.aabb
            if px + r < ox0 - eps or px - r > ox1 + eps or py + r < oy0 - eps or py - r > oy1 + eps:
                continue
            if poly.distance_to_point((px, py)) <= r + eps:
                return poly.obstacle_id

        return None

    def check_pose_static(
        self,
        xy: np.ndarray | tuple[float, float],
        radius: Optional[float] = None,
    ) -> bool:
        """Kiểm tra đĩa tròn (xy, radius) có va chạm hoặc tiếp xúc vật cản tĩnh hay không."""
        return self.find_pose_static_collision(xy, radius=radius) is not None

    def find_motion_static_collision(
        self,
        p0: np.ndarray | tuple[float, float],
        p1: np.ndarray | tuple[float, float],
        radius: Optional[float] = None,
        eps: float = 1e-12,
    ) -> Optional[str]:
        """
        Kiểm tra quãng chuyển động thẳng [p0, p1] của đĩa bán kính radius với toàn bộ vật cản tĩnh.
        Phát hiện chính xác cả va chạm tiếp xúc cạnh/góc/mặt cong lẫn xuyên vách mỏng liên tick.
        """
        r = self.robot_radius if radius is None else float(radius)
        a = np.asarray(p0[:2], dtype=np.float64).reshape(2)
        b = np.asarray(p1[:2], dtype=np.float64).reshape(2)

        hit0 = self.find_pose_static_collision(a, radius=r, eps=eps)
        if hit0 is not None:
            return hit0
        hit1 = self.find_pose_static_collision(b, radius=r, eps=eps)
        if hit1 is not None:
            return hit1

        # Nếu hai đầu mút trùng nhau thì kiểm tra pose đã đủ
        if float(np.hypot(b[0] - a[0], b[1] - a[1])) <= 1e-12:
            return None

        xmin = min(float(a[0]), float(b[0])) - r - eps
        xmax = max(float(a[0]), float(b[0])) + r + eps
        ymin = min(float(a[1]), float(b[1])) - r - eps
        ymax = max(float(a[1]), float(b[1])) + r + eps

        for obs in self.static_obstacles:
            if not obs.intersects_aabb(xmin, ymin, xmax, ymax):
                continue
            if obs.distance_to_segment(a, b) <= r + eps:
                return obs.obstacle_id
        return None

    def check_motion_static(
        self,
        p0: np.ndarray | tuple[float, float],
        p1: np.ndarray | tuple[float, float],
        radius: Optional[float] = None,
    ) -> bool:
        """Trả về True nếu quãng di chuyển [p0, p1] của đĩa bán kính radius va chạm vật cản tĩnh."""
        return self.find_motion_static_collision(p0, p1, radius=radius) is not None

    def check_trajectory_static(
        self,
        trajectory_xy: np.ndarray,
        radius: Optional[float] = None,
    ) -> bool:
        """Kiểm tra chuỗi các phân đoạn nội suy liên tiếp (M, 2+) với vật cản tĩnh."""
        r = self.robot_radius if radius is None else float(radius)
        pts = np.asarray(trajectory_xy, dtype=np.float64)
        if len(pts) == 0:
            return False
        if len(pts) == 1:
            return self.check_pose_static(pts[0, :2], radius=r)
        for i in range(len(pts) - 1):
            if self.check_motion_static(pts[i, :2], pts[i + 1, :2], radius=r):
                return True
        return False

    # -------------------------------------------------------------------------
    # KIỂM TRA CHUYỂN ĐỘNG TƯƠNG ĐỐI LIÊN TICK GIỮA HAI TÁC NHÂN ĐỘNG
    # -------------------------------------------------------------------------
    @staticmethod
    def min_distance_pair_dynamic(
        a0: np.ndarray | tuple[float, float],
        a1: np.ndarray | tuple[float, float],
        b0: np.ndarray | tuple[float, float],
        b1: np.ndarray | tuple[float, float],
    ) -> float:
        """
        Tính khoảng cách tâm ngắn nhất d_min giữa hai đối tượng chuyển động tuyến tính
        đồng thời từ a0->a1 và b0->b1 trong bước t in [0, 1].
        """
        pa0 = np.asarray(a0[:2], dtype=np.float64).reshape(2)
        pa1 = np.asarray(a1[:2], dtype=np.float64).reshape(2)
        pb0 = np.asarray(b0[:2], dtype=np.float64).reshape(2)
        pb1 = np.asarray(b1[:2], dtype=np.float64).reshape(2)

        dp0 = pa0 - pb0
        dv = (pa1 - pa0) - (pb1 - pb0)
        dv_norm_sq = float(dp_v := dv[0] * dv[0] + dv[1] * dv[1])
        if dv_norm_sq <= 1e-15:
            return float(math.hypot(float(dp0[0]), float(dp0[1])))

        t_star = -float(dp0[0] * dv[0] + dp0[1] * dv[1]) / dv_norm_sq
        t_star = max(0.0, min(1.0, t_star))
        rel = dp0 + t_star * dv
        return float(math.hypot(float(rel[0]), float(rel[1])))

    @classmethod
    def check_motion_pair_dynamic(
        cls,
        a0: np.ndarray | tuple[float, float],
        a1: np.ndarray | tuple[float, float],
        r_a: float,
        b0: np.ndarray | tuple[float, float],
        b1: np.ndarray | tuple[float, float],
        r_b: float,
        eps: float = 1e-12,
    ) -> bool:
        """
        Kiểm tra hai đĩa động (bán kính r_a và r_b) di chuyển đồng thời a0->a1 và b0->b1
        có giao cắt hoặc tiếp xúc tại bất kỳ thời điểm t in [0, 1] nào hay không.
        """
        d_min = cls.min_distance_pair_dynamic(a0, a1, b0, b1)
        return d_min <= float(r_a) + float(r_b) + eps

    @classmethod
    def check_trajectories_pair_dynamic(
        cls,
        traj_a: np.ndarray,
        r_a: float,
        traj_b: np.ndarray,
        r_b: float,
        eps: float = 1e-12,
    ) -> bool:
        """
        Kiểm tra hai quỹ đạo nội tick có cùng số phân đoạn (hoặc nội suy tuyến tính tương ứng).
        """
        ta = np.asarray(traj_a, dtype=np.float64)[:, :2]
        tb = np.asarray(traj_b, dtype=np.float64)[:, :2]
        if len(ta) == len(tb) and len(ta) >= 2:
            for k in range(len(ta) - 1):
                if cls.check_motion_pair_dynamic(ta[k], ta[k + 1], r_a, tb[k], tb[k + 1], r_b, eps=eps):
                    return True
            return False
        return cls.check_motion_pair_dynamic(ta[0], ta[-1], r_a, tb[0], tb[-1], r_b, eps=eps)

    # -------------------------------------------------------------------------
    # KIỂM TRA TỔNG HỢP CHO ĐỀ XUẤT ROBOT & NGƯỜI TRONG SIMULATION.STEP()
    # -------------------------------------------------------------------------
    def check_person_motion(
        self,
        p0: np.ndarray | tuple[float, float],
        p1: np.ndarray | tuple[float, float],
        radius: Optional[float] = None,
    ) -> bool:
        """Trả về True nếu bước di chuyển của người va chạm vật cản tĩnh."""
        pr = self.person_radius if radius is None else float(radius)
        return self.check_motion_static(p0, p1, radius=pr)

    def check_robot_proposal(
        self,
        proposal: MotionProposal,
        person_motions: Iterable[tuple[str, np.ndarray, np.ndarray, float]] = (),
        other_proposals: Iterable[MotionProposal] = (),
    ) -> dict[str, Any]:
        """
        Kiểm tra toàn diện một MotionProposal của robot với:
        1. Vật cản tĩnh dọc toàn bộ các phân đoạn tick_trajectory.
        2. Từng người di chuyển (person_id, p0, p1, radius).
        3. Từng robot khác (loại trừ chính robot_id của proposal).
        """
        static_hit: Optional[str] = None
        traj = proposal.tick_trajectory
        if len(traj) <= 1:
            static_hit = self.find_pose_static_collision(proposal.predicted_pose[:2], radius=self.robot_radius)
        else:
            for k in range(len(traj) - 1):
                static_hit = self.find_motion_static_collision(
                    traj[k, :2], traj[k + 1, :2], radius=self.robot_radius
                )
                if static_hit is not None:
                    break

        person_hits: list[str] = []
        r0 = proposal.current_pose[:2]
        r1 = proposal.predicted_pose[:2]
        n_sub = max(1, len(traj) - 1)
        for pid, p0, p1, pr in person_motions:
            p0_arr = np.asarray(p0[:2], dtype=np.float64)
            p1_arr = np.asarray(p1[:2], dtype=np.float64)
            if len(traj) >= 2:
                # Chia đồng bộ chuyển động tuyến tính của người theo số phân đoạn của robot
                alphas = np.linspace(0.0, 1.0, n_sub + 1, dtype=np.float64)[:, None]
                p_traj = p0_arr[None, :] + alphas * (p1_arr - p0_arr)[None, :]
                if self.check_trajectories_pair_dynamic(traj[:, :2], self.robot_radius, p_traj, pr):
                    person_hits.append(pid)
            elif self.check_motion_pair_dynamic(r0, r1, self.robot_radius, p0_arr, p1_arr, pr):
                person_hits.append(pid)

        robot_hits: list[str] = []
        for other in other_proposals:
            if other.robot_id == proposal.robot_id:
                continue
            if self.check_trajectories_pair_dynamic(
                traj[:, :2], self.robot_radius, other.tick_trajectory[:, :2], self.robot_radius
            ):
                robot_hits.append(other.robot_id)

        has_collision = (static_hit is not None) or bool(person_hits) or bool(robot_hits)
        return {
            "collision": has_collision,
            "static_obstacle_id": static_hit,
            "person_ids": person_hits,
            "robot_ids": robot_hits,
        }

    def check_all_proposals(
        self,
        robot_proposals: dict[str, MotionProposal],
        person_proposals: dict[str, tuple[np.ndarray, np.ndarray, float]],
    ) -> dict[str, Any]:
        """
        Kiểm tra đồng thời toàn bộ đề xuất của đội robot và 6 người trong một vòng lặp xác nhận.
        Trả về danh sách các xung đột tĩnh và động để FleetManager/Simulation giải quyết ưu tiên.
        """
        robot_static: set[str] = set()
        person_static: set[str] = set()
        robot_person_pairs: list[tuple[str, str]] = []
        robot_robot_pairs: list[tuple[str, str]] = []
        person_person_pairs: list[tuple[str, str]] = []

        # 1. Kiểm tra người với tĩnh và người với người
        person_items = list(person_proposals.items())
        for idx, (pid, (p0, p1, pr)) in enumerate(person_items):
            if self.check_person_motion(p0, p1, radius=pr):
                person_static.add(pid)
            for jdx in range(idx + 1, len(person_items)):
                pid_b, (q0, q1, qr) = person_items[jdx]
                if self.check_motion_pair_dynamic(p0, p1, pr, q0, q1, qr):
                    person_person_pairs.append((pid, pid_b))

        # 2. Kiểm tra robot với tĩnh, robot với người và robot với robot
        person_list = [(pid, p0, p1, pr) for pid, (p0, p1, pr) in person_items]
        robot_items = list(robot_proposals.items())
        for idx, (rid, prop) in enumerate(robot_items):
            if self.check_trajectory_static(prop.tick_trajectory, radius=self.robot_radius):
                robot_static.add(rid)

            n_sub = max(1, len(prop.tick_trajectory) - 1)
            alphas = np.linspace(0.0, 1.0, n_sub + 1, dtype=np.float64)[:, None]
            for pid, p0, p1, pr in person_list:
                p0_arr = np.asarray(p0[:2], dtype=np.float64)
                p1_arr = np.asarray(p1[:2], dtype=np.float64)
                p_traj = p0_arr[None, :] + alphas * (p1_arr - p0_arr)[None, :]
                if self.check_trajectories_pair_dynamic(
                    prop.tick_trajectory[:, :2], self.robot_radius, p_traj, pr
                ):
                    robot_person_pairs.append((rid, pid))

            for jdx in range(idx + 1, len(robot_items)):
                rid_b, prop_b = robot_items[jdx]
                if self.check_trajectories_pair_dynamic(
                    prop.tick_trajectory[:, :2],
                    self.robot_radius,
                    prop_b.tick_trajectory[:, :2],
                    self.robot_radius,
                ):
                    robot_robot_pairs.append((rid, rid_b))

        any_conflict = bool(
            robot_static
            or person_static
            or robot_person_pairs
            or robot_robot_pairs
            or person_person_pairs
        )
        return {
            "has_conflict": any_conflict,
            "robot_static": robot_static,
            "person_static": person_static,
            "robot_person": robot_person_pairs,
            "robot_robot": robot_robot_pairs,
            "person_person": person_person_pairs,
        }
