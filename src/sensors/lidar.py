"""
Mô phỏng cảm biến LiDAR 2D 360 độ (120 tia, tầm 8.0 m, 200 bước/tia).

Công thức toán học áp dụng:
1. Góc tia trong hệ tọa độ World:
       angle_i = theta + beam_angle_i
       p_world(r) = [x + r * cos(angle_i), y + r * sin(angle_i)]
2. Nhiễu Gaussian tùy chọn (chỉ áp dụng cho tia trúng vật cản khi bật):
       r_meas = clip(r_true + N(0, sigma^2), r_min, r_max),  sigma = 0.05 m
3. Chuyển đổi hệ tọa độ bằng ma trận xoay 2D R(theta):
       R(theta) = [[cos(theta), -sin(theta)],
                   [sin(theta),  cos(theta)]]
       p_robot = R(-theta) @ (p_world - position)
       p_world = R(theta) @ p_robot + position
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

import numpy as np

import config
from src.models import LidarScan
from src.obstacle import DynamicObstacle, Obstacle


class Lidar:
    """
    Cảm biến LiDAR 2D 360° riêng của từng robot.

    Lưu ý:
    - Luôn loại trừ chính thân robot chủ khỏi phép ray casting.
    - Tia không trúng vật cản có hit_mask = False và không trở thành vật cản trong DWA/LocalMap.
    - Thông tin hit_types / hit_ids / hit_velocities là siêu dữ liệu bổ trợ của trình mô phỏng.
    """

    def __init__(
        self,
        num_rays: int = config.LIDAR_NUM_RAYS,
        max_range: float = config.LIDAR_MAX_RANGE,
        ray_steps: int = config.LIDAR_RAY_STEPS,
        noise_enabled: bool = config.LIDAR_NOISE_ENABLED,
        noise_std: float = config.LIDAR_NOISE_STD,
        min_range: float = config.LIDAR_MIN_RANGE,
        seed: Optional[int] = config.DEFAULT_SEED,
    ) -> None:
        self.num_rays: int = int(num_rays)
        self.max_range: float = float(max_range)
        self.ray_steps: int = int(ray_steps)
        self.noise_enabled: bool = bool(noise_enabled)
        self.noise_std: float = float(noise_std)
        self.min_range: float = float(min_range)
        self.rng: np.random.Generator = np.random.default_rng(seed)

        # Góc tương đối của 120 tia trong Robot Frame [0, 2*pi)
        self.beam_angles: np.ndarray = np.linspace(
            0.0, 2.0 * math.pi, self.num_rays, endpoint=False, dtype=np.float64
        )
        # 200 bước lấy mẫu đều dọc mỗi tia: delta_r = max_range / ray_steps = 0.04 m
        self.r_steps: np.ndarray = np.linspace(
            self.max_range / self.ray_steps,
            self.max_range,
            self.ray_steps,
            dtype=np.float64,
        )
        # Bộ nhớ đệm hình học tĩnh (chỉ áp dụng cho tuple bất biến để an toàn tuyệt đối)
        self._cached_static_tuple: Optional[tuple[Obstacle, ...]] = None
        self._cached_compiled_static: Optional[dict[str, Any]] = None

    # -------------------------------------------------------------------------
    # CHUYỂN ĐỔI HỆ TỌA ĐỘ BẰNG MA TRẬN XOAY 2D
    # -------------------------------------------------------------------------
    @staticmethod
    def rotation_matrix_2d(theta: float) -> np.ndarray:
        """Ma trận xoay 2D chuẩn R(theta) = [[cos, -sin], [sin, cos]]."""
        c = math.cos(float(theta))
        s = math.sin(float(theta))
        return np.array([[c, -s], [s, c]], dtype=np.float64)

    @classmethod
    def world_to_robot_frame(
        cls,
        points_world: np.ndarray,
        robot_pose: np.ndarray | tuple[float, float, float],
    ) -> np.ndarray:
        """
        Đổi điểm từ World Frame sang Robot Frame:
            p_robot = R(-theta) @ (p_world - position)
        Hỗ trợ cả 1 điểm shape (2,) và đám mây điểm shape (N, 2).
        """
        pts = np.asarray(points_world, dtype=np.float64)
        pos = np.asarray(robot_pose[:2], dtype=np.float64).reshape(2)
        theta = float(robot_pose[2])
        rot_inv = cls.rotation_matrix_2d(-theta)

        if pts.ndim == 1:
            return rot_inv @ (pts - pos)
        # Với mảng (N, 2) các hàng vector: (pts - pos) @ R(-theta)^T
        return (pts - pos) @ rot_inv.T

    @classmethod
    def robot_to_world_frame(
        cls,
        points_robot: np.ndarray,
        robot_pose: np.ndarray | tuple[float, float, float],
    ) -> np.ndarray:
        """
        Đổi điểm từ Robot Frame sang World Frame:
            p_world = R(theta) @ p_robot + position
        Hỗ trợ cả 1 điểm shape (2,) và đám mây điểm shape (N, 2).
        """
        pts = np.asarray(points_robot, dtype=np.float64)
        pos = np.asarray(robot_pose[:2], dtype=np.float64).reshape(2)
        theta = float(robot_pose[2])
        rot = cls.rotation_matrix_2d(theta)

        if pts.ndim == 1:
            return (rot @ pts) + pos
        return (pts @ rot.T) + pos

    # -------------------------------------------------------------------------
    # RAY CASTING MỘT TIA & QUÉT 360 ĐỘ VECTOR HÓA
    # -------------------------------------------------------------------------
    @staticmethod
    def _extract_snapshot_lists(
        snapshot: Any,
    ) -> tuple[Iterable[Obstacle], Iterable[DynamicObstacle], Iterable[Any]]:
        """Trích xuất (static_obstacles, people, robots) linh hoạt từ dict hoặc object snapshot."""
        if snapshot is None:
            return (), (), ()
        if isinstance(snapshot, dict):
            return (
                snapshot.get("static_obstacles", ()),
                snapshot.get("dynamic_obstacles", ()),
                snapshot.get("robots", ()),
            )
        return (
            getattr(snapshot, "static_obstacles", ()),
            getattr(snapshot, "dynamic_obstacles", ()),
            getattr(snapshot, "robots", ()),
        )

    @staticmethod
    def _batch_rays_hit_aabbs(
        ox: float,
        oy: float,
        inv_x: np.ndarray,
        inv_y: np.ndarray,
        par_x: np.ndarray,
        par_y: np.ndarray,
        max_range: float,
        aabbs: np.ndarray,
    ) -> np.ndarray:
        """
        Phép lọc nhanh Slab-Test vector hóa 2 chiều (K vật cản x N tia) kiểm tra đoạn tia
        [0, max_range] có giao với từng hộp bao AABB [xmin, ymin, xmax, ymax] hay không.
        Trả về mặt nạ boolean shape (K, N_rays).
        """
        xmin = aabbs[:, 0:1]
        ymin = aabbs[:, 1:2]
        xmax = aabbs[:, 2:3]
        ymax = aabbs[:, 3:4]

        with np.errstate(divide="ignore", invalid="ignore"):
            tx1 = (xmin - ox) * inv_x[None, :]
            tx2 = (xmax - ox) * inv_x[None, :]
            tmin_x = np.minimum(tx1, tx2)
            tmax_x = np.maximum(tx1, tx2)

            ty1 = (ymin - oy) * inv_y[None, :]
            ty2 = (ymax - oy) * inv_y[None, :]
            tmin_y = np.minimum(ty1, ty2)
            tmax_y = np.maximum(ty1, ty2)

            if bool(np.any(par_x)):
                in_x = (ox >= xmin) & (ox <= xmax)
                tmin_x = np.where(par_x[None, :], np.where(in_x, -np.inf, np.inf), tmin_x)
                tmax_x = np.where(par_x[None, :], np.where(in_x, np.inf, -np.inf), tmax_x)

            if bool(np.any(par_y)):
                in_y = (oy >= ymin) & (oy <= ymax)
                tmin_y = np.where(par_y[None, :], np.where(in_y, -np.inf, np.inf), tmin_y)
                tmax_y = np.where(par_y[None, :], np.where(in_y, np.inf, -np.inf), tmax_y)

            t_enter = np.maximum(tmin_x, tmin_y)
            t_exit = np.minimum(tmax_x, tmax_y)
            return (t_exit >= np.maximum(0.0, t_enter)) & (t_enter <= max_range)

    @staticmethod
    def _compile_static_obstacles(static_obs: Iterable[Obstacle]) -> dict[str, Any]:
        """Tiền biên dịch danh sách vật cản vật lý tĩnh sang mảng NumPy theo loại hình học."""
        rect_aabbs: list[tuple[float, float, float, float]] = []
        rect_ids: list[str] = []
        circ_aabbs: list[tuple[float, float, float, float]] = []
        circ_centers: list[tuple[float, float]] = []
        circ_r2: list[float] = []
        circ_ids: list[str] = []
        polygons: list[Obstacle] = []

        for obs in static_obs:
            if not obs.is_physical:
                continue
            if obs.shape_type == "rectangle":
                rect_aabbs.append(obs.aabb)
                rect_ids.append(obs.obstacle_id)
            elif obs.shape_type == "circle":
                circ_aabbs.append(obs.aabb)
                circ_centers.append((float(obs.center[0]), float(obs.center[1])))
                circ_r2.append(float(obs.radius * obs.radius))
                circ_ids.append(obs.obstacle_id)
            else:
                polygons.append(obs)

        return {
            "rect_aabbs": np.asarray(rect_aabbs, dtype=np.float64).reshape((-1, 4)),
            "rect_ids": rect_ids,
            "circ_aabbs": np.asarray(circ_aabbs, dtype=np.float64).reshape((-1, 4)),
            "circ_centers": np.asarray(circ_centers, dtype=np.float64).reshape((-1, 2)),
            "circ_r2": np.asarray(circ_r2, dtype=np.float64),
            "circ_ids": circ_ids,
            "polygons": polygons,
        }

    def _get_compiled_static(self, static_obs: Iterable[Obstacle]) -> dict[str, Any]:
        if isinstance(static_obs, tuple):
            if static_obs is self._cached_static_tuple and self._cached_compiled_static is not None:
                return self._cached_compiled_static
            compiled = self._compile_static_obstacles(static_obs)
            self._cached_static_tuple = static_obs
            self._cached_compiled_static = compiled
            return compiled
        return self._compile_static_obstacles(static_obs)

    def ray_cast(
        self,
        origin: np.ndarray | tuple[float, float],
        angle: float,
        snapshot: Any,
        exclude_robot_id: Optional[str] = None,
    ) -> tuple[float, bool, str, Optional[str], np.ndarray]:
        """
        Bắn 1 tia duy nhất từ origin theo góc tuyệt đối angle (rad) trong World Frame
        bằng đúng 200 bước lấy mẫu tia. Trả về:
            (range_m, hit_flag, hit_type, hit_id, hit_velocity_xy)
        """
        pose = np.array([float(origin[0]), float(origin[1]), float(angle)], dtype=np.float64)
        single_scan = self._cast_beams(
            origin_xy=(float(pose[0]), float(pose[1])),
            world_angles=np.array([float(angle)], dtype=np.float64),
            snapshot=snapshot,
            exclude_robot_id=exclude_robot_id,
        )
        return (
            float(single_scan[0][0]),
            bool(single_scan[1][0]),
            single_scan[2][0],
            single_scan[3][0],
            single_scan[4][0],
        )

    def _cast_beams(
        self,
        origin_xy: tuple[float, float],
        world_angles: np.ndarray,
        snapshot: Any,
        exclude_robot_id: Optional[str],
    ) -> tuple[np.ndarray, np.ndarray, list[str], list[Optional[str]], np.ndarray]:
        """
        Lõi ray casting vector hóa theo đúng 200 bước/tia tìm giao điểm đầu tiên với
        Rectangle, Circle, Polygon (tĩnh), người di chuyển và các robot khác.
        """
        ox, oy = float(origin_xy[0]), float(origin_xy[1])
        n_rays = len(world_angles)
        n_steps = self.ray_steps
        rmax = self.max_range

        cos_a = np.cos(world_angles)
        sin_a = np.sin(world_angles)
        par_x = np.abs(cos_a) <= 1e-12
        par_y = np.abs(sin_a) <= 1e-12
        inv_x = np.where(~par_x, 1.0 / np.where(par_x, 1.0, cos_a), np.inf)
        inv_y = np.where(~par_y, 1.0 / np.where(par_y, 1.0, sin_a), np.inf)

        # Lưới tọa độ lấy mẫu (n_rays, n_steps) trong World Frame
        px = ox + cos_a[:, None] * self.r_steps[None, :]
        py = oy + sin_a[:, None] * self.r_steps[None, :]

        best_step = np.full(n_rays, n_steps, dtype=np.int32)
        hit_types: list[str] = ["none"] * n_rays
        hit_ids: list[Optional[str]] = [None] * n_rays
        hit_vels: np.ndarray = np.zeros((n_rays, 2), dtype=np.float64)

        static_obs, dyn_people, robots = self._extract_snapshot_lists(snapshot)
        scan_xmin, scan_ymin = ox - rmax, oy - rmax
        scan_xmax, scan_ymax = ox + rmax, oy + rmax

        compiled = self._get_compiled_static(static_obs)

        # 1a. Kiểm tra hàng loạt vật cản Rectangle tĩnh bằng Slab-Test 2D + lấy mẫu 200 bước
        rect_aabbs = compiled["rect_aabbs"]
        if len(rect_aabbs) > 0:
            in_win = (
                (rect_aabbs[:, 2] >= scan_xmin)
                & (rect_aabbs[:, 0] <= scan_xmax)
                & (rect_aabbs[:, 3] >= scan_ymin)
                & (rect_aabbs[:, 1] <= scan_ymax)
            )
            act_rect_idx = np.flatnonzero(in_win)
            if len(act_rect_idx) > 0:
                act_boxes = rect_aabbs[act_rect_idx]
                slab = self._batch_rays_hit_aabbs(ox, oy, inv_x, inv_y, par_x, par_y, rmax, act_boxes)
                k_arr, r_arr = np.nonzero(slab)
                if len(k_arr) > 0:
                    sub_x = px[r_arr]
                    sub_y = py[r_arr]
                    hits = (
                        (sub_x >= act_boxes[k_arr, 0:1])
                        & (sub_x <= act_boxes[k_arr, 2:3])
                        & (sub_y >= act_boxes[k_arr, 1:2])
                        & (sub_y <= act_boxes[k_arr, 3:4])
                    )
                    any_hit = np.any(hits, axis=1)
                    if bool(np.any(any_hit)):
                        hit_pairs = np.flatnonzero(any_hit)
                        first_steps = np.argmax(hits[hit_pairs], axis=1)
                        rect_ids = compiled["rect_ids"]
                        for idx_m, st_val in zip(hit_pairs.tolist(), first_steps.tolist()):
                            r_idx = int(r_arr[idx_m])
                            if st_val < best_step[r_idx]:
                                best_step[r_idx] = st_val
                                hit_types[r_idx] = "static"
                                hit_ids[r_idx] = rect_ids[int(act_rect_idx[int(k_arr[idx_m])])]
                                hit_vels[r_idx] = (0.0, 0.0)

        # 1b. Kiểm tra hàng loạt vật cản Circle tĩnh
        circ_aabbs = compiled["circ_aabbs"]
        if len(circ_aabbs) > 0:
            in_win_c = (
                (circ_aabbs[:, 2] >= scan_xmin)
                & (circ_aabbs[:, 0] <= scan_xmax)
                & (circ_aabbs[:, 3] >= scan_ymin)
                & (circ_aabbs[:, 1] <= scan_ymax)
            )
            act_circ_idx = np.flatnonzero(in_win_c)
            if len(act_circ_idx) > 0:
                act_c_boxes = circ_aabbs[act_circ_idx]
                slab_c = self._batch_rays_hit_aabbs(ox, oy, inv_x, inv_y, par_x, par_y, rmax, act_c_boxes)
                k_arr, r_arr = np.nonzero(slab_c)
                if len(k_arr) > 0:
                    act_centers = compiled["circ_centers"][act_circ_idx]
                    act_r2 = compiled["circ_r2"][act_circ_idx]
                    dx = px[r_arr] - act_centers[k_arr, 0:1]
                    dy = py[r_arr] - act_centers[k_arr, 1:2]
                    hits = (dx * dx + dy * dy) <= act_r2[k_arr, None]
                    any_hit = np.any(hits, axis=1)
                    if bool(np.any(any_hit)):
                        hit_pairs = np.flatnonzero(any_hit)
                        first_steps = np.argmax(hits[hit_pairs], axis=1)
                        circ_ids = compiled["circ_ids"]
                        for idx_m, st_val in zip(hit_pairs.tolist(), first_steps.tolist()):
                            r_idx = int(r_arr[idx_m])
                            if st_val < best_step[r_idx]:
                                best_step[r_idx] = st_val
                                hit_types[r_idx] = "static"
                                hit_ids[r_idx] = circ_ids[int(act_circ_idx[int(k_arr[idx_m])])]
                                hit_vels[r_idx] = (0.0, 0.0)

        # 1c. Kiểm tra vật cản Polygon lồi 48 cạnh (hồ cá trung tâm A1)
        for obs in compiled["polygons"]:
            if not obs.intersects_aabb(scan_xmin, scan_ymin, scan_xmax, scan_ymax):
                continue
            bx0, by0, bx1, by1 = obs.aabb
            poly_box = np.array([[bx0, by0, bx1, by1]], dtype=np.float64)
            ray_mask = self._batch_rays_hit_aabbs(ox, oy, inv_x, inv_y, par_x, par_y, rmax, poly_box)[0]
            ray_indices = np.flatnonzero(ray_mask)
            if len(ray_indices) == 0:
                continue

            sub_x = px[ray_indices]
            sub_y = py[ray_indices]
            in_box = (sub_x >= bx0) & (sub_x <= bx1) & (sub_y >= by0) & (sub_y <= by1)
            if not bool(np.any(in_box)):
                continue
            hits = np.zeros_like(in_box, dtype=bool)
            cand_pts_x = sub_x[in_box][:, None]
            cand_pts_y = sub_y[in_box][:, None]
            rel_x = cand_pts_x - obs.vertices[None, :, 0]
            rel_y = cand_pts_y - obs.vertices[None, :, 1]
            cross = obs.edges[None, :, 0] * rel_y - obs.edges[None, :, 1] * rel_x
            hits[in_box] = np.all(cross >= -1e-12, axis=1)

            any_hit = np.any(hits, axis=1)
            if not bool(np.any(any_hit)):
                continue
            first_steps = np.argmax(hits, axis=1)
            for local_i in np.flatnonzero(any_hit):
                r_idx = int(ray_indices[local_i])
                st = int(first_steps[local_i])
                if st < best_step[r_idx]:
                    best_step[r_idx] = st
                    hit_types[r_idx] = "static"
                    hit_ids[r_idx] = obs.obstacle_id
                    hit_vels[r_idx] = (0.0, 0.0)

        # 2 & 3. Gom kiểm tra 6 người di chuyển và các robot khác (hình tròn động)
        dyn_boxes: list[tuple[float, float, float, float]] = []
        dyn_centers: list[tuple[float, float]] = []
        dyn_r2: list[float] = []
        dyn_meta: list[tuple[str, str, float, float]] = []

        for person in dyn_people:
            cx, cy = float(person.position[0]), float(person.position[1])
            pr = float(person.radius)
            if cx + pr < scan_xmin or cx - pr > scan_xmax or cy + pr < scan_ymin or cy - pr > scan_ymax:
                continue
            dyn_boxes.append((cx - pr, cy - pr, cx + pr, cy + pr))
            dyn_centers.append((cx, cy))
            dyn_r2.append(pr * pr)
            dyn_meta.append(("person", person.person_id, float(person.velocity[0]), float(person.velocity[1])))

        for other in robots:
            other_id = getattr(other, "robot_id", None) if not isinstance(other, dict) else other.get("robot_id")
            if exclude_robot_id is not None and str(other_id) == str(exclude_robot_id):
                continue

            if isinstance(other, dict):
                opose = np.asarray(other["pose"], dtype=np.float64)
                orad = float(other.get("bounding_radius", config.ROBOT_BOUNDING_RADIUS))
                ovel = np.asarray(other.get("velocity_xy", (0.0, 0.0)), dtype=np.float64)
            else:
                opose = other.pose
                orad = float(other.bounding_radius)
                v_lin, _ = other.forward_kinematics(other.v_l, other.v_r)
                ovel = np.array(
                    [v_lin * math.cos(float(opose[2])), v_lin * math.sin(float(opose[2]))],
                    dtype=np.float64,
                )

            cx, cy = float(opose[0]), float(opose[1])
            if cx + orad < scan_xmin or cx - orad > scan_xmax or cy + orad < scan_ymin or cy - orad > scan_ymax:
                continue
            dyn_boxes.append((cx - orad, cy - orad, cx + orad, cy + orad))
            dyn_centers.append((cx, cy))
            dyn_r2.append(orad * orad)
            dyn_meta.append(("robot", str(other_id), float(ovel[0]), float(ovel[1])))

        if dyn_boxes:
            d_boxes_arr = np.asarray(dyn_boxes, dtype=np.float64)
            slab_d = self._batch_rays_hit_aabbs(ox, oy, inv_x, inv_y, par_x, par_y, rmax, d_boxes_arr)
            k_arr, r_arr = np.nonzero(slab_d)
            if len(k_arr) > 0:
                d_centers_arr = np.asarray(dyn_centers, dtype=np.float64)
                d_r2_arr = np.asarray(dyn_r2, dtype=np.float64)
                dx = px[r_arr] - d_centers_arr[k_arr, 0:1]
                dy = py[r_arr] - d_centers_arr[k_arr, 1:2]
                hits = (dx * dx + dy * dy) <= d_r2_arr[k_arr, None]
                any_hit = np.any(hits, axis=1)
                if bool(np.any(any_hit)):
                    hit_pairs = np.flatnonzero(any_hit)
                    first_steps = np.argmax(hits[hit_pairs], axis=1)
                    for idx_m, st_val in zip(hit_pairs.tolist(), first_steps.tolist()):
                        r_idx = int(r_arr[idx_m])
                        if st_val < best_step[r_idx]:
                            best_step[r_idx] = st_val
                            htype, hid, hvx, hvy = dyn_meta[int(k_arr[idx_m])]
                            hit_types[r_idx] = htype
                            hit_ids[r_idx] = hid
                            hit_vels[r_idx] = (hvx, hvy)

        hit_mask = best_step < n_steps
        ranges = np.where(hit_mask, self.r_steps[np.minimum(best_step, n_steps - 1)], rmax)
        return ranges, hit_mask, hit_types, hit_ids, hit_vels

    def scan(
        self,
        robot_pose: np.ndarray | tuple[float, float, float],
        robot_id: Optional[str] = None,
        snapshot: Any = None,
        sim_time: float = 0.0,
    ) -> LidarScan:
        """
        Thực hiện một phép quét LiDAR 360° đầy đủ 120 tia từ tư thế robot_pose [x, y, theta].
        Áp dụng nhiễu Gaussian (nếu bật) CHỈ trên các tia thực sự trúng vật cản, sau đó
        tính đồng bộ tọa độ điểm đầu mút trong cả World Frame và Robot Frame.
        """
        pose = np.asarray(robot_pose, dtype=np.float64).reshape(3)
        ox, oy, theta = float(pose[0]), float(pose[1]), float(pose[2])
        world_angles = theta + self.beam_angles

        ranges, hit_mask, hit_types, hit_ids, hit_vels = self._cast_beams(
            origin_xy=(ox, oy),
            world_angles=world_angles,
            snapshot=snapshot,
            exclude_robot_id=robot_id,
        )

        # Áp dụng nhiễu Gaussian sau đo và giới hạn khoảng cách hợp lệ cho các tia có hit_mask=True
        if self.noise_enabled and bool(np.any(hit_mask)):
            noisy = ranges.copy()
            num_hits = int(np.sum(hit_mask))
            noise = self.rng.normal(loc=0.0, scale=self.noise_std, size=num_hits)
            noisy[hit_mask] = np.clip(noisy[hit_mask] + noise, self.min_range, self.max_range)
            ranges = noisy

        # Tọa độ điểm trong Robot Frame và chuyển sang World Frame bằng ma trận xoay 2D
        pts_robot = np.column_stack(
            (ranges * np.cos(self.beam_angles), ranges * np.sin(self.beam_angles))
        )
        pts_world = self.robot_to_world_frame(pts_robot, pose)

        return LidarScan(
            angles=self.beam_angles.copy(),
            ranges=ranges,
            hit_mask=hit_mask,
            points_world=pts_world,
            points_robot=pts_robot,
            hit_types=hit_types,
            hit_ids=hit_ids,
            hit_velocities=hit_vels,
            timestamp=float(sim_time),
        )
