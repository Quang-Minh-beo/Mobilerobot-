"""
Thuật toán quy hoạch đường đi cục bộ Dynamic Window Approach (DWA).

Công thức toán học áp dụng:
1. Cửa sổ vận tốc động (Dynamic Window):
       v_low  = max(v_min, v - a_max * dt)
       v_high = min(v_max, v + a_max * dt)
       w_low  = max(-omega_max, omega - alpha_max * dt)
       w_high = min(+omega_max, omega + alpha_max * dt)
2. Lọc giới hạn vận tốc vành bánh xe TRƯỚC khi chấm điểm:
       |v - L * omega / 2| <= 0.85 m/s  và  |v + L * omega / 2| <= 0.85 m/s
3. Dự đoán quỹ đạo Euler 2.0 giây (dt_pred = 0.1 s, K = 20 bước -> 21 tư thế).
4. Kiểm tra khoảng cách phanh bảo thủ và đoạn phanh tiếp nối dựa trực tiếp trên điểm trúng LiDAR:
       d_stop(v) = v^2 / (2 * a_max) + |v| * t_delay + d_margin
   (Chỉ dùng tia có hit_mask == True từ LidarScan; dự báo vị trí ngắn hạn cho vật cản động
    đã được LiDAR quét trúng).
5. Hàm tổng điểm chuẩn hóa về [0, 1] (QUY ƯỚC: ĐIỂM LỚN HƠN LÀ TỐT HƠN):
       Score = 0.45 * GoalScore + 0.40 * ClearanceScore + 0.15 * SpeedScore
   Phá hòa: ưu tiên ClearanceScore lớn hơn, tiếp theo |omega| nhỏ hơn (ít quay hơn).
   Tuyệt đối không clipping lệnh vận tốc sau khi đã chọn ứng viên.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

import config
from src.models import DWAResult, LidarScan
from src.robot import Differential_Robot


class DWA_Planner:
    """
    Bộ lập kế hoạch cục bộ DWA sử dụng trực tiếp đám mây điểm trúng LiDAR trong World Frame.
    """

    def __init__(
        self,
        dt: float = config.DT,
        horizon: float = config.DWA_HORIZON,
        dt_pred: float = config.DWA_DT_PRED,
        v_samples: int = config.DWA_V_SAMPLES,
        w_samples: int = config.DWA_W_SAMPLES,
        weight_goal: float = config.DWA_WEIGHT_GOAL,
        weight_clearance: float = config.DWA_WEIGHT_CLEARANCE,
        weight_speed: float = config.DWA_WEIGHT_SPEED,
        clearance_saturation: float = config.DWA_CLEARANCE_SATURATION,
        robot_radius: float = config.ROBOT_BOUNDING_RADIUS,
        safety_margin: float = config.SAFETY_MARGIN,
        wheelbase: float = config.WHEELBASE_L,
        v_min: float = config.V_MIN,
        v_max: float = config.V_MAX,
        a_max: float = config.A_MAX,
        omega_max: float = config.OMEGA_MAX,
        alpha_max: float = config.ALPHA_MAX,
        wheel_v_max: float = config.WHEEL_V_MAX,
    ) -> None:
        self.dt: float = float(dt)
        self.horizon: float = float(horizon)
        self.dt_pred: float = float(dt_pred)
        self.num_steps: int = max(1, int(round(self.horizon / self.dt_pred)))

        self.v_samples: int = int(v_samples)
        self.w_samples: int = int(w_samples)

        self.weight_goal: float = float(weight_goal)
        self.weight_clearance: float = float(weight_clearance)
        self.weight_speed: float = float(weight_speed)
        self.clearance_saturation: float = float(clearance_saturation)

        self.robot_radius: float = float(robot_radius)
        self.safety_margin: float = float(safety_margin)
        self.wheelbase: float = float(wheelbase)
        self.v_min: float = float(v_min)
        self.v_max: float = float(v_max)
        self.a_max: float = float(a_max)
        self.omega_max: float = float(omega_max)
        self.alpha_max: float = float(alpha_max)
        self.wheel_v_max: float = float(wheel_v_max)

        # Khoảng hở tối thiểu bắt buộc dọc quỹ đạo dịch chuyển (bù bước tia 0.04m và độ thưa góc tia)
        self.min_moving_clearance: float = max(0.06, self.safety_margin - 0.03)
        self.last_result: Optional[DWAResult] = None

    # -------------------------------------------------------------------------
    # 1. TÍNH CỬA SỔ VẬN TỐC ĐỘNG & LẤY MẪU ỨNG VIÊN
    # -------------------------------------------------------------------------
    def calculate_dynamic_window(
        self,
        v: float,
        omega: float,
        dt: Optional[float] = None,
        v_upper_cap: Optional[float] = None,
        allow_reverse: bool = False,
    ) -> tuple[float, float, float, float]:
        """
        Tính cửa sổ vận tốc động [v_low, v_high, w_low, w_high] từ vận tốc hiện tại (v, omega)
        theo giới hạn tốc độ và gia tốc vật lý của robot.
        Mặc định ở chế độ tiến DWA thông thường chặn v >= 0.0 để tránh lùi ngẫu nhiên
        (việc lùi thoát kẹt do chu trình Self-Escape điều khiển có kiểm soát); truyền
        allow_reverse=True nếu cần mở toàn bộ miền tới v_min.
        """
        step_dt = self.dt if dt is None else float(dt)
        eff_vmin = self.v_min if allow_reverse else min(0.0, float(v))
        v_low = max(eff_vmin, float(v) - self.a_max * step_dt)
        v_high = min(self.v_max, float(v) + self.a_max * step_dt)

        if v_upper_cap is not None:
            # Giới hạn tốc độ tối đa khi gần đích nhưng không làm rỗng cửa sổ giảm tốc hợp lệ
            capped_max = max(0.0, min(self.v_max, float(v_upper_cap)))
            v_high = min(v_high, max(v_low, capped_max))

        w_low = max(-self.omega_max, float(omega) - self.alpha_max * step_dt)
        w_high = min(self.omega_max, float(omega) + self.alpha_max * step_dt)
        return float(v_low), float(v_high), float(w_low), float(w_high)

    def _sample_candidates(
        self,
        v_low: float,
        v_high: float,
        w_low: float,
        w_high: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Lấy mẫu đều tối thiểu 7 x 13 trong cửa sổ động, bổ sung biên và giá trị 0.0
        (nếu 0.0 nằm trong cửa sổ), sau đó lọc bỏ ứng viên vượt giới hạn bánh xe 0.85 m/s.
        """
        v_grid = np.linspace(v_low, v_high, self.v_samples, dtype=np.float64)
        if v_low <= 0.0 <= v_high:
            v_grid = np.append(v_grid, 0.0)
        v_vals = np.unique(np.round(v_grid, 9))

        w_grid = np.linspace(w_low, w_high, self.w_samples, dtype=np.float64)
        if w_low <= 0.0 <= w_high:
            w_grid = np.append(w_grid, 0.0)
        w_vals = np.unique(np.round(w_grid, 9))

        vv, ww = np.meshgrid(v_vals, w_vals, indexing="ij")
        cand_v = vv.ravel()
        cand_w = ww.ravel()

        # Lọc giới hạn vận tốc dài tại vành bánh xe TRƯỚC khi dự đoán và chấm điểm
        half_l = 0.5 * self.wheelbase
        vl = cand_v - half_l * cand_w
        vr = cand_v + half_l * cand_w
        valid_wheel = (np.abs(vl) <= self.wheel_v_max + 1e-9) & (np.abs(vr) <= self.wheel_v_max + 1e-9)
        return cand_v[valid_wheel], cand_w[valid_wheel]

    # -------------------------------------------------------------------------
    # 2. DỰ ĐOÁN QUỸ ĐẠO EULER 2.0 GIÂY & ĐOẠN PHANH TIẾP NỐI
    # -------------------------------------------------------------------------
    def generate_trajectory(
        self,
        pose: np.ndarray | tuple[float, float, float],
        v: float,
        omega: float,
    ) -> np.ndarray:
        """
        Dự đoán quỹ đạo 2.0 giây (bước 0.1 s -> shape (21, 3)) cho một cặp vận tốc (v, omega)
        bằng cùng phương pháp tích phân Euler tường minh của Differential_Robot.
        """
        p0 = np.asarray(pose, dtype=np.float64).reshape(3)
        traj = np.zeros((self.num_steps + 1, 3), dtype=np.float64)
        traj[0] = p0
        x, y, th = float(p0[0]), float(p0[1]), float(p0[2])
        vf = float(v)
        wf = float(omega)
        dt_p = self.dt_pred

        for k in range(1, self.num_steps + 1):
            x = x + vf * math.cos(th) * dt_p
            y = y + vf * math.sin(th) * dt_p
            th = float(Differential_Robot.normalize_angle(th + wf * dt_p))
            traj[k, 0] = x
            traj[k, 1] = y
            traj[k, 2] = th
        return traj

    def _generate_trajectories_batch(
        self,
        pose: np.ndarray,
        cand_v: np.ndarray,
        cand_w: np.ndarray,
    ) -> np.ndarray:
        """Vector hóa dự đoán Euler trên M ứng viên, trả về mảng shape (M, K+1, 3)."""
        m = len(cand_v)
        trajs = np.zeros((m, self.num_steps + 1, 3), dtype=np.float64)
        trajs[:, 0, :] = pose[None, :]
        x = np.full(m, float(pose[0]), dtype=np.float64)
        y = np.full(m, float(pose[1]), dtype=np.float64)
        th = np.full(m, float(pose[2]), dtype=np.float64)
        dt_p = self.dt_pred

        for k in range(1, self.num_steps + 1):
            x = x + cand_v * np.cos(th) * dt_p
            y = y + cand_v * np.sin(th) * dt_p
            th = Differential_Robot.normalize_angle(th + cand_w * dt_p)
            trajs[:, k, 0] = x
            trajs[:, k, 1] = y
            trajs[:, k, 2] = th
        return trajs

    def compute_braking_distance(self, v: float, noise_enabled: bool = False) -> float:
        """
        Khoảng cách dừng bảo thủ:
            d_stop(v) = v^2 / (2 * a_max) + |v| * t_delay + d_margin
        """
        speed = abs(float(v))
        noise_reserve = config.LIDAR_NOISE_STD if noise_enabled else 0.0
        d_margin = self.safety_margin + noise_reserve
        return (speed * speed) / (2.0 * self.a_max) + speed * config.BRAKING_CONTROL_DELAY + d_margin

    def _generate_braking_segments_batch(
        self,
        pose: np.ndarray,
        cand_v: np.ndarray,
        cand_w: np.ndarray,
    ) -> np.ndarray:
        """
        Mô phỏng đoạn phanh bảo thủ từ tư thế hiện tại:
        - Bước 1 (độ trễ điều khiển 1 tick): chạy với (cand_v, cand_w).
        - Các bước sau: phanh giảm tốc |v| với gia tốc a_max và giảm |omega| với alpha_max về 0.
        Trả về các tư thế đoạn phanh shape (M, B_steps, 2) để kiểm tra không xâm phạm vật cản.
        """
        m = len(cand_v)
        max_brake_steps = int(math.ceil(self.v_max / (self.a_max * self.dt_pred))) + 2
        brake_pts = np.zeros((m, max_brake_steps, 2), dtype=np.float64)

        x = np.full(m, float(pose[0]), dtype=np.float64)
        y = np.full(m, float(pose[1]), dtype=np.float64)
        th = np.full(m, float(pose[2]), dtype=np.float64)
        v_cur = cand_v.copy()
        w_cur = cand_w.copy()
        dt_p = self.dt_pred

        for step_idx in range(max_brake_steps):
            x = x + v_cur * np.cos(th) * dt_p
            y = y + v_cur * np.sin(th) * dt_p
            th = Differential_Robot.normalize_angle(th + w_cur * dt_p)
            brake_pts[:, step_idx, 0] = x
            brake_pts[:, step_idx, 1] = y

            # Sau bước đầu tiên (t_delay = dt), bắt đầu giảm tốc tối đa về 0
            dv = self.a_max * dt_p
            dw = self.alpha_max * dt_p
            v_cur = np.where(np.abs(v_cur) <= dv, 0.0, v_cur - np.sign(v_cur) * dv)
            w_cur = np.where(np.abs(w_cur) <= dw, 0.0, w_cur - np.sign(w_cur) * dw)

        return brake_pts

    # -------------------------------------------------------------------------
    # 3. BA HÀM ĐÁNH GIÁ BẮT BUỘC (ĐIỂM CHUẨN HÓA [0, 1] — LỚN HƠN TỐT HƠN)
    # -------------------------------------------------------------------------
    def calc_to_goal_cost(
        self,
        trajectory: np.ndarray,
        waypoint: np.ndarray | tuple[float, float],
        final_goal: Optional[np.ndarray | tuple[float, float]] = None,
    ) -> float:
        """
        Tính GoalScore trong đoạn [0.0, 1.0] (QUY ƯỚC: ĐIỂM LỚN HƠN LÀ TỐT HƠN).

        - Khi waypoint là đích cuối (final_goal): đánh giá khoảng cách từ điểm cuối quỹ đạo
          tới đích để robot giảm tốc và dừng chính xác tại đích.
        - Khi waypoint là điểm dẫn đường trung gian trên global_path: đánh giá khoảng cách
          tiếp cận gần nhất dọc quỹ đạo dự đoán kết hợp tiến triển của điểm cuối, giúp robot
          bám mượt qua chuỗi waypoint mà không phanh khựng lại ở từng ô lưới 0.25 m.
        """
        wp = np.asarray(waypoint[:2], dtype=np.float64)
        is_final = True
        if final_goal is not None:
            fg = np.asarray(final_goal[:2], dtype=np.float64)
            is_final = float(math.hypot(float(wp[0] - fg[0]), float(wp[1] - fg[1]))) <= 0.20

        end_pose = trajectory[-1]
        dx_end = float(wp[0] - end_pose[0])
        dy_end = float(wp[1] - end_pose[1])
        dist_end = math.hypot(dx_end, dy_end)

        if is_final:
            dist_metric = dist_end
            ref_pose = end_pose
        else:
            pts_xy = trajectory[1:, :2] if len(trajectory) > 1 else trajectory[:, :2]
            dists = np.hypot(pts_xy[:, 0] - wp[0], pts_xy[:, 1] - wp[1])
            min_idx = int(np.argmin(dists))
            dist_closest = float(dists[min_idx])
            # Ưu tiên đi xuyên qua sát waypoint trung gian mà không dừng kẹt trước waypoint
            dist_metric = 0.80 * dist_closest + 0.20 * dist_end
            ref_pose = trajectory[min(min_idx + 1, len(trajectory) - 1)]

        inv_dist_score = 1.0 / (1.0 + dist_metric + 1e-6)
        dx_ref = float(wp[0] - trajectory[0, 0])
        dy_ref = float(wp[1] - trajectory[0, 1])
        dist_from_start = math.hypot(dx_ref, dy_ref)
        if dist_from_start <= 1e-3:
            heading_score = 1.0
        else:
            desired_th = math.atan2(dy_ref, dx_ref)
            # Nếu quỹ đạo gần như xoay tại chỗ (ít tịnh tiến), nhìn trước ~0.8s để xoay dứt khoát;
            # nếu đang dịch chuyển qua waypoint trung gian thì dùng hướng tại điểm tiếp cận gần nhất.
            trans_span = math.hypot(
                float(end_pose[0] - trajectory[0, 0]),
                float(end_pose[1] - trajectory[0, 1]),
            )
            if is_final:
                probe_pose = trajectory[min(5, len(trajectory) - 1)]
            elif trans_span < 0.05:
                probe_pose = trajectory[min(8, len(trajectory) - 1)]
            else:
                probe_pose = ref_pose
            heading_err = abs(float(Differential_Robot.normalize_angle(desired_th - float(probe_pose[2]))))
            heading_score = 1.0 - (heading_err / math.pi)

        score = 0.70 * inv_dist_score + 0.30 * heading_score
        return float(max(0.0, min(1.0, score)))

    def calc_obstacle_cost(
        self,
        trajectory: np.ndarray,
        lidar_scan: Optional[LidarScan],
    ) -> float:
        """
        Tính ClearanceScore trong đoạn [0.0, 1.0] dựa trực tiếp trên các điểm trúng LiDAR
        trong World Frame (QUY ƯỚC: ĐIỂM LỚN HƠN LÀ TỐT HƠN, bão hòa ở khoảng hở 2.0 m).
        - Chỉ xét tia có hit_mask == True.
        - Khi không có tia nào trúng vật cản (scan rỗng), trả về 1.0 (tuyệt đối không trả inf/NaN).
        - Nếu vi phạm bán kính bao robot, trả về 0.0.
        """
        if lidar_scan is None or not bool(np.any(lidar_scan.hit_mask)):
            return 1.0

        min_clear, is_safe = self._evaluate_single_trajectory_clearance(
            trajectory=trajectory,
            lidar_scan=lidar_scan,
            v_cmd=0.0,
            omega_cmd=0.0,
            check_braking=False,
        )
        if not is_safe or min_clear <= 0.0:
            return 0.0
        return float(max(0.0, min(1.0, min_clear / self.clearance_saturation)))

    def calc_speed_cost(
        self,
        v: float,
        dist_to_goal: Optional[float] = None,
    ) -> float:
        """
        Tính SpeedScore trong đoạn [0.0, 1.0] (QUY ƯỚC: ĐIỂM LỚN HƠN LÀ TỐT HƠN).
        Chuẩn hóa theo tốc độ tiến và tự động giảm ưu tiên tốc độ khi robot tiến gần đích cuối
        nhằm tránh vượt lố hoặc dao động quanh điểm phục vụ.
        """
        vf = float(v)
        if vf <= 0.0:
            return 0.0

        if dist_to_goal is not None and float(dist_to_goal) < 0.9:
            d_goal = max(0.0, float(dist_to_goal))
            v_cap = min(self.v_max, max(0.08, 0.85 * math.sqrt(2.0 * self.a_max * d_goal)))
            # Khi gần đích, vận tốc sát mức giảm tốc an toàn được điểm cao hơn vận tốc lao nhanh
            if vf <= v_cap + 1e-6:
                raw = vf / max(v_cap, 1e-6)
            else:
                raw = max(0.0, 1.0 - (vf - v_cap) / max(self.v_max - v_cap, 0.1))
            taper = min(1.0, 0.25 + 0.75 * (d_goal / 0.9))
            return float(max(0.0, min(1.0, raw * taper)))

        return float(max(0.0, min(1.0, vf / self.v_max)))

    # -------------------------------------------------------------------------
    # KIỂM TRA AN TOÀN VECTOR HÓA VỚI ĐIỂM HIT LIDAR & VẬT CẢN ĐỘNG ĐÃ QUAN SÁT
    # -------------------------------------------------------------------------
    def _extract_observed_obstacles(
        self,
        lidar_scan: Optional[LidarScan],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Tách các điểm hit LiDAR (hit_mask == True) trong World Frame thành:
        - static_pts: (Ns, 2)
        - dyn_pts: (Nd, 2)
        - dyn_vels: (Nd, 2) (chỉ dành cho vật cản động đã thực sự bị tia LiDAR quét trúng).
        """
        if lidar_scan is None or not bool(np.any(lidar_scan.hit_mask)):
            empty = np.empty((0, 2), dtype=np.float64)
            return empty, empty, empty

        hit_indices = np.flatnonzero(lidar_scan.hit_mask)
        static_list: list[np.ndarray] = []
        dyn_pts_list: list[np.ndarray] = []
        dyn_vel_list: list[np.ndarray] = []

        for idx in hit_indices:
            i = int(idx)
            ht = lidar_scan.hit_types[i]
            pt = lidar_scan.points_world[i]
            if ht in ("person", "robot"):
                dyn_pts_list.append(pt)
                dyn_vel_list.append(lidar_scan.hit_velocities[i])
            else:
                static_list.append(pt)

        static_pts = np.asarray(static_list, dtype=np.float64) if static_list else np.empty((0, 2), dtype=np.float64)
        dyn_pts = np.asarray(dyn_pts_list, dtype=np.float64) if dyn_pts_list else np.empty((0, 2), dtype=np.float64)
        dyn_vels = np.asarray(dyn_vel_list, dtype=np.float64) if dyn_vel_list else np.empty((0, 2), dtype=np.float64)
        return static_pts, dyn_pts, dyn_vels

    def _evaluate_single_trajectory_clearance(
        self,
        trajectory: np.ndarray,
        lidar_scan: Optional[LidarScan],
        v_cmd: float,
        omega_cmd: float,
        check_braking: bool = True,
    ) -> tuple[float, bool]:
        """Đánh giá khoảng hở nhỏ nhất và tính an toàn cho 1 quỹ đạo đơn lẻ."""
        static_pts, dyn_pts, dyn_vels = self._extract_observed_obstacles(lidar_scan)
        if len(static_pts) == 0 and len(dyn_pts) == 0:
            return self.clearance_saturation, True

        pts_xy = trajectory[1:, :2] if len(trajectory) > 1 else trajectory[:, :2]
        min_dist = float("inf")

        if len(static_pts) > 0:
            diff = pts_xy[:, None, :] - static_pts[None, :, :]
            d_stat = float(np.sqrt(np.min(np.sum(diff * diff, axis=2))))
            min_dist = min(min_dist, d_stat)

        if len(dyn_pts) > 0:
            # Kiểm tra cả vị trí hiện tại của vật cản động (phòng người dừng đột ngột) và vị trí dự báo
            diff0 = pts_xy[:, None, :] - dyn_pts[None, :, :]
            d_dyn0 = float(np.sqrt(np.min(np.sum(diff0 * diff0, axis=2))))
            times = np.arange(1, len(pts_xy) + 1, dtype=np.float64)[:, None, None] * self.dt_pred
            pred_dyn = dyn_pts[None, :, :] + np.minimum(times, 1.5) * dyn_vels[None, :, :]
            diff_p = pts_xy[:, None, :] - pred_dyn
            d_dyn_p = float(np.sqrt(np.min(np.sum(diff_p * diff_p, axis=2))))
            min_dist = min(min_dist, d_dyn0, d_dyn_p)

        clearance = min_dist - self.robot_radius
        req_clear = 0.01 if abs(v_cmd) <= 1e-9 else self.min_moving_clearance
        if clearance < req_clear:
            return max(0.0, clearance), False

        if check_braking and abs(v_cmd) > 1e-9:
            brake_seg = self._generate_braking_segments_batch(
                trajectory[0], np.array([v_cmd]), np.array([omega_cmd])
            )[0]
            all_obs = static_pts if len(dyn_pts) == 0 else (
                dyn_pts if len(static_pts) == 0 else np.vstack((static_pts, dyn_pts))
            )
            b_diff = brake_seg[:, None, :] - all_obs[None, :, :]
            b_min = float(np.sqrt(np.min(np.sum(b_diff * b_diff, axis=2)))) - self.robot_radius
            if b_min < self.min_moving_clearance:
                return max(0.0, min(clearance, b_min)), False

        return clearance, True

    # -------------------------------------------------------------------------
    # 4. HÀM LẬP KẾ HOẠCH CHÍNH PLAN() VECTOR HÓA
    # -------------------------------------------------------------------------
    def plan(
        self,
        pose: np.ndarray | tuple[float, float, float],
        current_v_l: float,
        current_v_r: float,
        waypoint: np.ndarray | tuple[float, float],
        final_goal: Optional[np.ndarray | tuple[float, float]] = None,
        lidar_scan: Optional[LidarScan] = None,
    ) -> DWAResult:
        """
        Chọn cặp vận tốc thân (v, omega) tối ưu và an toàn trong cửa sổ động.
        Trả về đối tượng DWAResult (không bao giờ clipping lệnh sau khi đã chọn).
        """
        p0 = np.asarray(pose, dtype=np.float64).reshape(3)
        wp = np.asarray(waypoint[:2], dtype=np.float64).reshape(2)
        goal = wp if final_goal is None else np.asarray(final_goal[:2], dtype=np.float64).reshape(2)

        dist_to_goal = float(math.hypot(float(goal[0] - p0[0]), float(goal[1] - p0[1])))
        if dist_to_goal <= config.GOAL_TOLERANCE:
            stop_traj = np.repeat(p0[None, :], self.num_steps + 1, axis=0)
            res = DWAResult(
                v=0.0,
                omega=0.0,
                trajectory=stop_traj,
                score=1.0,
                is_safe=True,
                stop_reason="goal_reached",
                goal_score=1.0,
                clearance_score=1.0,
                speed_score=0.0,
            )
            self.last_result = res
            return res

        # 1. Tính vận tốc thân hiện tại và giới hạn tốc độ theo khoảng cách tới đích cuối
        cur_v = 0.5 * (float(current_v_r) + float(current_v_l))
        cur_w = (float(current_v_r) - float(current_v_l)) / self.wheelbase

        v_cap: Optional[float] = None
        if dist_to_goal < 1.2:
            v_cap = min(self.v_max, max(0.08, 0.85 * math.sqrt(2.0 * self.a_max * dist_to_goal)))

        # Khi góc lệch tới waypoint quá lớn (> 70 độ), hạn chế tốc độ tiến để ưu tiên xoay hướng an toàn
        heading_to_wp = math.atan2(float(wp[1] - p0[1]), float(wp[0] - p0[0]))
        heading_err_now = abs(float(Differential_Robot.normalize_angle(heading_to_wp - float(p0[2]))))
        if heading_err_now > math.radians(75.0):
            turn_cap = 0.08 if heading_err_now < math.radians(110.0) else 0.0
            v_cap = turn_cap if v_cap is None else min(v_cap, turn_cap)

        v_low, v_high, w_low, w_high = self.calculate_dynamic_window(
            cur_v, cur_w, dt=self.dt, v_upper_cap=v_cap, allow_reverse=False
        )
        cand_v, cand_w = self._sample_candidates(v_low, v_high, w_low, w_high)

        if len(cand_v) == 0:
            stop_traj = np.repeat(p0[None, :], self.num_steps + 1, axis=0)
            res = DWAResult(
                v=0.0,
                omega=0.0,
                trajectory=stop_traj,
                score=0.0,
                is_safe=False,
                stop_reason="no_wheel_valid_candidate",
            )
            self.last_result = res
            return res

        # 2. Dự đoán quỹ đạo hàng loạt (M, K+1, 3) và đánh giá an toàn với LiDAR
        trajs = self._generate_trajectories_batch(p0, cand_v, cand_w)
        static_pts, dyn_pts, dyn_vels = self._extract_observed_obstacles(lidar_scan)

        m = len(cand_v)
        has_obs = (len(static_pts) > 0) or (len(dyn_pts) > 0)
        if not has_obs:
            min_clearances = np.full(m, self.clearance_saturation, dtype=np.float64)
            safe_mask = np.ones(m, dtype=bool)
        else:
            pts_xy = trajs[:, 1:, :2]  # (M, K, 2)
            min_dists = np.full(m, np.inf, dtype=np.float64)
            moving = np.abs(cand_v) > 1e-9
            violates_obs = np.zeros(m, dtype=bool)

            if len(static_pts) > 0:
                # Khoảng cách từ tư thế gốc p0 và dọc quỹ đạo tới từng điểm tĩnh (Ns,)
                d0_stat = np.hypot(static_pts[:, 0] - float(p0[0]), static_pts[:, 1] - float(p0[1]))
                dx = pts_xy[:, :, None, 0] - static_pts[None, None, :, 0]
                dy = pts_xy[:, :, None, 1] - static_pts[None, None, :, 1]
                dist_sq_stat = dx * dx + dy * dy  # (M, K, Ns)
                step0_dist_stat = np.sqrt(dist_sq_stat[:, 0, :])
                min_per_obs_stat = np.sqrt(np.min(dist_sq_stat, axis=1))  # (M, Ns)
                d_stat = np.min(min_per_obs_stat, axis=1)
                min_dists = np.minimum(min_dists, d_stat)

                # Cho phép robot tách ra xa khỏi vật cản tĩnh vốn đang sát lưng (< min_moving_clearance)
                receding_stat = (step0_dist_stat > d0_stat[None, :] + 1e-4) & (
                    min_per_obs_stat >= d0_stat[None, :] - 1e-5
                )
                req_stat = np.where(
                    moving[:, None],
                    np.where(
                        (d0_stat[None, :] < self.robot_radius + self.min_moving_clearance) & receding_stat,
                        self.robot_radius + 0.008,
                        self.robot_radius + self.min_moving_clearance,
                    ),
                    self.robot_radius + 0.01,
                )
                violates_obs |= np.any(min_per_obs_stat < req_stat, axis=1)

            if len(dyn_pts) > 0:
                d0_dyn = np.hypot(dyn_pts[:, 0] - float(p0[0]), dyn_pts[:, 1] - float(p0[1]))
                near_steps = min(6, pts_xy.shape[1])
                dx0 = pts_xy[:, :near_steps, None, 0] - dyn_pts[None, None, :, 0]
                dy0 = pts_xy[:, :near_steps, None, 1] - dyn_pts[None, None, :, 1]
                dist0_sq_dyn = dx0 * dx0 + dy0 * dy0  # (M, near_steps, Nd)
                step0_dist0_dyn = np.sqrt(dist0_sq_dyn[:, 0, :])
                min_per_dyn0 = np.sqrt(np.min(dist0_sq_dyn, axis=1))  # (M, Nd)

                t_steps = np.minimum(
                    np.arange(1, pts_xy.shape[1] + 1, dtype=np.float64) * self.dt_pred, 1.5
                )[None, :, None]
                pred_x = dyn_pts[None, None, :, 0] + t_steps * dyn_vels[None, None, :, 0]
                pred_y = dyn_pts[None, None, :, 1] + t_steps * dyn_vels[None, None, :, 1]
                dxp = pts_xy[:, :, None, 0] - pred_x
                dyp = pts_xy[:, :, None, 1] - pred_y
                distp_sq_dyn = dxp * dxp + dyp * dyp  # (M, K, Nd)
                step0_distp_dyn = np.sqrt(distp_sq_dyn[:, 0, :])
                min_per_dynp = np.sqrt(np.min(distp_sq_dyn, axis=1))  # (M, Nd)

                min_per_dyn = np.minimum(min_per_dyn0, min_per_dynp)  # (M, Nd)
                min_dists = np.minimum(min_dists, np.min(min_per_dyn, axis=1))

                # Nếu vật cản động đang ở sát phía sau (< min_moving_clearance) và quỹ đạo đi tách ra xa:
                # không khóa cứng chuyển động thoát ra xa của robot!
                receding_dyn = (
                    (step0_dist0_dyn > d0_dyn[None, :] + 1e-4)
                    & (step0_distp_dyn > d0_dyn[None, :] - 1e-3)
                    & (min_per_dyn >= d0_dyn[None, :] - 1e-4)
                )
                req_dyn = np.where(
                    moving[:, None],
                    np.where(
                        (d0_dyn[None, :] < self.robot_radius + self.min_moving_clearance) & receding_dyn,
                        self.robot_radius + 0.008,
                        self.robot_radius + self.min_moving_clearance,
                    ),
                    self.robot_radius + 0.01,
                )
                violates_obs |= np.any(min_per_dyn < req_dyn, axis=1)

            min_clearances = min_dists - self.robot_radius
            safe_mask = ~violates_obs

            # Kiểm tra bổ sung đoạn phanh bảo thủ cho các ứng viên đang dịch chuyển còn sống sót
            moving_safe_idx = np.flatnonzero(safe_mask & moving)
            if len(moving_safe_idx) > 0:
                brake_segs = self._generate_braking_segments_batch(
                    p0, cand_v[moving_safe_idx], cand_w[moving_safe_idx]
                )
                all_obs = static_pts if len(dyn_pts) == 0 else (
                    dyn_pts if len(static_pts) == 0 else np.vstack((static_pts, dyn_pts))
                )
                d0_all = np.hypot(all_obs[:, 0] - float(p0[0]), all_obs[:, 1] - float(p0[1]))
                bdx = brake_segs[:, :, None, 0] - all_obs[None, None, :, 0]
                bdy = brake_segs[:, :, None, 1] - all_obs[None, None, :, 1]
                b_dist_sq = bdx * bdx + bdy * bdy  # (Ms, B, N_all)
                b_step0_dist = np.sqrt(b_dist_sq[:, 0, :])
                b_min_per_obs = np.sqrt(np.min(b_dist_sq, axis=1))   # (Ms, N_all)
                b_receding = (b_step0_dist > d0_all[None, :] + 1e-4) & (
                    b_min_per_obs >= d0_all[None, :] - 1e-4
                )
                b_req = np.where(
                    (d0_all[None, :] < self.robot_radius + self.min_moving_clearance) & b_receding,
                    self.robot_radius + 0.008,
                    self.robot_radius + self.min_moving_clearance,
                )
                b_unsafe = np.any(b_min_per_obs < b_req, axis=1)

                # Cộng thêm kiểm tra khoảng dừng lý thuyết d_stop với vật cản nằm ngay hướng tiến trước mũi
                d_stops = np.array(
                    [
                        self.compute_braking_distance(float(v_val), noise_enabled=bool(lidar_scan and config.LIDAR_NOISE_ENABLED))
                        for v_val in cand_v[moving_safe_idx]
                    ],
                    dtype=np.float64,
                )
                rel_obs = all_obs - p0[:2][None, :]
                forward_dir = np.array([math.cos(float(p0[2])), math.sin(float(p0[2]))], dtype=np.float64)
                lateral_dir = np.array([-forward_dir[1], forward_dir[0]], dtype=np.float64)
                lon_proj = rel_obs @ forward_dir
                lat_proj = np.abs(rel_obs @ lateral_dir)
                in_front_corridor = (lon_proj > 0.0) & (lat_proj < self.robot_radius + 0.06)
                front_clear = (
                    float(np.min(lon_proj[in_front_corridor]) - self.robot_radius)
                    if bool(np.any(in_front_corridor))
                    else float("inf")
                )

                for local_k, global_idx in enumerate(moving_safe_idx):
                    if bool(b_unsafe[local_k]):
                        safe_mask[global_idx] = False
                    elif cand_v[global_idx] > 0.05 and abs(cand_w[global_idx]) < 0.25 and front_clear < d_stops[local_k] - 0.04:
                        safe_mask[global_idx] = False

        safe_indices = np.flatnonzero(safe_mask)
        if len(safe_indices) == 0:
            stop_traj = np.repeat(p0[None, :], self.num_steps + 1, axis=0)
            res = DWAResult(
                v=0.0,
                omega=0.0,
                trajectory=stop_traj,
                score=0.0,
                is_safe=False,
                stop_reason="no_safe_trajectory",
            )
            self.last_result = res
            return res

        # 3. Chấm điểm vector hóa trên các ứng viên an toàn (khớp 100% công thức 3 hàm điểm)
        s_trajs = trajs[safe_indices]       # (Ms, K+1, 3)
        s_v = cand_v[safe_indices]          # (Ms,)
        s_w = cand_w[safe_indices]          # (Ms,)
        ms = len(safe_indices)

        is_final = float(math.hypot(float(wp[0] - goal[0]), float(wp[1] - goal[1]))) <= 0.20
        end_poses = s_trajs[:, -1, :]       # (Ms, 3)
        dist_end = np.hypot(float(wp[0]) - end_poses[:, 0], float(wp[1]) - end_poses[:, 1])

        if is_final:
            dist_metric = dist_end
            probe_th = s_trajs[:, min(5, s_trajs.shape[1] - 1), 2]
        else:
            pts_sub = s_trajs[:, 1:, :2] if s_trajs.shape[1] > 1 else s_trajs[:, :, :2]
            dists_sub = np.hypot(pts_sub[:, :, 0] - float(wp[0]), pts_sub[:, :, 1] - float(wp[1]))
            min_idx = np.argmin(dists_sub, axis=1)
            row_idx = np.arange(ms)
            dist_closest = dists_sub[row_idx, min_idx]
            dist_metric = 0.80 * dist_closest + 0.20 * dist_end

            trans_span = np.hypot(end_poses[:, 0] - float(p0[0]), end_poses[:, 1] - float(p0[1]))
            ref_idx = np.minimum(min_idx + 1, s_trajs.shape[1] - 1)
            rot_idx = min(8, s_trajs.shape[1] - 1)
            probe_th = np.where(trans_span < 0.05, s_trajs[:, rot_idx, 2], s_trajs[row_idx, ref_idx, 2])

        inv_dist_score = 1.0 / (1.0 + dist_metric + 1e-6)
        dx_ref = float(wp[0] - p0[0])
        dy_ref = float(wp[1] - p0[1])
        if math.hypot(dx_ref, dy_ref) <= 1e-3:
            heading_score = np.ones(ms, dtype=np.float64)
        else:
            desired_th = math.atan2(dy_ref, dx_ref)
            heading_err = np.abs(Differential_Robot.normalize_angle(desired_th - probe_th))
            heading_score = 1.0 - (heading_err / math.pi)

        g_scores = np.clip(0.70 * inv_dist_score + 0.30 * heading_score, 0.0, 1.0)

        if not has_obs:
            c_scores = np.ones(ms, dtype=np.float64)
        else:
            c_scores = np.clip(min_clearances[safe_indices] / self.clearance_saturation, 0.0, 1.0)

        if dist_to_goal < 0.9:
            d_goal = max(0.0, dist_to_goal)
            v_cap_s = min(self.v_max, max(0.08, 0.85 * math.sqrt(2.0 * self.a_max * d_goal)))
            raw_s = np.where(
                s_v <= 0.0,
                0.0,
                np.where(
                    s_v <= v_cap_s + 1e-6,
                    s_v / max(v_cap_s, 1e-6),
                    np.maximum(0.0, 1.0 - (s_v - v_cap_s) / max(self.v_max - v_cap_s, 0.1)),
                ),
            )
            taper = min(1.0, 0.25 + 0.75 * (d_goal / 0.9))
            s_scores = np.clip(raw_s * taper, 0.0, 1.0)
        else:
            s_scores = np.where(s_v <= 0.0, 0.0, np.clip(s_v / self.v_max, 0.0, 1.0))

        totals = (
            self.weight_goal * g_scores
            + self.weight_clearance * c_scores
            + self.weight_speed * s_scores
        )
        abs_ws = np.abs(s_w)

        best_local = 0
        best_score = float(totals[0])
        best_clear_s = float(c_scores[0])
        best_abs_w = float(abs_ws[0])

        for k in range(1, ms):
            tot_k = float(totals[k])
            clr_k = float(c_scores[k])
            abw_k = float(abs_ws[k])
            is_better = False
            if tot_k > best_score + 1e-9:
                is_better = True
            elif abs(tot_k - best_score) <= 1e-9:
                if clr_k > best_clear_s + 1e-9:
                    is_better = True
                elif abs(clr_k - best_clear_s) <= 1e-9 and abw_k < best_abs_w - 1e-9:
                    is_better = True
            if is_better:
                best_local = k
                best_score = tot_k
                best_clear_s = clr_k
                best_abs_w = abw_k

        best_idx = int(safe_indices[best_local])
        best_goal_s = float(g_scores[best_local])
        best_speed_s = float(s_scores[best_local])

        chosen_v = float(cand_v[best_idx])
        chosen_w = float(cand_w[best_idx])
        res = DWAResult(
            v=chosen_v,
            omega=chosen_w,
            trajectory=trajs[best_idx].copy(),
            score=best_score,
            is_safe=True,
            stop_reason="",
            goal_score=best_goal_s,
            clearance_score=best_clear_s,
            speed_score=best_speed_s,
        )
        self.last_result = res
        return res
