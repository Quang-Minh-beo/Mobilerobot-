"""
Mô hình động học và trạng thái của Robot vi sai hai bánh (Differential Drive Robot).

Công thức toán học áp dụng:
- Động học thuận (Forward Kinematics):
    v = (v_r + v_l) / 2
    omega = (v_r - v_l) / L
- Động học nghịch (Inverse Kinematics):
    v_l = v - (L * omega) / 2
    v_r = v + (L * omega) / 2
- Tích phân Euler rời rạc với bước thời gian dt:
    x' = x + v * cos(theta) * dt
    y' = y + v * sin(theta) * dt
    theta' = normalize_angle(theta + omega * dt)
- Chuẩn hóa góc về [-pi, pi):
    theta_norm = (theta + pi) mod (2 * pi) - pi
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Optional

import numpy as np

import config
from src.models import MotionProposal, PlannerType, RobotMode, RobotStatus


class Differential_Robot:
    """
    Lớp biểu diễn một robot tự hành vi sai hai bánh phục vụ nhà hàng.

    Lưu ý kiến trúc:
    - predict_pose() là hàm thuần không làm thay đổi trạng thái của robot.
    - update_pose() chỉ được gọi bởi Simulation sau khi chuyển động đã vượt qua kiểm tra an toàn.
    - update_graphics() chỉ cập nhật các Matplotlib artists, không tự thay đổi pose.
    """

    def __init__(
        self,
        robot_id: str,
        parking_pose: np.ndarray | tuple[float, float, float] | list[float],
        color: str = "#1f77b4",
        planner_type: PlannerType = PlannerType.ASTAR_DWA,
        length: float = config.ROBOT_LENGTH,
        width: float = config.ROBOT_WIDTH,
        wheelbase: float = config.WHEELBASE_L,
        bounding_radius: float = config.ROBOT_BOUNDING_RADIUS,
    ) -> None:
        self.robot_id: str = str(robot_id)
        self.length: float = float(length)
        self.width: float = float(width)
        self.wheelbase: float = float(wheelbase)
        self.bounding_radius: float = float(bounding_radius)
        self.color: str = color

        # Tư thế đỗ cố định trong nhà bếp và tư thế hiện tại [x, y, theta]
        p0 = np.asarray(parking_pose, dtype=np.float64).reshape(3).copy()
        p0[2] = self.normalize_angle(float(p0[2]))
        self.parking_pose: np.ndarray = p0
        self.pose: np.ndarray = p0.copy()

        # Vận tốc dài tại vành bánh trái và bánh phải (m/s)
        self.v_l: float = 0.0
        self.v_r: float = 0.0

        # Chế độ, trạng thái nhiệm vụ và bộ lập kế hoạch
        self.mode: RobotMode = RobotMode.AUTO
        self.status: RobotStatus = RobotStatus.IDLE
        self.resume_status: Optional[RobotStatus] = None
        self.planner_type: PlannerType = planner_type

        # Liên kết nhiệm vụ và dữ liệu đường đi/quỹ đạo riêng
        self.current_order_id: Optional[str] = None
        self.target_table_id: Optional[str] = None
        self.goal_xy: Optional[np.ndarray] = None
        self.global_path: Optional[np.ndarray] = None
        self.serving_elapsed: float = 0.0

        # Lịch sử quỹ đạo thực tế có giới hạn cứng 3.000 điểm/robot để chống phình bộ nhớ
        self.trajectory: deque[np.ndarray] = deque(maxlen=config.MAX_TRAJECTORY_POINTS)
        self.trajectory.append(self.pose[:2].copy())

        # Lệnh vận tốc mục tiêu ở chế độ Manual (v_target, omega_target)
        self.manual_target_cmd: tuple[float, float] = (0.0, 0.0)

    # -------------------------------------------------------------------------
    # CÁC PHƯƠNG THỨC ĐỘNG HỌC BẮT BUỘC
    # -------------------------------------------------------------------------
    @staticmethod
    def normalize_angle(theta: float | np.ndarray) -> float | np.ndarray:
        """
        Chuẩn hóa góc về miền nửa mở [-pi, pi) theo công thức:
            theta_norm = (theta + pi) mod (2 * pi) - pi
        Hỗ trợ cả số thực đơn lẻ (float) và mảng NumPy (vector hóa cho DWA).
        """
        two_pi = 2.0 * math.pi
        if isinstance(theta, np.ndarray):
            return np.mod(theta + math.pi, two_pi) - math.pi
        return float((float(theta) + math.pi) % two_pi - math.pi)

    def forward_kinematics(self, v_l: float, v_r: float) -> tuple[float, float]:
        """
        Động học thuận: chuyển vận tốc dài tại vành hai bánh (v_l, v_r)
        sang vận tốc dài thân v (m/s) và vận tốc góc thân omega (rad/s).
            v = (v_r + v_l) / 2
            omega = (v_r - v_l) / L
        """
        v = 0.5 * (float(v_r) + float(v_l))
        omega = (float(v_r) - float(v_l)) / self.wheelbase
        return v, omega

    def inverse_kinematics(self, v: float, omega: float) -> tuple[float, float]:
        """
        Động học nghịch: chuyển lệnh vận tốc thân (v, omega) sang
        vận tốc dài tại vành bánh trái v_l và bánh phải v_r (m/s).
            v_l = v - (L * omega) / 2
            v_r = v + (L * omega) / 2
        """
        half_diff = 0.5 * self.wheelbase * float(omega)
        v_l = float(v) - half_diff
        v_r = float(v) + half_diff
        return v_l, v_r

    def predict_pose(
        self,
        v_l: float,
        v_r: float,
        dt: float = config.DT,
        start_pose: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Dự đoán tư thế kế tiếp sau bước thời gian dt bằng tích phân Euler tường minh:
            x' = x + v * cos(theta) * dt
            y' = y + v * sin(theta) * dt
            theta' = normalize_angle(theta + omega * dt)

        Hàm thuần (pure function): tuyệt đối KHÔNG thay đổi self.pose, self.v_l hay self.v_r.
        """
        base = self.pose if start_pose is None else np.asarray(start_pose, dtype=np.float64).reshape(3)
        x, y, theta = float(base[0]), float(base[1]), float(base[2])
        v, omega = self.forward_kinematics(v_l, v_r)

        next_x = x + v * math.cos(theta) * float(dt)
        next_y = y + v * math.sin(theta) * float(dt)
        next_theta = float(self.normalize_angle(theta + omega * float(dt)))
        return np.array([next_x, next_y, next_theta], dtype=np.float64)

    def update_pose(self, v_l: float, v_r: float, dt: float = config.DT) -> np.ndarray:
        """
        Cam kết cập nhật tư thế chính thức của robot sau khi chuyển động đã được chấp nhận.
        Ghi nhận vận tốc bánh hiện hành và lưu vết vào lịch sử quỹ đạo thực tế.
        """
        new_pose = self.predict_pose(v_l, v_r, dt)
        self.pose = new_pose
        self.v_l = float(v_l)
        self.v_r = float(v_r)

        # Chỉ nối thêm điểm quỹ đạo khi robot thực sự dịch chuyển đáng kể hoặc danh sách đang rỗng
        if len(self.trajectory) == 0 or float(np.hypot(new_pose[0] - self.trajectory[-1][0], new_pose[1] - self.trajectory[-1][1])) > 1e-5:
            self.trajectory.append(new_pose[:2].copy())
        return self.pose.copy()

    def get_robot_corners(self, pose: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Tính tọa độ 4 góc hình chữ nhật thân robot (0.6 x 0.45 m) trong hệ tọa độ World
        theo thứ tự ngược chiều kim đồng hồ (CCW) bằng ma trận xoay 2D R(theta).
        Trả về mảng NumPy shape (4, 2).
        """
        p = self.pose if pose is None else np.asarray(pose, dtype=np.float64).reshape(3)
        x, y, theta = float(p[0]), float(p[1]), float(p[2])
        hl = 0.5 * self.length
        hw = 0.5 * self.width

        # Bốn đỉnh cục bộ trong Robot Frame: sau-trái, trước-trái, trước-phải, sau-phải (hoặc CCW chuẩn)
        local_corners = np.array(
            [
                [-hl, -hw],
                [+hl, -hw],
                [+hl, +hw],
                [-hl, +hw],
            ],
            dtype=np.float64,
        )
        c = math.cos(theta)
        s = math.sin(theta)
        rot_t = np.array([[c, s], [-s, c]], dtype=np.float64)  # R(theta)^T cho nhân hàng vector
        world_corners = local_corners @ rot_t + np.array([x, y], dtype=np.float64)
        return world_corners

    def update_graphics(self, artists: dict[str, Any]) -> None:
        """
        Chỉ cập nhật tọa độ các Matplotlib artists sẵn có của robot (đa giác thân, vạch hướng, nhãn).
        Tuyệt đối không thực hiện bất kỳ phép cập nhật động học hay thay đổi trạng thái nào.
        """
        if not artists:
            return
        corners = self.get_robot_corners()
        body_patch = artists.get("body")
        if body_patch is not None:
            body_patch.set_xy(corners)

        heading_line = artists.get("heading")
        if heading_line is not None:
            x, y, theta = float(self.pose[0]), float(self.pose[1]), float(self.pose[2])
            hx = x + 0.5 * self.length * math.cos(theta)
            hy = y + 0.5 * self.length * math.sin(theta)
            heading_line.set_data([x, hx], [y, hy])

        label_text = artists.get("label")
        if label_text is not None:
            label_text.set_position((float(self.pose[0]), float(self.pose[1]) + self.bounding_radius + 0.18))

        traj_line = artists.get("trajectory")
        if traj_line is not None:
            if len(self.trajectory) > 0:
                pts = np.asarray(self.trajectory, dtype=np.float64)
                traj_line.set_data(pts[:, 0], pts[:, 1])
            else:
                traj_line.set_data([], [])

    def stop(self) -> None:
        """
        Dừng khẩn cấp robot: đặt ngay vận tốc hai bánh và lệnh Manual về 0.0.
        (Ngoại lệ đã ghi nhận của giới hạn gia tốc trong mô hình không quán tính).
        """
        self.v_l = 0.0
        self.v_r = 0.0
        self.manual_target_cmd = (0.0, 0.0)

    def reset(self) -> None:
        """Đưa robot về đúng bãi đỗ nhà bếp, xóa đường đi/quỹ đạo và khôi phục trạng thái IDLE."""
        self.stop()
        self.pose = self.parking_pose.copy()
        self.mode = RobotMode.AUTO
        self.status = RobotStatus.IDLE
        self.resume_status = None
        self.current_order_id = None
        self.target_table_id = None
        self.goal_xy = None
        self.global_path = None
        self.serving_elapsed = 0.0
        self.trajectory.clear()
        self.trajectory.append(self.pose[:2].copy())

    # -------------------------------------------------------------------------
    # CÁC PHƯƠNG THỨC TIỆN ÍCH CHO MANUAL CONTROL & MOTION PROPOSAL
    # -------------------------------------------------------------------------
    @property
    def current_velocity(self) -> tuple[float, float]:
        """Trả về vận tốc thân hiện tại (v, omega) suy từ (v_l, v_r)."""
        return self.forward_kinematics(self.v_l, self.v_r)

    def is_wheels_within_limits(self, v_l: float, v_r: float, tol: float = 1e-9) -> bool:
        """Kiểm tra cặp vận tốc vành bánh có nằm trong giới hạn vật lý 0.85 m/s hay không."""
        limit = config.WHEEL_V_MAX + tol
        return abs(float(v_l)) <= limit and abs(float(v_r)) <= limit

    def set_manual_command(self, target_v: float, target_omega: float) -> None:
        """Thiết lập lệnh vận tốc mục tiêu cho chế độ Manual (nằm trong biên cho phép)."""
        clamped_v = max(config.V_MIN, min(config.V_MAX, float(target_v)))
        clamped_w = max(-config.OMEGA_MAX, min(config.OMEGA_MAX, float(target_omega)))
        self.manual_target_cmd = (clamped_v, clamped_w)

    def compute_manual_wheel_velocities(self, dt: float = config.DT) -> tuple[float, float]:
        """
        Tính vận tốc hai bánh cho một bước Manual tuân thủ giới hạn gia tốc dài/góc,
        giới hạn vành bánh và dừng ngay lập tức khi lệnh mục tiêu là (0, 0).
        """
        target_v, target_w = self.manual_target_cmd
        if abs(target_v) < 1e-9 and abs(target_w) < 1e-9:
            return 0.0, 0.0

        cur_v, cur_w = self.current_velocity
        max_dv = config.A_MAX * float(dt)
        max_dw = config.ALPHA_MAX * float(dt)

        next_v = cur_v + max(-max_dv, min(max_dv, target_v - cur_v))
        next_w = cur_w + max(-max_dw, min(max_dw, target_w - cur_w))

        next_v = max(config.V_MIN, min(config.V_MAX, next_v))
        next_w = max(-config.OMEGA_MAX, min(config.OMEGA_MAX, next_w))

        v_l, v_r = self.inverse_kinematics(next_v, next_w)
        # Bảo đảm không vượt giới hạn vành bánh 0.85 m/s ở Manual Mode
        peak = max(abs(v_l), abs(v_r))
        if peak > config.WHEEL_V_MAX:
            scale = config.WHEEL_V_MAX / peak
            v_l *= scale
            v_r *= scale
        return v_l, v_r

    def build_motion_proposal(
        self,
        v_l: float,
        v_r: float,
        dt: float = config.DT,
        substeps: int = 5,
    ) -> MotionProposal:
        """
        Đóng gói đề xuất chuyển động trong 1 tick kèm chuỗi điểm nội suy mịn
        để CollisionChecker kiểm tra va chạm suốt bước chuyển động (swept motion).
        """
        steps = max(1, int(substeps))
        sub_dt = float(dt) / steps
        traj = np.zeros((steps + 1, 3), dtype=np.float64)
        traj[0] = self.pose.copy()
        cur = self.pose.copy()
        for k in range(1, steps + 1):
            cur = self.predict_pose(v_l, v_r, sub_dt, start_pose=cur)
            traj[k] = cur
        is_stop = abs(float(v_l)) < 1e-9 and abs(float(v_r)) < 1e-9
        return MotionProposal(
            robot_id=self.robot_id,
            v_l=float(v_l),
            v_r=float(v_r),
            current_pose=self.pose.copy(),
            predicted_pose=traj[-1].copy(),
            tick_trajectory=traj,
            is_stop=is_stop,
        )
