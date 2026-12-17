"""
Bộ điều khiển điều hướng tích hợp (NavigationController) cho từng robot.

Chức năng cốt lõi:
1. Lập đường toàn cục bằng A* hoặc Dijkstra tùy thuộc robot.planner_type (A* + DWA / Dijkstra + DWA).
2. Bám chuỗi waypoint có bảo toàn góc cua: không bỏ qua waypoint khi đoạn hướng tới waypoint kế tiếp
   chưa thông thoáng trên cả lưới tĩnh và dữ liệu quét LiDAR.
3. Gọi DWA_Planner chọn vận tốc (v, omega) -> đổi sang (v_l, v_r) bằng Inverse Kinematics
   (không cắt xén hậu kiểm) và giảm tốc dừng chính xác trong ngưỡng <= 0.15 m tại đích cuối.
4. Phát hiện không tiến triển theo thời gian mô phỏng:
   - Không tiến triển 3.0 s -> thử replan với mặt nạ động tạm (cooldown 2.0 s, không sửa lưới tĩnh,
     không chặn ô xuất phát của chính robot).
   - Chu trình Self-Escape: thử XOAY TẠI CHỖ an toàn trước khi LÙI AN TOÀN có điều kiện
     (lùi tối đa 0.4 m, tốc độ <= 0.15 m/s, bắt buộc có scan mới và kiểm tra va chạm phía sau).
   - Không phục hồi được sau 15.0 s -> chuyển trạng thái RobotStatus.BLOCKED, dừng an toàn và giữ đơn.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

import config
from src.collision import CollisionChecker
from src.models import DWAResult, LidarScan, MotionProposal, PlannerStats, PlannerType, RobotStatus
from src.occupancy_grid import OccupancyGrid
from src.planners.astar import AStarPlanner
from src.planners.dijkstra import DijkstraPlanner
from src.planners.dwa import DWA_Planner
from src.obstacle import point_to_segment_distance
from src.robot import Differential_Robot


class NavigationController:
    """Bộ điều khiển điều hướng độc lập gắn riêng cho từng robot trong đội."""

    def __init__(
        self,
        robot_id: str,
        grid: OccupancyGrid,
        astar_planner: Optional[AStarPlanner] = None,
        dijkstra_planner: Optional[DijkstraPlanner] = None,
        dwa_planner: Optional[DWA_Planner] = None,
    ) -> None:
        self.robot_id: str = str(robot_id)
        self.grid: OccupancyGrid = grid
        self.astar: AStarPlanner = astar_planner if astar_planner is not None else AStarPlanner(grid)
        self.dijkstra: DijkstraPlanner = (
            dijkstra_planner if dijkstra_planner is not None else DijkstraPlanner(grid)
        )
        self.dwa: DWA_Planner = dwa_planner if dwa_planner is not None else DWA_Planner()

        self.goal_xy: Optional[np.ndarray] = None
        self.global_path: Optional[np.ndarray] = None
        self.waypoint_index: int = 0
        self.corner_indices: set[int] = set()
        self.is_goal_reached: bool = False

        # Trạng thái giám sát tiến triển, replanning và Self-Escape (tính bằng thời gian mô phỏng)
        self.best_remaining_dist: float = float("inf")
        self.stuck_origin_xy: Optional[np.ndarray] = None
        self.no_progress_timer: float = 0.0
        self.total_stuck_timer: float = 0.0
        self.last_replan_sim_time: float = -1e9
        self.consecutive_stuck_replans: int = 0

        # Máy trạng thái phục hồi: "NONE" | "ROTATE" | "REVERSE"
        self.escape_phase: str = "NONE"
        self.escape_rotate_dir: float = 1.0
        self.escape_rotate_elapsed: float = 0.0
        self.escape_reverse_dist: float = 0.0
        self.escape_reverse_Trigger_scan_ts: float = -1.0

        # Thống kê cho GUI và báo cáo kiểm thử
        self.replan_count: int = 0
        self.escape_count: int = 0
        self.stop_count: int = 0
        self.last_planner_stats: Optional[PlannerStats] = None
        self.last_dwa_result: Optional[DWAResult] = None

    # -------------------------------------------------------------------------
    # CÁC PHƯƠNG THỨC CÔNG KHAI BẮT BUỘC
    # -------------------------------------------------------------------------
    def reset(self) -> None:
        """Xóa mục tiêu, đường đi toàn cục và đặt lại toàn bộ bộ đếm kẹt/Self-Escape."""
        self.goal_xy = None
        self.global_path = None
        self.waypoint_index = 0
        self.corner_indices.clear()
        self.is_goal_reached = False
        self.best_remaining_dist = float("inf")
        self.stuck_origin_xy = None
        self.no_progress_timer = 0.0
        self.total_stuck_timer = 0.0
        self.last_replan_sim_time = -1e9
        self.consecutive_stuck_replans = 0
        self.escape_phase = "NONE"
        self.escape_rotate_elapsed = 0.0
        self.escape_reverse_dist = 0.0
        self.escape_reverse_Trigger_scan_ts = -1.0
        self.last_dwa_result = None

    def set_goal(
        self,
        goal_xy: np.ndarray | tuple[float, float],
        robot: Optional[Differential_Robot] = None,
    ) -> Optional[np.ndarray]:
        """Thiết lập đích đến mới và lập đường đi toàn cục ban đầu nếu truyền kèm robot."""
        self.goal_xy = np.asarray(goal_xy[:2], dtype=np.float64).reshape(2).copy()
        self.global_path = None
        self.waypoint_index = 0
        self.corner_indices.clear()
        self.is_goal_reached = False
        self.best_remaining_dist = float("inf")
        self.stuck_origin_xy = None if robot is None else robot.pose[:2].copy()
        self.no_progress_timer = 0.0
        self.total_stuck_timer = 0.0
        self.consecutive_stuck_replans = 0
        self.escape_phase = "NONE"
        self.escape_rotate_elapsed = 0.0
        self.escape_reverse_dist = 0.0

        if robot is not None:
            robot.goal_xy = self.goal_xy.copy()
            return self.plan_global_path(robot)
        return None

    def plan_global_path(
        self,
        robot: Differential_Robot,
        temp_blocked: Optional[set[tuple[int, int]]] = None,
    ) -> Optional[np.ndarray]:
        """
        Gọi AStarPlanner hoặc DijkstraPlanner theo robot.planner_type để sinh global_path (N, 2).
        Rút gọn các điểm thẳng hàng thuần túy trên lưới nhưng GIỮ NGUYÊN 100% các đỉnh góc cua.
        """
        if self.goal_xy is None:
            if robot.goal_xy is not None:
                self.goal_xy = robot.goal_xy.copy()
            else:
                return None

        start_xy = robot.pose[:2]
        if robot.planner_type == PlannerType.DIJKSTRA_DWA:
            raw_path = self.dijkstra.plan(start_xy, self.goal_xy, temp_blocked=temp_blocked)
            self.last_planner_stats = self.dijkstra.last_stats
        else:
            raw_path = self.astar.plan(start_xy, self.goal_xy, temp_blocked=temp_blocked)
            self.last_planner_stats = self.astar.last_stats

        if raw_path is None or len(raw_path) == 0:
            # Nếu thất bại chỉ do mặt nạ động tạm thời bít kín lối hoặc đè lên đích:
            # giữ nguyên đường đi tĩnh hiện có (hoặc lập lại trên lưới tĩnh) để không mất hướng!
            if temp_blocked:
                if self.global_path is not None and len(self.global_path) > 0:
                    return self.global_path
                if robot.planner_type == PlannerType.DIJKSTRA_DWA:
                    raw_path = self.dijkstra.plan(start_xy, self.goal_xy, temp_blocked=None)
                    self.last_planner_stats = self.dijkstra.last_stats
                else:
                    raw_path = self.astar.plan(start_xy, self.goal_xy, temp_blocked=None)
                    self.last_planner_stats = self.astar.last_stats

            if raw_path is None or len(raw_path) == 0:
                self.global_path = None
                robot.global_path = None
                return None

        simplified, corners = self._simplify_collinear_preserving_corners(raw_path)
        self.global_path = simplified
        self.corner_indices = corners
        self.waypoint_index = 1 if len(simplified) > 1 else 0
        robot.global_path = simplified.copy()

        rem = self._compute_remaining_path_distance(robot.pose[:2])
        self.best_remaining_dist = rem
        if self.stuck_origin_xy is None:
            self.stuck_origin_xy = robot.pose[:2].copy()
        return simplified

    def apply_precomputed_plan(
        self,
        goal_xy: np.ndarray | tuple[float, float],
        raw_path: np.ndarray,
        stats: PlannerStats,
        robot: Differential_Robot,
    ) -> np.ndarray:
        """
        Nhận trực tiếp đường đi đã được Scheduler tính sẵn khi phân công nhiệm vụ
        để tránh phải chạy lặp lại A*/Dijkstra lần thứ hai trong cùng một tick.
        """
        self.goal_xy = np.asarray(goal_xy[:2], dtype=np.float64).reshape(2).copy()
        simplified, corners = self._simplify_collinear_preserving_corners(raw_path)
        self.global_path = simplified
        self.corner_indices = corners
        self.waypoint_index = 1 if len(simplified) > 1 else 0
        self.is_goal_reached = False
        self.no_progress_timer = 0.0
        self.total_stuck_timer = 0.0
        self.consecutive_stuck_replans = 0
        self.escape_phase = "NONE"
        self.escape_rotate_elapsed = 0.0
        self.escape_reverse_dist = 0.0
        self.last_planner_stats = stats

        robot.goal_xy = self.goal_xy.copy()
        robot.global_path = simplified.copy()

        rem = self._compute_remaining_path_distance(robot.pose[:2])
        self.best_remaining_dist = rem
        self.stuck_origin_xy = robot.pose[:2].copy()
        return simplified

    def step(
        self,
        robot: Differential_Robot,
        lidar_scan: Optional[LidarScan],
        sim_time: float,
        dt: float = config.DT,
        checker: Optional[CollisionChecker] = None,
    ) -> MotionProposal:
        """
        Thực thi một chu kỳ điều khiển Auto cho robot:
        - Kiểm tra tới đích (<= 0.15 m).
        - Cập nhật tiến triển, kích hoạt replan / Self-Escape / BLOCKED nếu bị kẹt.
        - Chọn waypoint mục tiêu (giữ chặt góc cua) và gọi DWA_Planner.
        """
        step_dt = float(dt)
        if robot.status == RobotStatus.BLOCKED or self.goal_xy is None:
            return robot.build_motion_proposal(0.0, 0.0, dt=step_dt)

        dist_goal = float(math.hypot(float(self.goal_xy[0] - robot.pose[0]), float(self.goal_xy[1] - robot.pose[1])))
        if dist_goal <= config.GOAL_TOLERANCE:
            self.is_goal_reached = True
            self.escape_phase = "NONE"
            self.no_progress_timer = 0.0
            self.total_stuck_timer = 0.0
            stop_traj = np.repeat(robot.pose[None, :], self.dwa.num_steps + 1, axis=0)
            self.last_dwa_result = DWAResult(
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
            return robot.build_motion_proposal(0.0, 0.0, dt=step_dt)

        # Nếu chưa có global_path (ví dụ đích tạm bị bít lúc đầu), thử lập đường theo chu kỳ cooldown
        if self.global_path is None:
            if (float(sim_time) - self.last_replan_sim_time) >= config.REPLAN_COOLDOWN - 1e-9:
                self.last_replan_sim_time = float(sim_time)
                temp_mask = self._build_dynamic_temp_mask(robot, lidar_scan)
                self.plan_global_path(robot, temp_blocked=temp_mask)

        # Cập nhật đồng hồ giám sát tiến triển dọc đường đi
        self._update_progress_timers(robot, step_dt)

        # Nếu quá 15.0 s không thể giải tỏa kẹt -> chuyển sang trạng thái dừng an toàn BLOCKED
        if self.total_stuck_timer >= config.BLOCKED_TIMEOUT - 1e-9:
            self._enter_blocked(robot)
            return robot.build_motion_proposal(0.0, 0.0, dt=step_dt)

        # Nếu đang trong pha Self-Escape hoặc đã quá 3.0 s không tiến triển -> gọi recover()
        if self.escape_phase != "NONE" or self.no_progress_timer >= config.STUCK_REPLAN_TIME - 1e-9:
            recovery_prop = self.recover(
                robot=robot,
                lidar_scan=lidar_scan,
                sim_time=float(sim_time),
                dt=step_dt,
                checker=checker,
            )
            if recovery_prop is not None:
                return recovery_prop

        if self.global_path is None:
            self.stop_count += 1
            return robot.build_motion_proposal(0.0, 0.0, dt=step_dt)

        # Cập nhật chỉ số waypoint hiện hành (không bỏ qua góc cua khi đoạn kế tiếp chưa an toàn)
        self._advance_waypoints_safely(robot.pose[:2], lidar_scan)
        target_wp = self._select_local_target_waypoint(robot.pose[:2], lidar_scan)

        dwa_res = self.dwa.plan(
            pose=robot.pose,
            current_v_l=robot.v_l,
            current_v_r=robot.v_r,
            waypoint=target_wp,
            final_goal=self.goal_xy,
            lidar_scan=lidar_scan,
        )
        self.last_dwa_result = dwa_res

        if not dwa_res.is_safe:
            self.stop_count += 1
            return robot.build_motion_proposal(0.0, 0.0, dt=step_dt)

        # Chuyển (v, omega) sang (v_l, v_r) bằng động học nghịch, KHÔNG clipping hậu kiểm
        v_l, v_r = robot.inverse_kinematics(dwa_res.v, dwa_res.omega)
        return robot.build_motion_proposal(v_l, v_r, dt=step_dt)

    def recover(
        self,
        robot: Differential_Robot,
        lidar_scan: Optional[LidarScan],
        sim_time: float,
        dt: float = config.DT,
        checker: Optional[CollisionChecker] = None,
    ) -> Optional[MotionProposal]:
        """
        Chu trình phục hồi nhiều tầng khi không tiến triển >= 3.0 s:
        1. Replan với bản đồ chặn động tạm thời (tuân thủ cooldown 2.0 s, không chặn ô xuất phát).
        2. Thử XOAY TẠI CHỖ an toàn hướng về phía khoảng hở lớn hơn / waypoint mới trước khi lùi.
        3. Chỉ LÙI AN TOÀN khi xoay không giải tỏa được, có scan mới, vùng sau trống, tốc độ
           lùi <= 0.15 m/s và tổng quãng đường lùi <= 0.4 m.
        """
        step_dt = float(dt)

        # Bước 1: Thử replan nếu đã hết thời gian cooldown 2.0 s
        if self.escape_phase == "NONE" and (sim_time - self.last_replan_sim_time) >= config.REPLAN_COOLDOWN - 1e-9:
            self.last_replan_sim_time = sim_time
            temp_mask = self._build_dynamic_temp_mask(robot, lidar_scan)
            new_path = self.plan_global_path(robot, temp_blocked=temp_mask)
            self.replan_count += 1
            self.consecutive_stuck_replans += 1
            if new_path is not None and len(new_path) > 1:
                # Kiểm tra thử DWA trên tuyến mới; ở lần replan đầu cho phép quay tại chỗ sang hướng
                # tuyến vòng mới, nhưng nếu kẹt liên tiếp lần 2+ mà không tịnh tiến được thì ép Self-Escape!
                self._advance_waypoints_safely(robot.pose[:2], lidar_scan)
                wp = self._select_local_target_waypoint(robot.pose[:2], lidar_scan)
                trial = self.dwa.plan(robot.pose, robot.v_l, robot.v_r, wp, self.goal_xy, lidar_scan)
                can_translate = trial.is_safe and trial.v >= 0.08
                can_initial_turn = (
                    self.consecutive_stuck_replans <= 1 and trial.is_safe and abs(trial.omega) >= 0.18
                )
                if can_translate or can_initial_turn:
                    self.no_progress_timer = 0.0
                    self.last_dwa_result = trial
                    v_l, v_r = robot.inverse_kinematics(trial.v, trial.omega)
                    return robot.build_motion_proposal(v_l, v_r, dt=step_dt)

            # Nếu replan chưa thoát được -> kích hoạt Bước 2: Xoay tại chỗ an toàn TRƯỚC khi lùi
            self.escape_phase = "ROTATE"
            self.escape_rotate_elapsed = 0.0
            self.escape_rotate_dir = self._choose_best_rotation_direction(robot, lidar_scan)
            self.escape_count += 1

        # Bước 2: Thực hiện xoay tại chỗ an toàn (tối đa 1.0 s) hướng về lối thoát / waypoint mới
        if self.escape_phase == "ROTATE":
            self.escape_rotate_elapsed += step_dt
            omega_rot = 0.85 * self.escape_rotate_dir
            v_l, v_r = robot.inverse_kinematics(0.0, omega_rot)
            prop = robot.build_motion_proposal(v_l, v_r, dt=step_dt)

            rot_safe = True
            if checker is not None and checker.check_trajectory_static(prop.tick_trajectory):
                rot_safe = False

            if self.escape_rotate_elapsed >= 1.0 or not rot_safe:
                # Kiểm tra nếu sau khi xoay tại chỗ DWA đã có thể tiến ra khoảng trống thì đi ngay,
                # chỉ chuyển sang LÙI AN TOÀN khi phía trước vẫn bị khóa!
                if self.global_path is not None and len(self.global_path) > 0:
                    self._advance_waypoints_safely(robot.pose[:2], lidar_scan)
                    wp_after_rot = self._select_local_target_waypoint(robot.pose[:2], lidar_scan)
                    trial_after = self.dwa.plan(
                        robot.pose, robot.v_l, robot.v_r, wp_after_rot, self.goal_xy, lidar_scan
                    )
                    if trial_after.is_safe and trial_after.v >= 0.06:
                        self.escape_phase = "NONE"
                        self.no_progress_timer = 0.0
                        self.last_dwa_result = trial_after
                        tv_l, tv_r = robot.inverse_kinematics(trial_after.v, trial_after.omega)
                        return robot.build_motion_proposal(tv_l, tv_r, dt=step_dt)

                # Chuyển sang xét Bước 3: Lùi an toàn có điều kiện
                self.escape_phase = "REVERSE"
                self.escape_reverse_dist = 0.0
                self.escape_reverse_Trigger_scan_ts = (
                    -1.0 if lidar_scan is None else float(lidar_scan.timestamp) - 1e-6
                )
            else:
                return prop

        # Bước 3: Lùi an toàn (<= 0.4 m, <= 0.15 m/s, có scan mới và kiểm tra phía sau trống)
        if self.escape_phase == "REVERSE":
            remaining_rev = config.ESCAPE_MAX_REVERSE_DIST - self.escape_reverse_dist
            has_fresh_scan = (
                lidar_scan is not None
                and float(lidar_scan.timestamp) >= self.escape_reverse_Trigger_scan_ts
            )
            rear_clear = self._is_rear_sector_clear(lidar_scan)

            if remaining_rev > 1e-6 and has_fresh_scan and rear_clear:
                rev_speed = min(config.ESCAPE_MAX_REVERSE_SPEED, remaining_rev / step_dt)
                v_l, v_r = robot.inverse_kinematics(-rev_speed, 0.0)
                prop = robot.build_motion_proposal(v_l, v_r, dt=step_dt)
                geom_safe = True
                if checker is not None and checker.check_trajectory_static(prop.tick_trajectory):
                    geom_safe = False
                if geom_safe:
                    self.escape_reverse_dist += rev_speed * step_dt
                    return prop

            # Kết thúc pha lùi (đã đủ 0.4 m hoặc phía sau không trống) -> dừng vận tốc lùi & lập lại đường
            robot.stop()
            self.escape_phase = "NONE"
            self.no_progress_timer = 0.0
            if (sim_time - self.last_replan_sim_time) >= 0.5:
                self.last_replan_sim_time = sim_time
                temp_mask = self._build_dynamic_temp_mask(robot, lidar_scan)
                self.plan_global_path(robot, temp_blocked=temp_mask)
            return None

        return None

    # -------------------------------------------------------------------------
    # CÁC HÀM NỘI BỘ BÁM WAYPOINT, MẶT NẠ ĐỘNG TẠM & KIỂM TRA AN TOÀN
    # -------------------------------------------------------------------------
    @staticmethod
    def _simplify_collinear_preserving_corners(
        path: np.ndarray,
    ) -> tuple[np.ndarray, set[int]]:
        """
        Gộp các bước lưới nối tiếp hoàn toàn thẳng hàng (cùng vector hướng) để tránh dừng vặt
        mỗi 0.25 m trên hành lang thẳng, nhưng GIỮ NGUYÊN tuyệt đối mọi điểm đổi hướng (góc cua).
        """
        if len(path) <= 2:
            return path.copy(), set()

        kept: list[np.ndarray] = [path[0].copy()]
        corners: set[int] = set()

        for i in range(1, len(path) - 1):
            v_prev = path[i] - kept[-1]
            v_next = path[i + 1] - path[i]
            n1 = float(math.hypot(float(v_prev[0]), float(v_prev[1])))
            n2 = float(math.hypot(float(v_next[0]), float(v_next[1])))
            if n1 <= 1e-9 or n2 <= 1e-9:
                continue
            cos_ang = float((v_prev[0] * v_next[0] + v_prev[1] * v_next[1]) / (n1 * n2))
            cos_ang = max(-1.0, min(1.0, cos_ang))
            turn_angle = math.acos(cos_ang)
            if turn_angle > math.radians(5.0):
                corners.add(len(kept))
                kept.append(path[i].copy())
            elif n1 >= 1.0:
                # Giữ thêm mốc trung gian mỗi ~1.0 m trên đoạn thẳng dài để bám sát trục hành lang
                kept.append(path[i].copy())

        kept.append(path[-1].copy())
        return np.asarray(kept, dtype=np.float64), corners

    def _is_segment_clear_in_lidar(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        lidar_scan: Optional[LidarScan],
    ) -> bool:
        """Kiểm tra đoạn thẳng [p0, p1] không cắt gần bất kỳ điểm trúng LiDAR nào (vector hóa NumPy)."""
        if not self.grid.is_segment_safe(p0, p1):
            return False
        if lidar_scan is None or not bool(np.any(lidar_scan.hit_mask)):
            return True

        hit_pts = lidar_scan.points_world[lidar_scan.hit_mask]
        min_req_sq = (config.ROBOT_BOUNDING_RADIUS + 0.05) ** 2
        ax, ay = float(p0[0]), float(p0[1])
        bx, by = float(p1[0]), float(p1[1])
        abx = bx - ax
        aby = by - ay
        denom = abx * abx + aby * aby
        if denom <= 1e-15:
            dx = hit_pts[:, 0] - ax
            dy = hit_pts[:, 1] - ay
            return bool(np.all(dx * dx + dy * dy >= min_req_sq))

        t = ((hit_pts[:, 0] - ax) * abx + (hit_pts[:, 1] - ay) * aby) / denom
        t = np.clip(t, 0.0, 1.0)
        dx = hit_pts[:, 0] - (ax + t * abx)
        dy = hit_pts[:, 1] - (ay + t * aby)
        return bool(np.all(dx * dx + dy * dy >= min_req_sq))

    def _advance_waypoints_safely(
        self,
        robot_xy: np.ndarray,
        lidar_scan: Optional[LidarScan],
    ) -> None:
        """
        Tăng waypoint_index khi robot tiến vào ngưỡng WAYPOINT_TOLERANCE (0.15 m), hoặc khi
        đoạn thẳng nối trực tiếp tới waypoint kế tiếp hoàn toàn an toàn (không cắt góc vật cản
        trên lưới mở rộng 0.475 m và không vướng điểm trúng LiDAR) và robot đã tới gần (< 0.35 m).
        """
        if self.global_path is None or len(self.global_path) == 0:
            return

        last_idx = len(self.global_path) - 1
        while self.waypoint_index < last_idx:
            wp = self.global_path[self.waypoint_index]
            dist = float(math.hypot(float(wp[0] - robot_xy[0]), float(wp[1] - robot_xy[1])))
            next_wp = self.global_path[self.waypoint_index + 1]

            if dist <= config.WAYPOINT_TOLERANCE:
                if self._is_segment_clear_in_lidar(wp, next_wp, lidar_scan):
                    self.waypoint_index += 1
                    continue
                break

            # Nếu chỉ là bậc cầu thang lưới (không bị vách/góc cản đường thẳng tới điểm kế tiếp)
            if dist <= 0.35 and (self.waypoint_index + 1) < last_idx:
                if self._is_segment_clear_in_lidar(robot_xy, next_wp, lidar_scan):
                    self.waypoint_index += 1
                    continue
            break

    def _select_local_target_waypoint(
        self,
        robot_xy: np.ndarray,
        lidar_scan: Optional[LidarScan],
    ) -> np.ndarray:
        """
        Chọn mục tiêu dẫn đường cục bộ cho DWA:
        - Nhìn dọc global_path tối đa ~1.0 m (tầm dự đoán DWA), nhưng DỪNG NGAY LẬP TỨC tại
          waypoint góc cua nếu đoạn nối thẳng [robot_xy -> cand_wp] vi phạm khoảng an toàn 0.475 m
          trên lưới tĩnh hoặc bị điểm trúng LiDAR che chắn.
        - Đảm bảo không bao giờ cắt góc tường/bàn/vách ngăn nhưng di chuyển mượt trên hành lang thoáng.
        """
        assert self.global_path is not None
        last_idx = len(self.global_path) - 1
        idx = min(self.waypoint_index, last_idx)
        chosen = self.global_path[idx]

        lookahead_limit = 1.05
        for cand_i in range(idx + 1, last_idx + 1):
            cand_wp = self.global_path[cand_i]
            d_cand = float(math.hypot(float(cand_wp[0] - robot_xy[0]), float(cand_wp[1] - robot_xy[1])))
            if not self._is_segment_clear_in_lidar(robot_xy, cand_wp, lidar_scan):
                # Bắt gặp góc cua có vật cản che khuất -> khóa chặt tại điểm an toàn ngay trước góc cua!
                break
            chosen = cand_wp
            if d_cand >= lookahead_limit:
                break
        return chosen

    def _compute_remaining_path_distance(self, robot_xy: np.ndarray) -> float:
        """Tính chiều dài đường còn lại dọc theo global_path từ vị trí hiện tại tới đích cuối."""
        if self.global_path is None or len(self.global_path) == 0:
            if self.goal_xy is None:
                return float("inf")
            return float(math.hypot(float(self.goal_xy[0] - robot_xy[0]), float(self.goal_xy[1] - robot_xy[1])))

        idx = min(self.waypoint_index, len(self.global_path) - 1)
        cur_wp = self.global_path[idx]
        rem = float(math.hypot(float(cur_wp[0] - robot_xy[0]), float(cur_wp[1] - robot_xy[1])))
        if idx < len(self.global_path) - 1:
            tail = self.global_path[idx:]
            diffs = np.diff(tail, axis=0)
            rem += float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        return rem

    def _update_progress_timers(self, robot: Differential_Robot, dt: float) -> None:
        """Cập nhật bộ đếm không tiến triển (3s) và bộ đếm kẹt tổng (15s) bằng thời gian mô phỏng."""
        if self.stuck_origin_xy is None:
            self.stuck_origin_xy = robot.pose[:2].copy()

        rem = self._compute_remaining_path_distance(robot.pose[:2])
        moved_from_origin = float(
            math.hypot(
                float(robot.pose[0] - self.stuck_origin_xy[0]),
                float(robot.pose[1] - self.stuck_origin_xy[1]),
            )
        )
        if rem < self.best_remaining_dist - 0.015:
            self.best_remaining_dist = rem
            self.no_progress_timer = 0.0
            if self.escape_phase == "NONE" and moved_from_origin >= 0.35:
                # Khi robot vừa rút ngắn đường đi hiện hành vừa thực sự dịch chuyển >= 0.35 m
                # khỏi vùng kẹt cũ -> xóa hoàn toàn bộ đếm kẹt tổng!
                self.stuck_origin_xy = robot.pose[:2].copy()
                self.total_stuck_timer = 0.0
                self.consecutive_stuck_replans = 0
            else:
                self.total_stuck_timer += dt
        else:
            self.no_progress_timer += dt
            self.total_stuck_timer += dt

    def _build_dynamic_temp_mask(
        self,
        robot: Differential_Robot,
        lidar_scan: Optional[LidarScan],
    ) -> set[tuple[int, int]]:
        """
        Tạo tập ô chặn tạm thời từ các điểm LiDAR trúng vật cản động (person/robot),
        ước lượng tâm hình tròn vật cản dọc tia quét và mở rộng theo tổng bán kính an toàn,
        nhưng TUYỆT ĐỐI KHÔNG chỉnh sửa lưới tĩnh gốc và KHÔNG chặn ô xuất phát của chính robot.
        """
        blocked: set[tuple[int, int]] = set()
        if lidar_scan is None or not bool(np.any(lidar_scan.hit_mask)):
            return blocked

        rx, ry = float(robot.pose[0]), float(robot.pose[1])
        s_cell = self.grid.world_to_grid(rx, ry)
        res = self.grid.grid_res

        for i in np.flatnonzero(lidar_scan.hit_mask):
            idx = int(i)
            ht = lidar_scan.hit_types[idx]
            if ht not in ("person", "robot"):
                continue
            r_dist = float(lidar_scan.ranges[idx])
            if r_dist > 5.0 or r_dist <= 1e-6:
                continue

            px, py = float(lidar_scan.points_world[idx, 0]), float(lidar_scan.points_world[idx, 1])
            ux = (px - rx) / r_dist
            uy = (py - ry) / r_dist

            # Đẩy điểm bề mặt dọc hướng tia về gần tâm thực của robot khác / người đi bộ
            if ht == "robot":
                cx = px + 0.30 * ux
                cy = py + 0.30 * uy
                inf_rad = 2.0 * config.ROBOT_BOUNDING_RADIUS + config.SAFETY_MARGIN + 0.05  # ~0.90 m
            else:
                cx = px + 0.20 * ux
                cy = py + 0.20 * uy
                inf_rad = config.ROBOT_BOUNDING_RADIUS + config.PERSON_RADIUS + config.SAFETY_MARGIN + 0.03  # ~0.755 m

            cell_rad = int(math.ceil(inf_rad / res))
            cr, cc = self.grid.world_to_grid(cx, cy)
            for dr in range(-cell_rad, cell_rad + 1):
                for dc in range(-cell_rad, cell_rad + 1):
                    nr, nc = cr + dr, cc + dc
                    if not self.grid.in_bounds(nr, nc):
                        continue
                    center = self.grid.grid_to_world(nr, nc)
                    if float(math.hypot(float(center[0] - cx), float(center[1] - cy))) <= inf_rad:
                        blocked.add((nr, nc))

        # Không bao giờ khóa ô hiện tại của chính robot và vùng lân cận sát tâm robot (< 0.42 m)
        blocked.discard(s_cell)
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                nr, nc = s_cell[0] + dr, s_cell[1] + dc
                if not self.grid.in_bounds(nr, nc):
                    continue
                c_xy = self.grid.grid_to_world(nr, nc)
                if float(math.hypot(float(c_xy[0] - rx), float(c_xy[1] - ry))) < 0.42:
                    blocked.discard((nr, nc))
        return blocked

    def _choose_best_rotation_direction(
        self,
        robot: Differential_Robot,
        lidar_scan: Optional[LidarScan],
    ) -> float:
        """
        Chọn chiều xoay trái (+1.0) hoặc phải (-1.0):
        - Ưu tiên chiều quay ngắn nhất hướng về waypoint thoát trên tuyến global_path mới;
        - Nếu chưa có global_path thì xoay về nửa mặt phẳng có khoảng trống LiDAR lớn hơn.
        """
        if self.global_path is not None and len(self.global_path) > 0:
            idx = min(self.waypoint_index, len(self.global_path) - 1)
            wp = self.global_path[idx]
            dx = float(wp[0] - robot.pose[0])
            dy = float(wp[1] - robot.pose[1])
            if math.hypot(dx, dy) > 0.10:
                diff = float(Differential_Robot.normalize_angle(math.atan2(dy, dx) - float(robot.pose[2])))
                if abs(diff) > 0.12:
                    return 1.0 if diff > 0.0 else -1.0

        if lidar_scan is None or len(lidar_scan.ranges) == 0:
            return 1.0
        left_mask = (lidar_scan.angles > 0.15) & (lidar_scan.angles < math.pi - 0.15)
        right_mask = (lidar_scan.angles > math.pi + 0.15) & (lidar_scan.angles < 2.0 * math.pi - 0.15)
        left_mean = float(np.mean(lidar_scan.ranges[left_mask])) if bool(np.any(left_mask)) else 0.0
        right_mean = float(np.mean(lidar_scan.ranges[right_mask])) if bool(np.any(right_mask)) else 0.0
        return 1.0 if left_mean >= right_mean else -1.0

    @staticmethod
    def _is_rear_sector_clear(lidar_scan: Optional[LidarScan]) -> bool:
        """Kiểm tra cung phía sau lưng robot (góc pi +- 55 độ) đủ khoảng trống để lùi <= 0.4 m."""
        if lidar_scan is None:
            return False
        rear_mask = np.abs(lidar_scan.angles - math.pi) <= math.radians(55.0)
        if not bool(np.any(rear_mask)):
            return False
        min_rear_range = float(np.min(lidar_scan.ranges[rear_mask]))
        return min_rear_range >= (config.ROBOT_BOUNDING_RADIUS + config.SAFETY_MARGIN + 0.15)

    def _enter_blocked(self, robot: Differential_Robot) -> None:
        """Chuyển robot sang trạng thái dừng an toàn BLOCKED, bảo toàn nhiệm vụ/đơn hiện hành."""
        if robot.status not in (RobotStatus.MANUAL, RobotStatus.PAUSED, RobotStatus.BLOCKED):
            robot.resume_status = robot.status
        robot.status = RobotStatus.BLOCKED
        robot.stop()
        self.escape_phase = "NONE"
