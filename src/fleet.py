"""
Quản lý đội nhiều robot (FleetManager), cấp phát bãi đỗ, quyền ưu tiên vùng hẹp và giải quyết xung đột.

Nguyên tắc kiến trúc:
1. Không giới hạn cứng số lượng 5 robot trong thuật toán: sức chứa tối đa phụ thuộc danh sách
   bãi đỗ hợp lệ trong Kitchen (config.py).
2. Mỗi robot sở hữu độc lập: Differential_Robot, Lidar, LocalMap, DWA_Planner, NavigationController
   và một bãi đỗ riêng không trùng lặp.
3. Chỉ cho phép xóa robot khi đang ở trạng thái IDLE, đứng tại đúng bãi đỗ riêng và không giữ đơn.
4. Quy tắc ưu tiên giải quyết xung đột tất định 3 bậc:
       PriorityKey(R) = (chưa_vào_vùng_hẹp, thời_điểm_vào_vùng_hẹp, -thời_gian_chờ, numeric_id)
   (Robot đã vào cửa bếp/hành lang hẹp trước -> chờ lâu hơn -> mã ID nhỏ hơn).
5. Giải quyết xung đột theo vòng lặp hội tụ điểm bất động (Fixed-Point Validation): mỗi khi giữ
   (HOLD) một tác nhân ưu tiên thấp hơn, kiểm tra lại toàn bộ các đề xuất còn lại so với tác nhân
   vừa dừng cho tới khi tập chuyển động đồng thời hoàn toàn không còn giao cắt hình học.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

import config
from src.collision import CollisionChecker
from src.models import LidarScan, MotionProposal, PlannerType, RobotMode, RobotStatus
from src.navigation import NavigationController
from src.occupancy_grid import OccupancyGrid
from src.planners.astar import AStarPlanner
from src.planners.dijkstra import DijkstraPlanner
from src.planners.dwa import DWA_Planner
from src.restaurant import ParkingSlot, Restaurant
from src.robot import Differential_Robot
from src.scheduler import robot_numeric_sort_key
from src.sensors.lidar import Lidar
from src.sensors.local_map import LocalMap


class FleetManager:
    """Bộ quản lý vòng đời, tài nguyên cảm biến/điều hướng và giải quyết xung đột cho đội robot."""

    def __init__(
        self,
        restaurant: Restaurant,
        grid: OccupancyGrid,
        initial_num_robots: int = config.DEFAULT_NUM_ROBOTS,
        default_planner: PlannerType = PlannerType.ASTAR_DWA,
        lidar_noise_enabled: bool = config.LIDAR_NOISE_ENABLED,
        seed: int = config.DEFAULT_SEED,
    ) -> None:
        self.restaurant: Restaurant = restaurant
        self.grid: OccupancyGrid = grid
        self.default_planner: PlannerType = default_planner
        self.lidar_noise_enabled: bool = bool(lidar_noise_enabled)
        self.base_seed: int = int(seed)
        self._seed_offset: int = 0

        self.robots: dict[str, Differential_Robot] = {}
        self.controllers: dict[str, NavigationController] = {}
        self.lidars: dict[str, Lidar] = {}
        self.local_maps: dict[str, LocalMap] = {}
        self.latest_scans: dict[str, LidarScan] = {}

        # Ánh xạ slot_id -> robot_id và robot_id -> slot_id
        self.slot_to_robot: dict[str, str] = {}
        self.robot_to_slot: dict[str, str] = {}

        # Trạng thái chọn trên GUI, thời gian chờ xung đột và theo dõi thứ tự vào vùng hẹp
        self.selected_robot_id: Optional[str] = None
        self.wait_timers: dict[str, float] = {}
        # robot_id -> (zone_id, entry_sim_time)
        self.narrow_zone_entries: dict[str, tuple[str, float]] = {}
        self.last_message: str = ""

        target_count = min(int(initial_num_robots), len(self.restaurant.get_parking_slots()))
        for _ in range(target_count):
            self.add_robot(planner_type=default_planner)

    # -------------------------------------------------------------------------
    # THÊM / XÓA / CHỌN ROBOT & QUẢN LÝ BÃI ĐỖ
    # -------------------------------------------------------------------------
    def _next_robot_id(self, preferred_id: Optional[str] = None) -> str:
        if preferred_id and preferred_id not in self.robots:
            return preferred_id
        idx = 1
        while f"R{idx}" in self.robots:
            idx += 1
        return f"R{idx}"

    def _is_slot_physically_free(self, slot: ParkingSlot) -> bool:
        """Kiểm tra vị trí bãi đỗ không bị robot khác hoặc người đang đứng chắn lên."""
        sx, sy = float(slot.pose[0]), float(slot.pose[1])
        for rob in self.robots.values():
            if math.hypot(float(rob.pose[0]) - sx, float(rob.pose[1]) - sy) <= 2.0 * config.ROBOT_BOUNDING_RADIUS + 0.02:
                return False
        for person in self.restaurant.get_dynamic_obstacles():
            if math.hypot(float(person.position[0]) - sx, float(person.position[1]) - sy) <= (
                config.ROBOT_BOUNDING_RADIUS + person.radius + 0.02
            ):
                return False
        r_cell, c_cell = self.grid.world_to_grid(sx, sy)
        if self.grid.is_occupied(r_cell, c_cell):
            return False
        return True

    def add_robot(
        self,
        planner_type: Optional[PlannerType] = None,
    ) -> Optional[Differential_Robot]:
        """
        Tạo robot mới tại bãi đỗ hợp lệ đầu tiên còn trống trong nhà bếp.
        Không giới hạn cứng ở số 5; trả về None kèm thông báo rõ nếu hết bãi đỗ trống hợp lệ.
        """
        ptype = self.default_planner if planner_type is None else planner_type
        chosen_slot: Optional[ParkingSlot] = None
        for slot in self.restaurant.get_parking_slots():
            if slot.slot_id in self.slot_to_robot:
                continue
            if not self._is_slot_physically_free(slot):
                continue
            chosen_slot = slot
            break

        if chosen_slot is None:
            self.last_message = "Không còn bãi đỗ trống hợp lệ trong nhà bếp để thêm robot."
            return None

        rid = self._next_robot_id(chosen_slot.default_robot_id)
        num_idx = max(0, robot_numeric_sort_key(rid)[0] - 1)
        color = config.ROBOT_COLORS[num_idx % len(config.ROBOT_COLORS)]

        robot = Differential_Robot(
            robot_id=rid,
            parking_pose=chosen_slot.pose.copy(),
            color=color,
            planner_type=ptype,
        )
        # Mỗi robot có thực thể A*, Dijkstra, DWA, NavigationController, Lidar và LocalMap riêng
        astar = AStarPlanner(self.grid)
        dijkstra = DijkstraPlanner(self.grid)
        dwa = DWA_Planner()
        ctrl = NavigationController(
            robot_id=rid,
            grid=self.grid,
            astar_planner=astar,
            dijkstra_planner=dijkstra,
            dwa_planner=dwa,
        )
        self._seed_offset += 1
        lidar = Lidar(
            noise_enabled=self.lidar_noise_enabled,
            seed=self.base_seed + 101 * self._seed_offset,
        )
        local_map = LocalMap()

        self.robots[rid] = robot
        self.controllers[rid] = ctrl
        self.lidars[rid] = lidar
        self.local_maps[rid] = local_map
        self.slot_to_robot[chosen_slot.slot_id] = rid
        self.robot_to_slot[rid] = chosen_slot.slot_id
        self.wait_timers[rid] = 0.0

        if self.selected_robot_id is None:
            self.selected_robot_id = rid

        self.last_message = f"Đã thêm robot {rid} tại bãi đỗ {chosen_slot.slot_id}."
        return robot

    def remove_robot(self, robot_id: str) -> bool:
        """
        Xóa một robot khỏi đội.
        Quy tắc bắt buộc: CHỈ cho phép xóa khi robot ở trạng thái IDLE, đang đứng tại đúng bãi đỗ
        riêng (trong ngưỡng GOAL_TOLERANCE) và không mang bất kỳ nhiệm vụ/đơn hàng nào.
        """
        rid = str(robot_id)
        robot = self.robots.get(rid)
        if robot is None:
            self.last_message = f"Không tồn tại robot {rid}."
            return False

        if robot.status != RobotStatus.IDLE or robot.current_order_id is not None:
            self.last_message = (
                f"Chỉ được xóa robot IDLE không có nhiệm vụ (trạng thái {rid}: {robot.status.value})."
            )
            return False

        dist_parking = float(
            math.hypot(
                float(robot.pose[0] - robot.parking_pose[0]),
                float(robot.pose[1] - robot.parking_pose[1]),
            )
        )
        if dist_parking > config.GOAL_TOLERANCE + 1e-6:
            self.last_message = f"Robot {rid} chưa đứng tại bãi đỗ nhà bếp (lệch {dist_parking:.2f} m)."
            return False

        slot_id = self.robot_to_slot.pop(rid, None)
        if slot_id is not None:
            self.slot_to_robot.pop(slot_id, None)

        self.robots.pop(rid, None)
        self.controllers.pop(rid, None)
        self.lidars.pop(rid, None)
        self.local_maps.pop(rid, None)
        self.latest_scans.pop(rid, None)
        self.wait_timers.pop(rid, None)
        self.narrow_zone_entries.pop(rid, None)

        if self.selected_robot_id == rid:
            remaining = self.get_sorted_robot_ids()
            self.selected_robot_id = remaining[0] if remaining else None

        self.last_message = f"Đã xóa robot {rid}."
        return True

    def select_robot(self, robot_id: Optional[str]) -> bool:
        """
        Chọn robot để theo dõi trên LiDAR View / Local Map View và điều khiển Manual.
        Bắt buộc dừng ngay lệnh Manual của robot được chọn trước đó để đảm bảo an toàn.
        """
        if self.selected_robot_id and self.selected_robot_id in self.robots:
            prev_rob = self.robots[self.selected_robot_id]
            if prev_rob.mode == RobotMode.MANUAL:
                prev_rob.stop()

        if robot_id is None:
            self.selected_robot_id = None
            return True

        rid = str(robot_id)
        if rid not in self.robots:
            return False
        self.selected_robot_id = rid
        return True

    def get_sorted_robot_ids(self) -> list[str]:
        """Danh sách mã robot sắp xếp tăng dần theo chỉ số tự nhiên (R1, R2, ...)."""
        return sorted(self.robots.keys(), key=robot_numeric_sort_key)

    def get_idle_robots(self) -> list[Differential_Robot]:
        """Danh sách các robot đang AUTO, IDLE và sẵn sàng nhận đơn mới."""
        return [
            self.robots[rid]
            for rid in self.get_sorted_robot_ids()
            if self.robots[rid].mode == RobotMode.AUTO
            and self.robots[rid].status == RobotStatus.IDLE
            and self.robots[rid].current_order_id is None
        ]

    # -------------------------------------------------------------------------
    # VÙNG HẸP, KHÓA ƯU TIÊN 3 BẬC VÀ GIẢI QUYẾT XUNG ĐỘT HỘI TỤ CỐ ĐỊNH
    # -------------------------------------------------------------------------
    @staticmethod
    def _detect_narrow_zone(xy: np.ndarray | tuple[float, float]) -> Optional[str]:
        x, y = float(xy[0]), float(xy[1])
        for z in config.NARROW_ZONES:
            if float(z["x_min"]) <= x <= float(z["x_max"]) and float(z["y_min"]) <= y <= float(z["y_max"]):
                return str(z["id"])
        return None

    def update_narrow_zones(self, sim_time: float) -> None:
        """Ghi nhận thời điểm từng robot tiến vào hoặc rời khỏi các cửa bếp/đầu vách hẹp."""
        now = float(sim_time)
        for rid, robot in self.robots.items():
            zone_id = self._detect_narrow_zone(robot.pose[:2])
            if zone_id is None:
                self.narrow_zone_entries.pop(rid, None)
            else:
                prev = self.narrow_zone_entries.get(rid)
                if prev is None or prev[0] != zone_id:
                    self.narrow_zone_entries[rid] = (zone_id, now)

    def priority_key(self, robot_id: str) -> tuple[int, float, float, int, str]:
        """
        Khóa ưu tiên tất định 3 bậc (nhỏ hơn = ưu tiên cao hơn):
        1. Đã vào vùng hẹp trước (0 < 1, kèm thời điểm vào nhỏ hơn).
        2. Thời gian chờ lâu hơn (-wait_time nhỏ hơn).
        3. Mã số ID nhỏ hơn (R1 < R2 < ...).
        """
        rid = str(robot_id)
        entry = self.narrow_zone_entries.get(rid)
        in_zone_flag = 0 if entry is not None else 1
        entry_time = float(entry[1]) if entry is not None else 0.0
        wait_t = float(self.wait_timers.get(rid, 0.0))
        num_id, str_id = robot_numeric_sort_key(rid)
        return (in_zone_flag, entry_time, -wait_t, num_id, str_id)

    def resolve_conflicts(
        self,
        robot_proposals: dict[str, MotionProposal],
        person_proposals: dict[str, tuple[np.ndarray, np.ndarray, float]],
        checker: CollisionChecker,
        sim_time: float,
        dt: float = config.DT,
    ) -> tuple[dict[str, MotionProposal], dict[str, tuple[np.ndarray, np.ndarray, float]], set[str], set[str]]:
        """
        Thực thi Bước 6, 7 & 8 của Simulation.step():
        - Kiểm tra tĩnh & động cho mọi robot và 6 người.
        - Giải quyết tranh chấp cửa bếp/vùng hẹp và va chạm tương đối theo PriorityKey.
        - Lặp lại kiểm tra (Fixed-Point Re-validation) với các tác nhân vừa chuyển sang HOLD
          cho đến khi không còn bất kỳ giao cắt hình học nào!
        """
        step_dt = float(dt)
        active_rob: dict[str, MotionProposal] = dict(robot_proposals)
        active_per: dict[str, tuple[np.ndarray, np.ndarray, float]] = dict(person_proposals)

        held_robots: set[str] = set()
        held_people: set[str] = set()

        def hold_robot(rid: str) -> bool:
            if rid in held_robots:
                return False
            held_robots.add(rid)
            rob = self.robots[rid]
            active_rob[rid] = rob.build_motion_proposal(0.0, 0.0, dt=step_dt)
            return True

        def hold_person(pid: str) -> bool:
            if pid in held_people:
                return False
            held_people.add(pid)
            p0, _, pr = active_per[pid]
            active_per[pid] = (p0.copy(), p0.copy(), pr)
            return True

        # Tiền nhường đường chủ động tại cửa bếp / đầu vách hẹp:
        # Nếu robot A đã ở trong vùng hẹp Z và robot B đang ở ngoài chuẩn bị bước vào cùng vùng Z
        # trong phạm vi 2.1 m ngược hướng nhau -> B chủ động chờ bên ngoài vùng rộng!
        occupied_zones: dict[str, list[str]] = {}
        for rid, (zid, _) in self.narrow_zone_entries.items():
            occupied_zones.setdefault(zid, []).append(rid)

        for rid, prop in list(active_rob.items()):
            if prop.is_stop or rid in self.narrow_zone_entries:
                continue
            next_zone = self._detect_narrow_zone(prop.predicted_pose[:2])
            if next_zone is not None and next_zone in occupied_zones:
                for inside_rid in occupied_zones[next_zone]:
                    if inside_rid == rid:
                        continue
                    inside_rob = self.robots[inside_rid]
                    d_now = float(
                        math.hypot(
                            float(prop.current_pose[0] - inside_rob.pose[0]),
                            float(prop.current_pose[1] - inside_rob.pose[1]),
                        )
                    )
                    if d_now < 2.1:
                        hold_robot(rid)
                        break

        # Vòng lặp hội tụ cố định (tối đa N_robot + N_person + 2 vòng)
        max_iters = len(active_rob) + len(active_per) + 4
        for _ in range(max_iters):
            report = checker.check_all_proposals(active_rob, active_per)
            if not report["has_conflict"]:
                break

            changed = False

            # 1. Tác nhân va chạm tĩnh -> bắt buộc HOLD ngay lập tức
            for rid in report["robot_static"]:
                if hold_robot(rid):
                    changed = True
            for pid in report["person_static"]:
                if hold_person(pid):
                    changed = True

            # 2. Va chạm người - người
            for pid_a, pid_b in report["person_person"]:
                p0_a, p1_a, _ = active_per[pid_a]
                p0_b, p1_b, _ = active_per[pid_b]
                a_stopped = pid_a in held_people or float(np.hypot(*(p1_a - p0_a))) <= 1e-9
                b_stopped = pid_b in held_people or float(np.hypot(*(p1_b - p0_b))) <= 1e-9
                if a_stopped and not b_stopped:
                    changed |= hold_person(pid_b)
                elif b_stopped and not a_stopped:
                    changed |= hold_person(pid_a)
                else:
                    loser_p = max(pid_a, pid_b)
                    if not hold_person(loser_p):
                        changed |= hold_person(min(pid_a, pid_b))
                    else:
                        changed = True

            # 3. Va chạm robot - người:
            # Nếu người đang bước qua khỏi vị trí hiện tại của robot -> robot nhường để người đi thoát;
            # nếu người đang bước đâm vào vị trí đứng yên của robot -> giữ người lại!
            for rid, pid in report["robot_person"]:
                prop_r = active_rob[rid]
                p0, p1, pr = active_per[pid]
                r_stopped = rid in held_robots or prop_r.is_stop
                p_stopped = pid in held_people or float(np.hypot(*(p1 - p0))) <= 1e-9

                if r_stopped and not p_stopped:
                    changed |= hold_person(pid)
                elif p_stopped and not r_stopped:
                    changed |= hold_robot(rid)
                elif not r_stopped and not p_stopped:
                    person_hits_stationary_robot = checker.check_motion_pair_dynamic(
                        prop_r.current_pose[:2],
                        prop_r.current_pose[:2],
                        checker.robot_radius,
                        p0,
                        p1,
                        pr,
                    )
                    if not person_hits_stationary_robot:
                        changed |= hold_robot(rid)
                    else:
                        changed |= hold_person(pid)

            # 4. Va chạm robot - robot: so sánh theo PriorityKey 3 bậc
            for rid_a, rid_b in report["robot_robot"]:
                prop_a = active_rob[rid_a]
                prop_b = active_rob[rid_b]
                a_stopped = rid_a in held_robots or prop_a.is_stop
                b_stopped = rid_b in held_robots or prop_b.is_stop

                if a_stopped and not b_stopped:
                    changed |= hold_robot(rid_b)
                elif b_stopped and not a_stopped:
                    changed |= hold_robot(rid_a)
                elif not a_stopped and not b_stopped:
                    if self.priority_key(rid_a) <= self.priority_key(rid_b):
                        changed |= hold_robot(rid_b)
                    else:
                        changed |= hold_robot(rid_a)

            if not changed:
                # Chốt chặn an toàn cuối: nếu xung đột tĩnh tại chỗ do điều kiện bất thường, dừng cả cặp
                for rid_a, rid_b in report["robot_robot"]:
                    hold_robot(rid_a)
                    hold_robot(rid_b)
                for rid, pid in report["robot_person"]:
                    hold_robot(rid)
                    hold_person(pid)
                break

        # Cập nhật thời gian chờ cho các robot bị giữ xung đột (và xóa cho các robot được di chuyển)
        for rid, orig_prop in robot_proposals.items():
            if rid in held_robots and not orig_prop.is_stop:
                self.wait_timers[rid] = self.wait_timers.get(rid, 0.0) + step_dt
            elif not active_rob[rid].is_stop:
                self.wait_timers[rid] = 0.0

        return active_rob, active_per, held_robots, held_people

    def reset_all(self) -> None:
        """Đưa toàn bộ robot trong đội về bãi đỗ nhà bếp, xóa LocalMap, quỹ đạo và bộ đếm xung đột."""
        self.narrow_zone_entries.clear()
        self.latest_scans.clear()
        for rid in self.get_sorted_robot_ids():
            self.robots[rid].reset()
            self.controllers[rid].reset()
            self.local_maps[rid].reset()
            self.wait_timers[rid] = 0.0
