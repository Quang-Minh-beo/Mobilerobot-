"""
Vòng lặp mô phỏng trung tâm đơn luồng (Simulation) điều phối toàn bộ hệ thống.

Mười bước chuẩn trong mỗi tick Simulation.step():
1. Nhận lệnh, cập nhật thời gian mô phỏng (sim_time) và thời gian phục vụ tại bàn (5.0 s).
2. Phân công đơn hàng PENDING theo FIFO khả thi (Scheduler.assign_pending).
3. Dự kiến chuyển động của 6 người di chuyển (DynamicObstacle).
4. Đóng băng snapshot môi trường chung đầu tick và quét LiDAR cho toàn bộ robot.
5. Tạo MotionProposal (Auto DWA / Self-Escape / Manual / Đứng yên) cho từng robot.
6. Kiểm tra va chạm tĩnh và động bằng CollisionChecker.
7. Giải quyết ưu tiên xung đột theo quy tắc 3 bậc.
8. Kiểm tra lặp hội tụ (Fixed-Point Re-validation) với các tác nhân bị giữ đứng yên.
9. Cập nhật pose đồng thời cho tất cả robot & người, cập nhật LocalMap và máy trạng thái.
10. Cung cấp SimulationSnapshot bất biến cho GUI hoặc bộ kiểm thử.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Optional

import numpy as np

import config
from src.collision import CollisionChecker
from src.fleet import FleetManager
from src.models import (
    MotionProposal,
    OrderStatus,
    PlannerType,
    RobotMode,
    RobotStatus,
)
from src.occupancy_grid import OccupancyGrid
from src.orders import OrderManager
from src.planners.astar import AStarPlanner
from src.restaurant import Restaurant


class Simulation:
    """
    Nguồn cập nhật trạng thái duy nhất của ứng dụng (chạy hoàn toàn headless, không phụ thuộc GUI).
    """

    def __init__(
        self,
        num_robots: int = config.DEFAULT_NUM_ROBOTS,
        default_planner: PlannerType = PlannerType.ASTAR_DWA,
        orders_json_path: Optional[Path | str] = config.ORDERS_JSON_PATH,
        parking_slots_cfg: Optional[list[dict[str, Any]]] = None,
        lidar_noise_enabled: bool = config.LIDAR_NOISE_ENABLED,
        seed: int = config.DEFAULT_SEED,
        auto_load_orders: bool = True,
    ) -> None:
        self.dt: float = config.DT
        self.seed: int = int(seed)
        self.sim_time: float = 0.0
        self.tick_count: int = 0

        # Trạng thái vận hành: running (Start/Pause) và robots_halted (Stop All: người vẫn đi!)
        self.running: bool = False
        self.robots_halted: bool = False

        # 1. Môi trường, lưới robot (inflation 0.475m), lưới người (inflation 0.30m) & CollisionChecker
        self.restaurant: Restaurant = Restaurant(parking_slots_cfg=parking_slots_cfg, seed=self.seed)
        static_obs = self.restaurant.get_static_obstacles()
        self._static_obstacles_tuple = tuple(static_obs)

        self.grid: OccupancyGrid = OccupancyGrid(
            obstacles=static_obs,
            width=config.MAP_WIDTH,
            height=config.MAP_HEIGHT,
            grid_res=config.GRID_RESOLUTION,
            inflation_radius=config.ROBOT_INFLATION_RADIUS,
        )
        self.person_grid: OccupancyGrid = OccupancyGrid(
            obstacles=static_obs,
            width=config.MAP_WIDTH,
            height=config.MAP_HEIGHT,
            grid_res=config.GRID_RESOLUTION,
            inflation_radius=config.PERSON_INFLATION_RADIUS,
        )
        self.person_planner: AStarPlanner = AStarPlanner(self.person_grid)
        self.checker: CollisionChecker = CollisionChecker(static_obs)

        # 2. Đội robot, đơn hàng và bộ lập lịch FIFO
        self.fleet: FleetManager = FleetManager(
            restaurant=self.restaurant,
            grid=self.grid,
            initial_num_robots=num_robots,
            default_planner=default_planner,
            lidar_noise_enabled=lidar_noise_enabled,
            seed=self.seed,
        )
        self.orders: OrderManager = OrderManager(
            storage_path=orders_json_path,
            valid_table_ids=list(self.restaurant.tables.keys()),
            auto_load=auto_load_orders,
            recover_on_load=True,
        )
        from src.scheduler import Scheduler

        self.scheduler: Scheduler = Scheduler(retry_interval=config.ORDER_RETRY_INTERVAL)

        # Gắn callback gọi robot trực tiếp lên từng đối tượng Table
        for table in self.restaurant.tables.values():
            table.bind_call_handler(self.call_table)

        self._sync_table_visual_states()

        # 3. Thống kê phiên chạy phục vụ GUI và báo cáo kiểm thử
        self.last_tick_wall_ms: float = 0.0
        self.total_conflicts_resolved: int = 0
        self._blocked_since: dict[str, float] = {}
        self.last_status_message: str = "Hệ thống sẵn sàng."

    # -------------------------------------------------------------------------
    # CÁC LỆNH ĐIỀU KHIỂN TỪ GUI HOẶC KỊCH BẢN KIỂM THỬ
    # -------------------------------------------------------------------------
    def start(self) -> None:
        """
        Bắt đầu hoặc tiếp tục chạy thời gian mô phỏng.
        Nếu trước đó đang ở trạng thái Stop All (robots_halted=True) hoặc PAUSED, khôi phục
        các robot về đúng trạng thái tiếp tục (resume_status) và lập lại đường đi nếu cần.
        """
        was_halted = self.robots_halted
        self.running = True
        self.robots_halted = False

        for rid, robot in self.fleet.robots.items():
            if robot.status == RobotStatus.PAUSED:
                resumed = robot.resume_status or (
                    RobotStatus.TO_TABLE if robot.current_order_id else RobotStatus.IDLE
                )
                robot.resume_status = None
                robot.status = resumed
                if was_halted and robot.mode == RobotMode.AUTO:
                    self._rebind_goal_for_resumed_robot(rid)

        self.last_status_message = "Đang chạy mô phỏng."

    def pause(self) -> None:
        """Đóng băng chuyển động, đồng hồ phục vụ và mọi bộ đếm timeout."""
        self.running = False
        for robot in self.fleet.robots.values():
            robot.stop()
        self.last_status_message = "Đã tạm dừng mô phỏng (Pause)."

    def stop_all(self) -> None:
        """
        Dừng toàn bộ robot ngay lập tức nhưng GIỮ NGUYÊN nhiệm vụ/đơn hàng;
        6 người di chuyển VẪN TIẾP TỤC ĐI nếu simulation đang chạy (running == True).
        """
        self.robots_halted = True
        for robot in self.fleet.robots.values():
            robot.stop()
            if robot.status not in (
                RobotStatus.IDLE,
                RobotStatus.MANUAL,
                RobotStatus.PAUSED,
                RobotStatus.BLOCKED,
            ):
                robot.resume_status = robot.status
                robot.status = RobotStatus.PAUSED
        self.last_status_message = "Đã dừng tất cả robot (Stop All) — giữ nguyên nhiệm vụ."

    def reset(self, new_seed: Optional[int] = None) -> None:
        """
        Chuyển sang Pause, đặt lại robot/người về vị trí đầu, xóa LocalMap/quỹ đạo/thống kê phiên,
        xếp lại các đơn chưa hoàn thành về PENDING và GIỮ NGUYÊN lịch sử phục vụ (SERVED).
        """
        if new_seed is not None:
            self.seed = int(new_seed)

        self.pause()
        self.robots_halted = False
        self.sim_time = 0.0
        self.tick_count = 0
        self.total_conflicts_resolved = 0
        self.last_tick_wall_ms = 0.0
        self._blocked_since.clear()

        self.fleet.reset_all()
        self.restaurant.reset_people(seed=self.seed)
        self.orders.requeue_unfinished_orders(save=True)
        self._sync_table_visual_states()
        self.last_status_message = "Đã đặt lại phiên mô phỏng (giữ lịch sử đơn đã phục vụ)."

    def call_table(self, table_id: str) -> Optional[str]:
        """Gọi robot phục vụ cho bàn table_id; trả về order_id nếu tạo thành công, None nếu trùng."""
        order = self.orders.create_order(table_id)
        self.last_status_message = self.orders.last_message
        if order is not None:
            self.restaurant.get_table(table_id).service_state = "WAITING"
            return order.order_id
        return None

    def cancel_order(self, order_id: str) -> bool:
        """Hủy đơn đang ở trạng thái PENDING và đồng bộ lại màu hiển thị của bàn."""
        order = self.orders.get_order(order_id)
        ok = self.orders.cancel_order(order_id)
        self.last_status_message = self.orders.last_message
        if ok and order is not None:
            self._sync_table_visual_states()
        return ok

    def add_robot(self, planner_type: Optional[PlannerType] = None) -> Optional[str]:
        """Thêm robot vào bãi đỗ trống hợp lệ trong bếp; trả về robot_id hoặc None."""
        rob = self.fleet.add_robot(planner_type=planner_type)
        self.last_status_message = self.fleet.last_message
        return None if rob is None else rob.robot_id

    def remove_robot(self, robot_id: str) -> bool:
        """Xóa robot nếu đang IDLE tại bãi đỗ và không giữ nhiệm vụ."""
        ok = self.fleet.remove_robot(robot_id)
        self.last_status_message = self.fleet.last_message
        return ok

    def select_robot(self, robot_id: Optional[str]) -> bool:
        """Đổi robot đang được chọn và dừng ngay lệnh Manual của robot trước đó."""
        return self.fleet.select_robot(robot_id)

    def set_robot_mode(self, robot_id: str, mode: RobotMode | str) -> bool:
        """
        Chuyển chế độ MANUAL <-> AUTO cho robot:
        - Sang MANUAL: giữ nguyên đơn hàng, tạm dừng đồng hồ phục vụ.
        - Trở lại AUTO: khôi phục pha nhiệm vụ từ resume_status và lập lại đường đi từ pose hiện tại.
        """
        rid = str(robot_id)
        robot = self.fleet.robots.get(rid)
        if robot is None:
            return False

        target_mode = RobotMode(mode)
        if robot.mode == target_mode:
            return True

        robot.stop()
        if target_mode == RobotMode.MANUAL:
            robot.mode = RobotMode.MANUAL
            if robot.status not in (RobotStatus.MANUAL, RobotStatus.PAUSED, RobotStatus.BLOCKED):
                robot.resume_status = robot.status
            robot.status = RobotStatus.MANUAL
            self.last_status_message = f"Robot {rid} chuyển sang Manual Mode (bảo toàn nhiệm vụ)."
            return True

        # Chuyển từ MANUAL về lại AUTO
        robot.mode = RobotMode.AUTO
        resumed = robot.resume_status
        if resumed is None:
            resumed = RobotStatus.TO_TABLE if robot.current_order_id else RobotStatus.IDLE
        robot.resume_status = None
        robot.status = resumed
        self._rebind_goal_for_resumed_robot(rid)
        self.last_status_message = f"Robot {rid} trở lại Auto Mode ({robot.status.value})."
        return True

    def set_robot_planner(self, robot_id: str, planner_type: PlannerType | str) -> bool:
        """
        Chuyển bộ quy hoạch giữa A* + DWA và Dijkstra + DWA cho một robot.
        Nếu robot đang ở chế độ AUTO: dừng tức thời và lập lại đường đi toàn cục đúng MỘT LẦN.
        """
        rid = str(robot_id)
        robot = self.fleet.robots.get(rid)
        ctrl = self.fleet.controllers.get(rid)
        if robot is None or ctrl is None:
            return False

        new_ptype = PlannerType(planner_type)
        robot.planner_type = new_ptype
        if robot.mode == RobotMode.AUTO:
            robot.stop()
            if robot.status in (RobotStatus.ASSIGNED, RobotStatus.TO_TABLE, RobotStatus.RETURNING):
                ctrl.plan_global_path(robot)
        self.last_status_message = f"Robot {rid} đã chuyển sang quy hoạch {new_ptype.value}."
        return True

    def set_manual_command(
        self,
        robot_id: Optional[str],
        target_v: float,
        target_omega: float,
    ) -> bool:
        """Gửi lệnh vận tốc thân (v, omega) cho robot đang ở chế độ MANUAL."""
        rid = self.fleet.selected_robot_id if robot_id is None else str(robot_id)
        if rid is None or rid not in self.fleet.robots:
            return False
        robot = self.fleet.robots[rid]
        if robot.mode != RobotMode.MANUAL:
            robot.set_manual_command(0.0, 0.0)
            return False
        robot.set_manual_command(target_v, target_omega)
        return True

    def unblock_robot(self, robot_id: str) -> bool:
        """Cho phép khôi phục thủ công một robot từ trạng thái BLOCKED về lại pha nhiệm vụ cũ."""
        rid = str(robot_id)
        robot = self.fleet.robots.get(rid)
        ctrl = self.fleet.controllers.get(rid)
        if robot is None or ctrl is None or robot.status != RobotStatus.BLOCKED:
            return False
        resumed = robot.resume_status or (
            RobotStatus.TO_TABLE if robot.current_order_id else RobotStatus.IDLE
        )
        robot.resume_status = None
        robot.status = resumed
        ctrl.total_stuck_timer = 0.0
        ctrl.no_progress_timer = 0.0
        self._rebind_goal_for_resumed_robot(rid)
        return True

    # -------------------------------------------------------------------------
    # VÒNG LẶP MÔ PHỎNG TRUNG TÂM 10 BƯỚC (SIMULATION.STEP)
    # -------------------------------------------------------------------------
    def step(self, return_snapshot: bool = False) -> Optional[dict[str, Any]]:
        """
        Thực hiện đúng 1 bước thời gian dt = 0.1 s theo quy trình 10 bước đồng bộ.
        Nếu running == False (Pause), không tăng thời gian hay dịch chuyển bất kỳ đối tượng nào.
        Tham số return_snapshot=False giúp tránh cấp phát bản sao mảng lớn không cần thiết ở chế độ
        headless; GUI lấy snapshot ở tần số <= 10 Hz qua get_snapshot().
        """
        if not self.running:
            return self.get_snapshot() if return_snapshot else None

        t_wall_start = time.perf_counter()

        # ---------------------------------------------------------------------
        # BƯỚC 1: Cập nhật thời gian mô phỏng & đồng hồ phục vụ tại bàn (5.0 s)
        # ---------------------------------------------------------------------
        self.tick_count += 1
        self.sim_time = round(self.sim_time + self.dt, 6)

        if not self.robots_halted:
            for rid in self.fleet.get_sorted_robot_ids():
                robot = self.fleet.robots[rid]
                if robot.mode == RobotMode.AUTO and robot.status == RobotStatus.SERVING:
                    robot.serving_elapsed = round(robot.serving_elapsed + self.dt, 6)
                    if robot.serving_elapsed >= config.SERVING_DURATION - 1e-9:
                        self._complete_serving_and_start_return(rid)

        # ---------------------------------------------------------------------
        # BƯỚC 2: Phân công các đơn PENDING (FIFO + Robot IDLE có đường ngắn nhất)
        # ---------------------------------------------------------------------
        if not self.robots_halted:
            new_assignments = self.scheduler.assign_pending(
                self.fleet, self.orders, self.restaurant, self.sim_time
            )
            for oid, rid in new_assignments:
                rob = self.fleet.robots[rid]
                rob.status = RobotStatus.TO_TABLE
                self.orders.mark_in_progress(oid)

        # ---------------------------------------------------------------------
        # BƯỚC 3: Dự kiến chuyển động của 6 người di chuyển (DynamicObstacle)
        # ---------------------------------------------------------------------
        person_proposals: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        person_velocities_next: dict[str, np.ndarray] = {}
        people = self.restaurant.get_dynamic_obstacles()

        # Khi người cần lập lại tuyến (do chờ chắn đường), cung cấp mặt nạ ô có robot đang đứng
        robot_cells_on_person_grid = self._build_robot_cells_for_people()
        for person in people:
            p0 = person.position.copy()
            temp_mask = robot_cells_on_person_grid if person.current_path is None else None
            p1, vel = person.propose_step(self.dt, self.person_planner, temp_blocked=temp_mask)
            person_proposals[person.person_id] = (p0, p1, person.radius)
            person_velocities_next[person.person_id] = vel

        # ---------------------------------------------------------------------
        # BƯỚC 4: Quét LiDAR cho mọi robot từ CÙNG MỘT SNAPSHOT môi trường đầu tick
        # ---------------------------------------------------------------------
        env_snapshot = {
            "static_obstacles": self._static_obstacles_tuple,
            "dynamic_obstacles": people,
            "robots": list(self.fleet.robots.values()),
        }
        for rid in self.fleet.get_sorted_robot_ids():
            robot = self.fleet.robots[rid]
            lidar = self.fleet.lidars[rid]
            scan = lidar.scan(
                robot_pose=robot.pose,
                robot_id=rid,
                snapshot=env_snapshot,
                sim_time=self.sim_time,
            )
            self.fleet.latest_scans[rid] = scan

        # ---------------------------------------------------------------------
        # BƯỚC 5: Tạo MotionProposal cho từng robot (Auto / Manual / Stop)
        # ---------------------------------------------------------------------
        raw_robot_proposals: dict[str, MotionProposal] = {}
        for rid in self.fleet.get_sorted_robot_ids():
            robot = self.fleet.robots[rid]
            ctrl = self.fleet.controllers[rid]
            scan = self.fleet.latest_scans[rid]

            if self.robots_halted:
                raw_robot_proposals[rid] = robot.build_motion_proposal(0.0, 0.0, dt=self.dt)
            elif robot.mode == RobotMode.MANUAL:
                vl, vr = robot.compute_manual_wheel_velocities(dt=self.dt)
                raw_robot_proposals[rid] = robot.build_motion_proposal(vl, vr, dt=self.dt)
            elif robot.mode == RobotMode.AUTO and robot.status in (
                RobotStatus.ASSIGNED,
                RobotStatus.TO_TABLE,
                RobotStatus.RETURNING,
            ):
                if robot.status == RobotStatus.ASSIGNED:
                    robot.status = RobotStatus.TO_TABLE
                    if robot.current_order_id is not None:
                        self.orders.mark_in_progress(robot.current_order_id)
                raw_robot_proposals[rid] = ctrl.step(
                    robot=robot,
                    lidar_scan=scan,
                    sim_time=self.sim_time,
                    dt=self.dt,
                    checker=self.checker,
                )
            else:
                raw_robot_proposals[rid] = robot.build_motion_proposal(0.0, 0.0, dt=self.dt)

        # ---------------------------------------------------------------------
        # BƯỚC 6, 7 & 8: Kiểm tra va chạm, Giải quyết ưu tiên & Lặp hội tụ cố định
        # ---------------------------------------------------------------------
        self.fleet.update_narrow_zones(self.sim_time)
        approved_rob, approved_per, held_robots, held_people = self.fleet.resolve_conflicts(
            robot_proposals=raw_robot_proposals,
            person_proposals=person_proposals,
            checker=self.checker,
            sim_time=self.sim_time,
            dt=self.dt,
        )
        if held_robots or held_people:
            self.total_conflicts_resolved += len(held_robots) + len(held_people)

        # ---------------------------------------------------------------------
        # BƯỚC 9: Commit pose đồng thời, cập nhật LocalMap & chuyển trạng thái nhiệm vụ
        # ---------------------------------------------------------------------
        for person in people:
            pid = person.person_id
            if pid in held_people:
                person.hold_step(self.dt)
            else:
                _, p_next, _ = approved_per[pid]
                person.commit_step(p_next, person_velocities_next[pid])

        for rid in self.fleet.get_sorted_robot_ids():
            robot = self.fleet.robots[rid]
            prop = approved_rob[rid]
            if rid in held_robots:
                robot.stop()
            else:
                robot.update_pose(prop.v_l, prop.v_r, dt=self.dt)

            # Cập nhật LocalMap từ scan đầu tick và tư thế robot
            scan = self.fleet.latest_scans[rid]
            self.fleet.local_maps[rid].update(scan, robot.pose, sim_time=self.sim_time)

            # Kiểm tra cán đích điểm phục vụ hoặc bãi đỗ nhà bếp
            if not self.robots_halted and robot.mode == RobotMode.AUTO:
                self._check_goal_arrival_transitions(rid)
                if robot.status == RobotStatus.BLOCKED:
                    if rid not in self._blocked_since:
                        self._blocked_since[rid] = self.sim_time
                    elif (self.sim_time - self._blocked_since[rid]) >= config.BLOCKED_TIMEOUT:
                        # Sau khi dừng an toàn đủ chu kỳ 15s, nếu đám đông động đã tản đi thì thử tiếp tục
                        if scan is not None and float(np.min(scan.ranges)) >= 0.70:
                            self._blocked_since.pop(rid, None)
                            self.unblock_robot(rid)
                        else:
                            self._blocked_since[rid] = self.sim_time
                else:
                    self._blocked_since.pop(rid, None)

        self.fleet.update_narrow_zones(self.sim_time)
        self._sync_table_visual_states()

        self.last_tick_wall_ms = (time.perf_counter() - t_wall_start) * 1000.0

        # ---------------------------------------------------------------------
        # BƯỚC 10: Xuất snapshot trạng thái (nếu được yêu cầu trực tiếp; hoặc đọc qua get_snapshot())
        # ---------------------------------------------------------------------
        return self.get_snapshot() if return_snapshot else None

    # -------------------------------------------------------------------------
    # CÁC PHƯƠNG THỨC NỘI BỘ HỖ TRỢ MÁY TRẠNG THÁI & ĐÓNG GÓI SNAPSHOT
    # -------------------------------------------------------------------------
    def _complete_serving_and_start_return(self, robot_id: str) -> None:
        """Hoàn tất 5.0 s phục vụ tại bàn -> đánh dấu đơn SERVED và cho robot quay về bãi đỗ bếp."""
        robot = self.fleet.robots[robot_id]
        ctrl = self.fleet.controllers[robot_id]
        oid = robot.current_order_id
        tid = robot.target_table_id

        if oid is not None:
            self.orders.mark_served(oid, served_duration=robot.serving_elapsed)
        if tid is not None:
            self.restaurant.get_table(tid).service_state = "SERVED"

        robot.current_order_id = None
        robot.target_table_id = None
        robot.serving_elapsed = 0.0
        robot.status = RobotStatus.RETURNING
        robot.stop()
        ctrl.set_goal(robot.parking_pose[:2], robot=robot)

    def _check_goal_arrival_transitions(self, robot_id: str) -> None:
        """Kiểm tra robot đã vào ngưỡng <= 0.15 m tại điểm phục vụ hoặc bãi đỗ bếp hay chưa."""
        robot = self.fleet.robots[robot_id]
        ctrl = self.fleet.controllers[robot_id]

        if robot.status == RobotStatus.TO_TABLE and robot.target_table_id is not None:
            service_pt = self.restaurant.get_service_point(robot.target_table_id)
            dist = float(math.hypot(float(robot.pose[0] - service_pt[0]), float(robot.pose[1] - service_pt[1])))
            if dist <= config.GOAL_TOLERANCE:
                robot.stop()
                robot.status = RobotStatus.SERVING
                robot.serving_elapsed = 0.0
                ctrl.reset()
                self.restaurant.get_table(robot.target_table_id).service_state = "SERVING"
                if robot.current_order_id is not None:
                    self.orders.mark_in_progress(robot.current_order_id)

        elif robot.status == RobotStatus.RETURNING:
            dist_home = float(
                math.hypot(
                    float(robot.pose[0] - robot.parking_pose[0]),
                    float(robot.pose[1] - robot.parking_pose[1]),
                )
            )
            if dist_home <= config.GOAL_TOLERANCE:
                robot.stop()
                robot.status = RobotStatus.IDLE
                robot.goal_xy = None
                robot.global_path = None
                ctrl.reset()

    def _rebind_goal_for_resumed_robot(self, robot_id: str) -> None:
        """Lập lại đường đi toàn cục từ tư thế hiện tại khi robot quay lại AUTO từ MANUAL/StopAll."""
        robot = self.fleet.robots[robot_id]
        ctrl = self.fleet.controllers[robot_id]

        if robot.status in (RobotStatus.ASSIGNED, RobotStatus.TO_TABLE) and robot.target_table_id is not None:
            service_pt = self.restaurant.get_service_point(robot.target_table_id)
            ctrl.set_goal(service_pt, robot=robot)
        elif robot.status == RobotStatus.SERVING and robot.target_table_id is not None:
            service_pt = self.restaurant.get_service_point(robot.target_table_id)
            dist = float(math.hypot(float(robot.pose[0] - service_pt[0]), float(robot.pose[1] - service_pt[1])))
            if dist > config.GOAL_TOLERANCE:
                # Nếu người dùng đã lái Manual đưa robot rời khỏi điểm phục vụ -> quay lại bàn trước!
                robot.status = RobotStatus.TO_TABLE
                ctrl.set_goal(service_pt, robot=robot)
        elif robot.status == RobotStatus.RETURNING:
            ctrl.set_goal(robot.parking_pose[:2], robot=robot)

    def _build_robot_cells_for_people(self) -> set[tuple[int, int]]:
        """Tạo tập ô tạm thời quanh các robot để người đi bộ tự vòng tránh robot đang đỗ/phục vụ."""
        blocked: set[tuple[int, int]] = set()
        rad = config.ROBOT_BOUNDING_RADIUS + config.PERSON_RADIUS + 0.05
        cell_span = int(math.ceil(rad / self.person_grid.grid_res))
        for rob in self.fleet.robots.values():
            rc, cc = self.person_grid.world_to_grid(float(rob.pose[0]), float(rob.pose[1]))
            for dr in range(-cell_span, cell_span + 1):
                for dc in range(-cell_span, cell_span + 1):
                    nr, nc = rc + dr, cc + dc
                    if not self.person_grid.in_bounds(nr, nc):
                        continue
                    c_xy = self.person_grid.grid_to_world(nr, nc)
                    if float(math.hypot(float(c_xy[0] - rob.pose[0]), float(c_xy[1] - rob.pose[1]))) <= rad:
                        blocked.add((nr, nc))
        return blocked

    def _sync_table_visual_states(self) -> None:
        """Đồng bộ màu trạng thái của 10 bàn ăn: WAITING (cam), SERVING (tím), SERVED (xanh), IDLE."""
        served_tables = {o.table_id for o in self.orders.orders.values() if o.status == OrderStatus.SERVED}
        active_by_table = {o.table_id: o for o in self.orders.get_active_orders()}
        serving_tables = {
            rob.target_table_id
            for rob in self.fleet.robots.values()
            if rob.target_table_id is not None
            and (rob.status == RobotStatus.SERVING or rob.resume_status == RobotStatus.SERVING)
        }

        for tid, table in self.restaurant.tables.items():
            if tid in serving_tables:
                table.service_state = "SERVING"
            elif tid in active_by_table:
                table.service_state = "WAITING"
            elif tid in served_tables:
                table.service_state = "SERVED"
            else:
                table.service_state = "IDLE"

    def get_snapshot(self) -> dict[str, Any]:
        """
        Đóng gói bản chụp trạng thái đầy đủ và tách biệt để GUI chỉ đọc hiển thị (không sửa trực tiếp).
        """
        robots_snap: dict[str, dict[str, Any]] = {}
        total_replans = 0
        total_stops = 0
        blocked_count = 0

        for rid in self.fleet.get_sorted_robot_ids():
            rob = self.fleet.robots[rid]
            ctrl = self.fleet.controllers[rid]
            lmap = self.fleet.local_maps[rid]
            scan = self.fleet.latest_scans.get(rid)
            v_cur, w_cur = rob.current_velocity

            total_replans += ctrl.replan_count
            total_stops += ctrl.stop_count
            if rob.status == RobotStatus.BLOCKED:
                blocked_count += 1

            dwa_traj = (
                ctrl.last_dwa_result.trajectory.copy()
                if ctrl.last_dwa_result is not None
                else np.empty((0, 3), dtype=np.float64)
            )
            robots_snap[rid] = {
                "robot_id": rid,
                "pose": rob.pose.copy(),
                "corners": rob.get_robot_corners(),
                "parking_pose": rob.parking_pose.copy(),
                "v": v_cur,
                "omega": w_cur,
                "v_l": rob.v_l,
                "v_r": rob.v_r,
                "mode": rob.mode,
                "status": rob.status,
                "planner_type": rob.planner_type,
                "color": rob.color,
                "current_order_id": rob.current_order_id,
                "target_table_id": rob.target_table_id,
                "goal_xy": None if rob.goal_xy is None else rob.goal_xy.copy(),
                "serving_elapsed": rob.serving_elapsed,
                "serving_remaining": max(0.0, config.SERVING_DURATION - rob.serving_elapsed)
                if rob.status == RobotStatus.SERVING
                else 0.0,
                "global_path": None if rob.global_path is None else rob.global_path.copy(),
                "trajectory": np.asarray(rob.trajectory, dtype=np.float64)
                if len(rob.trajectory) > 0
                else np.empty((0, 2), dtype=np.float64),
                "dwa_trajectory": dwa_traj,
                "lidar_scan": scan,
                "local_map_static": lmap.get_static_points(),
                "local_map_dynamic": lmap.get_dynamic_points(sim_time=self.sim_time),
                "local_map_static_count": len(lmap.static_cells),
                "planner_stats": ctrl.last_planner_stats,
                "replan_count": ctrl.replan_count,
            }

        people_snap = [
            {
                "person_id": p.person_id,
                "position": p.position.copy(),
                "velocity": p.velocity.copy(),
                "heading": p.heading,
                "radius": p.radius,
            }
            for p in self.restaurant.get_dynamic_obstacles()
        ]

        tables_snap = {
            tid: {
                "table_id": tid,
                "shape": t.shape,
                "center": t.center.copy(),
                "service_point": t.service_point.copy(),
                "service_state": t.service_state,
            }
            for tid, t in self.restaurant.tables.items()
        }

        return {
            "sim_time": self.sim_time,
            "tick_count": self.tick_count,
            "running": self.running,
            "robots_halted": self.robots_halted,
            "selected_robot_id": self.fleet.selected_robot_id,
            "robots": robots_snap,
            "people": people_snap,
            "tables": tables_snap,
            "pending_orders": [o.to_dict() for o in self.orders.get_pending_orders()],
            "active_orders": [o.to_dict() for o in self.orders.get_active_orders()],
            "served_orders": [o.to_dict() for o in self.orders.get_served_history()],
            "stats": {
                "num_robots": len(robots_snap),
                "pending_count": len(self.orders.pending_queue),
                "served_count": len(self.orders.get_served_history()),
                "total_replans": total_replans,
                "total_stops": total_stops,
                "blocked_count": blocked_count,
                "conflicts_resolved": self.total_conflicts_resolved,
                "last_tick_wall_ms": self.last_tick_wall_ms,
            },
            "status_message": self.last_status_message,
        }
