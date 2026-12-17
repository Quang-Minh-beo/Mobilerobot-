"""
Bộ lập lịch nhiệm vụ phục vụ bàn ăn theo nguyên tắc FIFO khả thi (Scheduler).

Nguyên lý thuật toán:
1. Duyệt các đơn PENDING theo đúng thứ tự thời gian tạo (FIFO).
2. Với mỗi đơn đủ điều kiện xét (sim_time >= order.next_retry_sim_time):
   - Lọc tập robot thực sự RẢNH: mode == AUTO, status == IDLE và current_order_id is None
     (robot đang RETURNING về bếp vẫn bị coi là bận, tuyệt đối không nhận đơn giữa chừng!).
   - Tính đường đi toàn cục từ vị trí từng robot rảnh tới điểm phục vụ của bàn (service_point)
     bằng bộ lập kế hoạch hiện tại của chính robot đó (A* hoặc Dijkstra).
   - Chọn robot có đường khả thi NGẮN NHẤT; nếu hòa chi phí trong 1e-9 thì chọn ID nhỏ hơn (R1 < R2).
3. Nếu chưa có robot nào tìm được đường khả thi tới bàn của đơn đó:
   - Giữ nguyên đơn ở PENDING, hẹn thử lại sau 2.0 giây mô phỏng (next_retry_sim_time = sim_time + 2.0)
   - TIẾP TỤC xét đơn PENDING kế tiếp trong hàng đợi (tránh chặn đầu hàng đợi - head-of-line blocking).
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

import numpy as np

import config
from src.models import OrderStatus, PlannerStats, PlannerType, RobotMode, RobotStatus
from src.navigation import NavigationController
from src.orders import OrderManager
from src.restaurant import Restaurant
from src.robot import Differential_Robot


def robot_numeric_sort_key(robot_id: str) -> tuple[int, str]:
    """Trích xuất số thứ tự trong mã robot (ví dụ 'R1' -> (1, 'R1')) để phá hòa tất định."""
    match = re.search(r"(\d+)", str(robot_id))
    num = int(match.group(1)) if match else 10**9
    return (num, str(robot_id))


class Scheduler:
    """Bộ lập lịch FIFO kết hợp chọn robot rảnh có đường đi khả thi ngắn nhất."""

    def __init__(self, retry_interval: float = config.ORDER_RETRY_INTERVAL) -> None:
        self.retry_interval: float = float(retry_interval)

    @staticmethod
    def _extract_idle_candidates(
        fleet_or_pairs: Any,
    ) -> list[tuple[Differential_Robot, NavigationController]]:
        """
        Hỗ trợ nhận đầu vào linh hoạt từ FleetManager (Giai đoạn 6) hoặc danh sách/từ điển
        cặp (robot, controller) trong kiểm thử độc lập Giai đoạn 5.
        Chỉ trả về các robot ở chế độ AUTO, trạng thái IDLE và chưa giữ đơn nào.
        """
        pairs: list[tuple[Differential_Robot, NavigationController]] = []

        if hasattr(fleet_or_pairs, "robots") and hasattr(fleet_or_pairs, "controllers"):
            robots_map = fleet_or_pairs.robots
            ctrls_map = fleet_or_pairs.controllers
            for rid, robot in robots_map.items():
                ctrl = ctrls_map.get(rid)
                if ctrl is not None:
                    pairs.append((robot, ctrl))
        elif isinstance(fleet_or_pairs, dict):
            for rid, item in fleet_or_pairs.items():
                if isinstance(item, tuple) and len(item) == 2:
                    pairs.append((item[0], item[1]))
        elif isinstance(fleet_or_pairs, Iterable):
            for item in fleet_or_pairs:
                if isinstance(item, tuple) and len(item) == 2:
                    pairs.append((item[0], item[1]))

        idle_pairs = [
            (r, c)
            for (r, c) in pairs
            if r.mode == RobotMode.AUTO and r.status == RobotStatus.IDLE and r.current_order_id is None
        ]
        idle_pairs.sort(key=lambda rc: robot_numeric_sort_key(rc[0].robot_id))
        return idle_pairs

    def assign_pending(
        self,
        fleet_or_pairs: Any,
        order_manager: OrderManager,
        restaurant: Restaurant,
        sim_time: float,
        temp_blocked: Optional[set[tuple[int, int]]] = None,
    ) -> list[tuple[str, str]]:
        """
        Phân công các đơn PENDING theo thứ tự FIFO cho các robot IDLE có đường khả thi ngắn nhất.
        Trả về danh sách các cặp (order_id, robot_id) vừa được phân công trong tick này.
        """
        now = float(sim_time)
        available = self._extract_idle_candidates(fleet_or_pairs)
        if not available:
            return []

        assignments: list[tuple[str, str]] = []
        pending_snapshot = order_manager.get_pending_orders()

        for order in pending_snapshot:
            if not available:
                break
            if order.status != OrderStatus.PENDING:
                continue
            # Đơn vừa thất bại chưa hết 2.0s chờ retry -> bỏ qua tạm thời, xét đơn tiếp theo
            if now < order.next_retry_sim_time - 1e-9:
                continue

            service_xy = restaurant.get_service_point(order.table_id)

            best_idx = -1
            best_cost = float("inf")
            best_key: tuple[int, str] = (10**9, "")
            best_path: Optional[np.ndarray] = None
            best_stats: Optional[PlannerStats] = None

            for idx, (robot, ctrl) in enumerate(available):
                if robot.planner_type == PlannerType.DIJKSTRA_DWA:
                    path = ctrl.dijkstra.plan(robot.pose[:2], service_xy, temp_blocked=temp_blocked)
                    stats = ctrl.dijkstra.last_stats
                else:
                    path = ctrl.astar.plan(robot.pose[:2], service_xy, temp_blocked=temp_blocked)
                    stats = ctrl.astar.last_stats

                if path is None or not stats.success:
                    continue

                # Ưu tiên chi phí đường đi ngắn nhất; nếu hòa trong 1e-9 thì ưu tiên ID robot nhỏ hơn
                cost = float(stats.path_length if stats.path_length > 0.0 else stats.path_cost)
                r_key = robot_numeric_sort_key(robot.robot_id)
                if (cost < best_cost - 1e-9) or (abs(cost - best_cost) <= 1e-9 and r_key < best_key):
                    best_idx = idx
                    best_cost = cost
                    best_key = r_key
                    best_path = path
                    best_stats = stats

            if best_idx < 0 or best_path is None or best_stats is None:
                # Không có robot rảnh nào tới được bàn này -> đặt lịch thử lại sau 2.0 s và xét đơn kế tiếp
                order.next_retry_sim_time = now + self.retry_interval
                continue

            chosen_robot, chosen_ctrl = available.pop(best_idx)
            if not order_manager.mark_assigned(order.order_id, chosen_robot.robot_id):
                # Khôi phục vào danh sách nếu trạng thái đơn không còn hợp lệ
                available.insert(best_idx, (chosen_robot, chosen_ctrl))
                continue

            chosen_robot.current_order_id = order.order_id
            chosen_robot.target_table_id = order.table_id
            chosen_robot.status = RobotStatus.ASSIGNED
            chosen_robot.resume_status = None
            chosen_robot.serving_elapsed = 0.0
            chosen_ctrl.apply_precomputed_plan(service_xy, best_path, best_stats, chosen_robot)

            table = restaurant.get_table(order.table_id)
            table.service_state = "WAITING"
            assignments.append((order.order_id, chosen_robot.robot_id))

        return assignments

    @staticmethod
    def release_assignment(
        robot: Differential_Robot,
        order_manager: OrderManager,
        controller: Optional[NavigationController] = None,
        restaurant: Optional[Restaurant] = None,
        requeue: bool = True,
    ) -> None:
        """
        Giải phóng nhất quán liên kết nhiệm vụ giữa robot và OrderManager (khi Reset hoặc thu hồi).
        Nếu requeue=True, đơn chưa hoàn thành được trả lại hàng đợi PENDING giữ nguyên thứ tự gốc.
        """
        oid = robot.current_order_id
        tid = robot.target_table_id

        robot.current_order_id = None
        robot.target_table_id = None
        robot.goal_xy = None
        robot.global_path = None
        robot.serving_elapsed = 0.0
        robot.resume_status = None
        robot.status = RobotStatus.IDLE
        robot.stop()

        if controller is not None:
            controller.reset()

        if oid is not None:
            if requeue:
                order_manager.requeue_single_order(oid, save=True)
                if restaurant is not None and tid is not None:
                    restaurant.get_table(tid).service_state = "WAITING"
            else:
                order = order_manager.get_order(oid)
                if order is not None and order.status == OrderStatus.PENDING:
                    order_manager.cancel_order(oid)
                if restaurant is not None and tid is not None:
                    restaurant.get_table(tid).service_state = "IDLE"
