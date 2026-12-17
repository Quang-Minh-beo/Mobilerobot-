"""
Unit Test cho Giai đoạn 5: Quản lý đơn hàng (OrderManager), Lập lịch FIFO (Scheduler)
và Lưu trữ bền vững JSON nguyên tử.

Lưu ý cô lập dữ liệu: Toàn bộ kiểm thử đọc/ghi JSON sử dụng tempfile.TemporaryDirectory()
để không bao giờ ghi đè lên tệp data/orders.json thật của người dùng.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import config
from src.models import OrderStatus, PlannerType, RobotMode, RobotStatus
from src.navigation import NavigationController
from src.occupancy_grid import OccupancyGrid
from src.orders import OrderManager
from src.restaurant import Restaurant
from src.robot import Differential_Robot
from src.scheduler import Scheduler


class TestOrderManagerAndScheduler(unittest.TestCase):
    """Kiểm thử toàn diện bất biến đơn hàng, lập lịch FIFO, retry 2s và khôi phục JSON."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.restaurant = Restaurant()
        cls.grid = OccupancyGrid(
            obstacles=cls.restaurant.get_static_obstacles(),
            width=config.MAP_WIDTH,
            height=config.MAP_HEIGHT,
            grid_res=config.GRID_RESOLUTION,
            inflation_radius=config.ROBOT_INFLATION_RADIUS,
        )

    def _make_robot_pair(
        self,
        robot_id: str,
        pose: tuple[float, float, float],
        planner_type: PlannerType = PlannerType.ASTAR_DWA,
    ) -> tuple[Differential_Robot, NavigationController]:
        rob = Differential_Robot(robot_id, pose, planner_type=planner_type)
        ctrl = NavigationController(robot_id, self.grid)
        return rob, ctrl

    def test_duplicate_table_prevention_and_simultaneous_10_orders(self) -> None:
        """Gọi trùng 1 bàn bị chặn; gọi đồng thời 10 bàn tạo đủ 10 đơn không mất/không trùng."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "orders.json"
            mgr = OrderManager(storage_path=json_path)

            o1 = mgr.create_order("T1")
            self.assertIsNotNone(o1)
            # Gọi lại T1 khi đơn đầu đang PENDING -> phải trả None
            dup = mgr.create_order("T1")
            self.assertIsNone(dup)
            self.assertEqual(len(mgr.get_pending_orders()), 1)

            # Tạo nốt cho T2..T10 -> tổng cộng đúng 10 đơn hoạt động
            for idx in range(2, 11):
                created = mgr.create_order(f"T{idx}")
                self.assertIsNotNone(created)
            self.assertEqual(len(mgr.get_pending_orders()), 10)
            self.assertEqual(len(mgr.get_active_orders()), 10)

    def test_fifo_order_nearest_feasible_robot_and_tie_breaking(self) -> None:
        """
        Kiểm tra:
        1. Đơn tạo trước được xét trước (FIFO).
        2. Chọn robot IDLE có đường khả thi ngắn nhất tới điểm phục vụ.
        3. Khi hai robot có chi phí đường đi bằng nhau, chọn mã ID nhỏ hơn (R1 trước R2).
        4. Robot đang RETURNING không được coi là rảnh để nhận đơn.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = OrderManager(storage_path=Path(tmpdir) / "orders.json")
            sched = Scheduler()

            o_t4 = mgr.create_order("T4", created_at="2026-11-26T05:00:01+00:00")  # Gần cửa phải (26.5, 7.1)
            o_t1 = mgr.create_order("T1", created_at="2026-11-26T05:00:02+00:00")  # Gần cửa trái (3.8, 5.9)
            assert o_t4 is not None and o_t1 is not None

            r1, c1 = self._make_robot_pair("R1", (3.0, 2.2, 1.57))   # Sát cửa trái
            r5, c5 = self._make_robot_pair("R5", (27.0, 2.2, 1.57))  # Sát cửa phải
            r_ret, c_ret = self._make_robot_pair("R3", (26.0, 6.0, 1.57))
            r_ret.status = RobotStatus.RETURNING  # Rất gần T4 nhưng đang RETURNING -> BẬN!

            assigned = sched.assign_pending([(r1, c1), (r5, c5), (r_ret, c_ret)], mgr, self.restaurant, sim_time=0.0)
            # Đơn tạo trước (o_t4) phải được xét đầu tiên và giao cho R5 (gần T4 hơn R1; R3 bận);
            # đơn thứ hai (o_t1) giao cho R1!
            self.assertEqual(assigned, [(o_t4.order_id, "R5"), (o_t1.order_id, "R1")])
            self.assertIsNone(r_ret.current_order_id)

            # Kiểm tra phá hòa theo ID nhỏ hơn khi hai robot đứng cùng vị trí hợp lệ
            mgr2 = OrderManager(storage_path=Path(tmpdir) / "orders_tie.json")
            o_tie = mgr2.create_order("T2")
            assert o_tie is not None
            ra, ca = self._make_robot_pair("R2", (9.0, 2.2, 1.57))
            rb, cb = self._make_robot_pair("R1", (9.0, 2.2, 1.57))
            res_tie = sched.assign_pending([(ra, ca), (rb, cb)], mgr2, self.restaurant, sim_time=1.0)
            self.assertEqual(res_tie, [(o_tie.order_id, "R1")])

    def test_unreachable_order_retries_after_2s_without_blocking_queue(self) -> None:
        """Đơn đầu tạm thời bị bít đường phải đặt retry +2.0s và cho phép phân công ngay đơn kế tiếp."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = OrderManager(storage_path=Path(tmpdir) / "orders.json")
            sched = Scheduler(retry_interval=2.0)

            o1 = mgr.create_order("T1", created_at="2026-11-26T05:10:00+00:00")
            o2 = mgr.create_order("T4", created_at="2026-11-26T05:10:01+00:00")
            assert o1 is not None and o2 is not None

            r1, c1 = self._make_robot_pair("R1", (21.0, 2.2, 1.57))

            # Chặn kín quanh điểm phục vụ T1 (3.8, 5.9)
            tr, tc = self.grid.world_to_grid(3.8, 5.9)
            ring_t1 = {
                (tr + dr, tc + dc)
                for dr in range(-2, 3)
                for dc in range(-2, 3)
            }

            # Tại t = 10.0s: o1 không có đường -> hẹn retry tại 12.0s; o2 vẫn được gán cho R1!
            assigned = sched.assign_pending([(r1, c1)], mgr, self.restaurant, sim_time=10.0, temp_blocked=ring_t1)
            self.assertEqual(assigned, [(o2.order_id, "R1")])
            self.assertEqual(o1.status, OrderStatus.PENDING)
            self.assertAlmostEqual(o1.next_retry_sim_time, 12.0, places=9)

            # Thêm robot rảnh R2: tại t = 11.5s (< 12.0s) o1 chưa tới hạn retry ngay cả khi gỡ chặn
            r2, c2 = self._make_robot_pair("R2", (3.0, 2.2, 1.57))
            early = sched.assign_pending([(r2, c2)], mgr, self.restaurant, sim_time=11.5, temp_blocked=None)
            self.assertEqual(early, [])

            # Tại t = 12.0s: đã đủ 2.0s retry và đường đã thoáng -> phân công thành công cho R2!
            retried = sched.assign_pending([(r2, c2)], mgr, self.restaurant, sim_time=12.0, temp_blocked=None)
            self.assertEqual(retried, [(o1.order_id, "R2")])

    def test_cancellation_rule_and_5_second_serving_requirement(self) -> None:
        """Chỉ hủy được đơn PENDING; chỉ đánh dấu SERVED khi đủ 5.0 s mô phỏng."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = OrderManager(storage_path=Path(tmpdir) / "orders.json")
            o_pend = mgr.create_order("T5")
            o_work = mgr.create_order("T6")
            assert o_pend is not None and o_work is not None

            self.assertTrue(mgr.cancel_order(o_pend.order_id))
            self.assertEqual(o_pend.status, OrderStatus.CANCELLED)

            self.assertTrue(mgr.mark_assigned(o_work.order_id, "R2"))
            # Đơn đã ASSIGNED không được phép hủy
            self.assertFalse(mgr.cancel_order(o_work.order_id))
            self.assertTrue(mgr.mark_in_progress(o_work.order_id))
            self.assertFalse(mgr.cancel_order(o_work.order_id))

            # Mới phục vụ 4.9 s (< 5.0 s) -> chưa được chuyển sang SERVED
            self.assertFalse(mgr.mark_served(o_work.order_id, served_duration=4.9))
            self.assertEqual(o_work.status, OrderStatus.IN_PROGRESS)

            # Đủ 5.0 s -> chuyển SERVED thành công và ghi served_at
            self.assertTrue(mgr.mark_served(o_work.order_id, served_duration=5.0))
            self.assertEqual(o_work.status, OrderStatus.SERVED)
            self.assertIsNotNone(o_work.served_at)
            # Sau khi SERVED, bàn T6 có thể tạo đơn gọi mới hợp lệ
            self.assertIsNotNone(mgr.create_order("T6"))

    def test_atomic_json_restart_recovery_and_corrupt_file_protection(self) -> None:
        """
        Kiểm tra:
        1. Khởi động lại khi có đơn ở PENDING, ASSIGNED, IN_PROGRESS, SERVED -> đưa các đơn
           chưa hoàn thành về PENDING (giữ nguyên order_id & created_at) và bảo toàn lịch sử SERVED.
        2. Khi file JSON bị hỏng cú pháp, hệ thống báo lỗi rõ và tuyệt đối KHÔNG âm thầm ghi đè.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "orders.json"
            mgr = OrderManager(storage_path=json_path)

            o1 = mgr.create_order("T1", created_at="2026-11-26T04:00:01+00:00")
            o2 = mgr.create_order("T2", created_at="2026-11-26T04:00:02+00:00")
            o3 = mgr.create_order("T3", created_at="2026-11-26T04:00:03+00:00")
            o4 = mgr.create_order("T4", created_at="2026-11-26T04:00:04+00:00")
            assert o1 and o2 and o3 and o4

            mgr.mark_assigned(o1.order_id, "R1")
            mgr.mark_in_progress(o1.order_id)
            mgr.mark_served(o1.order_id, served_duration=5.0)  # Đã xong

            mgr.mark_assigned(o2.order_id, "R2")
            mgr.mark_in_progress(o2.order_id)  # Đang TO_TABLE / SERVING dở dang

            mgr.mark_assigned(o3.order_id, "R3")  # Vừa mới ASSIGNED
            # o4 đang PENDING

            # Mô phỏng tắt đột ngột và khởi động lại ứng dụng mới đọc cùng tệp JSON
            restarted = OrderManager(storage_path=json_path, auto_load=True, recover_on_load=True)
            self.assertIsNone(restarted.load_error)

            served_hist = restarted.get_served_history()
            self.assertEqual([o.order_id for o in served_hist], [o1.order_id])

            pending_after = restarted.get_pending_orders()
            # Ba đơn chưa hoàn thành (o2, o3, o4) phải về PENDING theo đúng thứ tự FIFO ban đầu!
            self.assertEqual([o.order_id for o in pending_after], [o2.order_id, o3.order_id, o4.order_id])
            self.assertTrue(all(o.assigned_robot_id is None for o in pending_after))
            self.assertEqual(pending_after[0].created_at, "2026-11-26T04:00:02+00:00")

            # Mô phỏng file JSON bị hỏng -> không được phép âm thầm ghi đè xóa nội dung gốc!
            corrupt_path = Path(tmpdir) / "corrupt_orders.json"
            corrupt_content = "{ invalid json content !!! "
            corrupt_path.write_text(corrupt_content, encoding="utf-8")

            bad_mgr = OrderManager(storage_path=corrupt_path, auto_load=True)
            self.assertIsNotNone(bad_mgr.load_error)
            self.assertTrue(bad_mgr.persistence_locked_due_to_corrupt_file)

            # Thử tạo đơn trong runtime khi đang bị khóa -> file hỏng trên đĩa vẫn nguyên vẹn 100%
            bad_mgr.create_order("T9")
            self.assertEqual(corrupt_path.read_text(encoding="utf-8"), corrupt_content)

            # Chỉ khi gọi sao lưu tường minh thì mới tạo bản .corrupt.bak và mở khóa lưu an toàn
            bak_path = bad_mgr.backup_and_unlock_corrupt_file()
            self.assertIsNotNone(bak_path)
            assert bak_path is not None
            self.assertEqual(bak_path.read_text(encoding="utf-8"), corrupt_content)


if __name__ == "__main__":
    unittest.main()
