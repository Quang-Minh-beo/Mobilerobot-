"""
Quản lý đơn yêu cầu phục vụ bàn ăn (OrderManager) và lưu trữ bền vững bằng JSON nguyên tử.

Quy tắc nghiệp vụ bắt buộc:
1. Chống trùng đơn: mỗi bàn (T1..T10) chỉ có tối đa 01 đơn hoạt động (PENDING / ASSIGNED / IN_PROGRESS).
2. Năm trạng thái đơn: PENDING, ASSIGNED, IN_PROGRESS, SERVED, CANCELLED.
   - Chỉ cho phép hủy đơn khi đang ở trạng thái PENDING.
   - Chỉ đánh dấu SERVED khi robot đã đến đúng điểm phục vụ và hoàn tất đủ 5.0 s thời gian mô phỏng.
3. Thời gian tạo (created_at) và hoàn thành (served_at) lưu chuẩn UTC ISO-8601; Enum lưu dạng chuỗi;
   tuyệt đối không tuần tự hóa mảng NumPy hay đối tượng Matplotlib vào JSON.
4. Lưu trữ JSON có schema_version = 1 bằng phép ghi nguyên tử (ghi file tạm + flush + fsync + os.replace).
5. Bảo vệ dữ liệu khi file JSON bị hỏng: báo lỗi rõ ràng và KHÓA ghi đè tự động để không âm thầm xóa mất file gốc.
6. Khôi phục khi khởi động lại (Restart) hoặc Reset phiên: mọi đơn chưa hoàn thành (ASSIGNED / IN_PROGRESS)
   tự động đưa về PENDING, xóa assigned_robot_id, giữ nguyên order_id, created_at (bảo toàn FIFO)
   và giữ nguyên toàn bộ lịch sử đơn SERVED / CANCELLED.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
from typing import Any, Iterable, Optional

import config
from src.models import Order, OrderStatus

logger = logging.getLogger(__name__)


def utc_now_iso() -> str:
    """Sinh dấu thời gian UTC theo định dạng chuẩn ISO-8601."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class OrderManager:
    """Bộ quản lý vòng đời đơn hàng, hàng đợi chờ FIFO và lưu trữ JSON nguyên tử."""

    ACTIVE_STATUSES: frozenset[OrderStatus] = frozenset(
        {OrderStatus.PENDING, OrderStatus.ASSIGNED, OrderStatus.IN_PROGRESS}
    )

    def __init__(
        self,
        storage_path: Optional[Path | str] = config.ORDERS_JSON_PATH,
        valid_table_ids: Optional[Iterable[str]] = None,
        auto_load: bool = True,
        recover_on_load: bool = True,
    ) -> None:
        self.storage_path: Optional[Path] = None if storage_path is None else Path(storage_path)
        self.schema_version: int = config.ORDERS_SCHEMA_VERSION
        self.valid_table_ids: set[str] = (
            {str(t["id"]) for t in config.TABLES_CONFIG}
            if valid_table_ids is None
            else {str(tid) for tid in valid_table_ids}
        )

        self.orders: dict[str, Order] = {}
        self.pending_queue: deque[str] = deque()
        self.next_order_seq: int = 1

        self.last_message: str = ""
        self.load_error: Optional[str] = None
        # Cờ khóa ghi đè khi phát hiện file JSON trên đĩa bị hỏng cú pháp/schema
        self.persistence_locked_due_to_corrupt_file: bool = False

        if auto_load and self.storage_path is not None and self.storage_path.exists():
            self.load_json(recover_unfinished=recover_on_load)

    # -------------------------------------------------------------------------
    # KIỂM TRA BẤT BIẾN & TRUY VẤN ĐƠN HÀNG
    # -------------------------------------------------------------------------
    def get_active_order_for_table(self, table_id: str) -> Optional[Order]:
        """Trả về đơn đang hoạt động của bàn table_id (nếu có)."""
        tid = str(table_id)
        for order in self.orders.values():
            if order.table_id == tid and order.status in self.ACTIVE_STATUSES:
                return order
        return None

    def has_active_order(self, table_id: str) -> bool:
        """Kiểm tra bàn ăn đã có đơn đang hoạt động (PENDING / ASSIGNED / IN_PROGRESS) chưa."""
        return self.get_active_order_for_table(table_id) is not None

    def get_active_order_for_robot(self, robot_id: str) -> Optional[Order]:
        """Trả về đơn đang được gán cho robot_id (nếu có)."""
        rid = str(robot_id)
        for order in self.orders.values():
            if order.assigned_robot_id == rid and order.status in (
                OrderStatus.ASSIGNED,
                OrderStatus.IN_PROGRESS,
            ):
                return order
        return None

    def get_order(self, order_id: str) -> Optional[Order]:
        """Tra cứu đơn theo mã order_id."""
        return self.orders.get(str(order_id))

    def get_pending_orders(self) -> list[Order]:
        """Danh sách các đơn PENDING theo đúng thứ tự hàng đợi FIFO."""
        result: list[Order] = []
        for oid in self.pending_queue:
            order = self.orders.get(oid)
            if order is not None and order.status == OrderStatus.PENDING:
                result.append(order)
        return result

    def get_active_orders(self) -> list[Order]:
        """Danh sách toàn bộ các đơn đang hoạt động (sắp xếp theo thời điểm tạo)."""
        active = [o for o in self.orders.values() if o.status in self.ACTIVE_STATUSES]
        active.sort(key=lambda o: (o.created_at, o.order_id))
        return active

    def get_served_history(self) -> list[Order]:
        """Danh sách lịch sử các đơn đã phục vụ thành công (SERVED)."""
        served = [o for o in self.orders.values() if o.status == OrderStatus.SERVED]
        served.sort(key=lambda o: (o.served_at or o.created_at, o.order_id))
        return served

    # -------------------------------------------------------------------------
    # VÒNG ĐỜI ĐƠN HÀNG (TẠO / PHÂN CÔNG / PHỤC VỤ / HỦY / XẾP LẠI HÀNG ĐỢI)
    # -------------------------------------------------------------------------
    def create_order(
        self,
        table_id: str,
        created_at: Optional[str] = None,
    ) -> Optional[Order]:
        """
        Tạo đơn gọi phục vụ mới cho bàn table_id.
        - Từ chối và trả về None nếu mã bàn không hợp lệ hoặc bàn đã có đơn hoạt động.
        """
        tid = str(table_id)
        if tid not in self.valid_table_ids:
            self.last_message = f"Mã bàn không hợp lệ: {tid}"
            return None

        existing = self.get_active_order_for_table(tid)
        if existing is not None:
            self.last_message = f"Bàn {tid} đã có đơn đang hoạt động ({existing.order_id})."
            return None

        order_id = f"ORD-{self.next_order_seq:04d}"
        while order_id in self.orders:
            self.next_order_seq += 1
            order_id = f"ORD-{self.next_order_seq:04d}"
        self.next_order_seq += 1

        ts = utc_now_iso() if created_at is None else str(created_at)
        order = Order(
            order_id=order_id,
            table_id=tid,
            created_at=ts,
            assigned_robot_id=None,
            status=OrderStatus.PENDING,
            served_at=None,
            next_retry_sim_time=0.0,
        )
        self.orders[order_id] = order
        self._insert_pending_sorted(order_id)
        self.last_message = f"Đã tạo đơn {order_id} cho bàn {tid}."
        self.save_json()
        return order

    def _insert_pending_sorted(self, order_id: str) -> None:
        """Chèn mã đơn vào deque chờ sao cho luôn bảo toàn thứ tự FIFO theo (created_at, order_id)."""
        if order_id in self.pending_queue:
            return
        self.pending_queue.append(order_id)
        # Duy trì thứ tự chuẩn nếu nạp/xếp lại các đơn có dấu thời gian khác nhau
        ordered_ids = sorted(
            self.pending_queue,
            key=lambda oid: (self.orders[oid].created_at, oid),
        )
        self.pending_queue.clear()
        self.pending_queue.extend(ordered_ids)

    def cancel_order(self, order_id: str) -> bool:
        """
        Hủy đơn hàng theo yêu cầu người dùng.
        Quy tắc bắt buộc: CHỈ được phép hủy khi đơn đang ở trạng thái PENDING.
        """
        oid = str(order_id)
        order = self.orders.get(oid)
        if order is None:
            self.last_message = f"Không tìm thấy đơn {oid}."
            return False
        if order.status != OrderStatus.PENDING:
            self.last_message = f"Chỉ được hủy đơn PENDING (trạng thái hiện tại của {oid}: {order.status.value})."
            return False

        order.status = OrderStatus.CANCELLED
        order.assigned_robot_id = None
        if oid in self.pending_queue:
            self.pending_queue.remove(oid)
        self.last_message = f"Đã hủy đơn {oid}."
        self.save_json()
        return True

    def mark_assigned(self, order_id: str, robot_id: str) -> bool:
        """Gán đơn PENDING cho một robot rảnh (đảm bảo robot chưa giữ nhiệm vụ khác)."""
        oid = str(order_id)
        rid = str(robot_id)
        order = self.orders.get(oid)
        if order is None or order.status != OrderStatus.PENDING:
            return False
        if self.get_active_order_for_robot(rid) is not None:
            return False

        order.status = OrderStatus.ASSIGNED
        order.assigned_robot_id = rid
        order.next_retry_sim_time = 0.0
        if oid in self.pending_queue:
            self.pending_queue.remove(oid)
        self.save_json()
        return True

    def mark_in_progress(self, order_id: str) -> bool:
        """Chuyển trạng thái đơn sang IN_PROGRESS khi robot bắt đầu di chuyển tới bàn hoặc đang phục vụ."""
        oid = str(order_id)
        order = self.orders.get(oid)
        if order is None or order.status not in (OrderStatus.ASSIGNED, OrderStatus.IN_PROGRESS):
            return False
        if order.status != OrderStatus.IN_PROGRESS:
            order.status = OrderStatus.IN_PROGRESS
            self.save_json()
        return True

    def mark_served(
        self,
        order_id: str,
        served_duration: Optional[float] = None,
        served_at: Optional[str] = None,
    ) -> bool:
        """
        Đánh dấu đơn đã hoàn thành phục vụ (SERVED).
        Bắt buộc kiểm tra thời gian phục vụ tích lũy >= 5.0 s mô phỏng (nếu cung cấp served_duration).
        """
        oid = str(order_id)
        order = self.orders.get(oid)
        if order is None or order.status not in (OrderStatus.ASSIGNED, OrderStatus.IN_PROGRESS):
            return False
        if served_duration is not None and float(served_duration) < config.SERVING_DURATION - 1e-9:
            self.last_message = (
                f"Chưa đủ thời gian phục vụ ({served_duration:.2f}s < {config.SERVING_DURATION:.1f}s)."
            )
            return False

        order.status = OrderStatus.SERVED
        order.served_at = utc_now_iso() if served_at is None else str(served_at)
        self.last_message = f"Đơn {oid} (bàn {order.table_id}) đã phục vụ hoàn tất."
        self.save_json()
        return True

    def requeue_single_order(self, order_id: str, save: bool = True) -> bool:
        """Đưa một đơn chưa hoàn thành trở lại hàng đợi PENDING (giữ nguyên order_id & created_at)."""
        oid = str(order_id)
        order = self.orders.get(oid)
        if order is None or order.status not in self.ACTIVE_STATUSES:
            return False

        order.status = OrderStatus.PENDING
        order.assigned_robot_id = None
        order.next_retry_sim_time = 0.0
        self._insert_pending_sorted(oid)
        if save:
            self.save_json()
        return True

    def requeue_unfinished_orders(self, save: bool = True) -> list[str]:
        """
        Đưa tất cả các đơn chưa hoàn thành (ASSIGNED, IN_PROGRESS, PENDING) về lại trạng thái PENDING,
        xóa liên kết robot nhưng GIỮ NGUYÊN order_id, created_at và toàn bộ lịch sử đơn SERVED.
        """
        requeued_ids: list[str] = []
        self.pending_queue.clear()

        active_orders = [o for o in self.orders.values() if o.status in self.ACTIVE_STATUSES]
        active_orders.sort(key=lambda o: (o.created_at, o.order_id))

        for order in active_orders:
            order.status = OrderStatus.PENDING
            order.assigned_robot_id = None
            order.next_retry_sim_time = 0.0
            self.pending_queue.append(order.order_id)
            requeued_ids.append(order.order_id)

        if save:
            self.save_json()
        return requeued_ids

    # -------------------------------------------------------------------------
    # LƯU TRỮ JSON CÓ PHIÊN BẢN, GHI NGUYÊN TỬ VÀ XỬ LÝ FILE LỖI AN TOÀN
    # -------------------------------------------------------------------------
    def to_payload(self) -> dict[str, Any]:
        """Đóng gói toàn bộ dữ liệu đơn hàng thành dictionary chuẩn JSON."""
        ordered_list = sorted(self.orders.values(), key=lambda o: (o.created_at, o.order_id))
        return {
            "schema_version": self.schema_version,
            "next_order_seq": self.next_order_seq,
            "orders": [o.to_dict() for o in ordered_list],
        }

    def save_json(self, target_path: Optional[Path | str] = None) -> bool:
        """
        Lưu trạng thái đơn hàng xuống đĩa bằng phép ghi nguyên tử (tmp file + fsync + os.replace).
        Nếu trước đó phát hiện file JSON gốc bị hỏng, từ chối ghi đè âm thầm để bảo vệ dữ liệu gốc.
        """
        path = self.storage_path if target_path is None else Path(target_path)
        if path is None:
            return False

        if self.persistence_locked_due_to_corrupt_file and target_path is None:
            logger.error(
                "Từ chối ghi đè %s do file gốc bị lỗi định dạng chưa được sao lưu/khôi phục.",
                path,
            )
            return False

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        payload = self.to_payload()

        try:
            serialized = json.dumps(payload, ensure_ascii=False, indent=2)
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
            return True
        except OSError as exc:
            logger.error("Lỗi khi lưu JSON nguyên tử tới %s: %s", path, exc)
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            return False

    def load_json(
        self,
        source_path: Optional[Path | str] = None,
        recover_unfinished: bool = True,
    ) -> bool:
        """
        Nạp dữ liệu đơn hàng từ file JSON và kiểm tra nghiêm ngặt schema_version cùng các bất biến.
        - Nếu file hỏng: giữ cờ khóa ghi đè, ghi nhận self.load_error và trả về False (không xóa file).
        - Nếu recover_unfinished=True: tự động đưa các đơn dở dang về PENDING giữ đúng thứ tự FIFO.
        """
        path = self.storage_path if source_path is None else Path(source_path)
        if path is None or not path.exists():
            self.load_error = None
            return True

        try:
            raw_text = path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            if not isinstance(data, dict):
                raise ValueError("Gốc tài liệu JSON phải là một object (dict).")

            version = data.get("schema_version")
            if version != self.schema_version:
                raise ValueError(
                    f"schema_version không khớp: nhận {version!r}, kỳ vọng {self.schema_version}."
                )

            raw_orders = data.get("orders")
            if not isinstance(raw_orders, list):
                raise ValueError("Trường 'orders' phải là một danh sách (list).")

            parsed_orders: dict[str, Order] = {}
            active_tables_seen: set[str] = set()
            max_seq_found = 0

            for item in raw_orders:
                if not isinstance(item, dict):
                    raise ValueError("Phần tử trong 'orders' không phải dict.")
                order = Order.from_dict(item)
                if order.table_id not in self.valid_table_ids:
                    raise ValueError(f"Mã bàn trong JSON không hợp lệ: {order.table_id}")
                if order.order_id in parsed_orders:
                    raise ValueError(f"Trùng mã order_id trong JSON: {order.order_id}")
                if order.status in self.ACTIVE_STATUSES:
                    if order.table_id in active_tables_seen:
                        raise ValueError(f"Bàn {order.table_id} có nhiều hơn 1 đơn hoạt động trong JSON.")
                    active_tables_seen.add(order.table_id)

                parsed_orders[order.order_id] = order
                if order.order_id.startswith("ORD-"):
                    suffix = order.order_id[4:]
                    if suffix.isdigit():
                        max_seq_found = max(max_seq_found, int(suffix))

            raw_next_seq = int(data.get("next_order_seq", max_seq_found + 1))
            self.orders = parsed_orders
            self.next_order_seq = max(raw_next_seq, max_seq_found + 1)
            self.pending_queue.clear()

            for order in sorted(self.orders.values(), key=lambda o: (o.created_at, o.order_id)):
                if order.status == OrderStatus.PENDING:
                    self.pending_queue.append(order.order_id)

            self.load_error = None
            self.persistence_locked_due_to_corrupt_file = False

            if recover_unfinished:
                self.requeue_unfinished_orders(save=True)
            return True

        except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            self.load_error = str(exc)
            self.persistence_locked_due_to_corrupt_file = True
            self.last_message = f"Lỗi đọc dữ liệu JSON ({path.name}): {exc}"
            logger.error("Phát hiện file JSON không hợp lệ tại %s: %s", path, exc)
            return False

    def backup_and_unlock_corrupt_file(self) -> Optional[Path]:
        """
        Sao lưu nguyên trạng file JSON bị lỗi sang đuôi .corrupt.bak theo yêu cầu quản trị,
        sau đó mở khóa lưu trữ để hệ thống có thể ghi dữ liệu mới an toàn.
        """
        if self.storage_path is None or not self.storage_path.exists():
            self.persistence_locked_due_to_corrupt_file = False
            self.load_error = None
            return None

        backup_path = self.storage_path.with_suffix(self.storage_path.suffix + ".corrupt.bak")
        shutil.copy2(self.storage_path, backup_path)
        self.persistence_locked_due_to_corrupt_file = False
        self.load_error = None
        self.save_json()
        return backup_path
