"""
Các kiểu dữ liệu dùng chung (Enum & Dataclass) làm hợp đồng giao tiếp giữa các module.

Quy tắc:
- Không lưu trực tiếp mảng NumPy hoặc Matplotlib Artist khi xuất sang JSON.
- Giữ rõ ranh giới dữ liệu cảm biến thật và siêu dữ liệu hỗ trợ từ mô phỏng.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np


class RobotMode(str, Enum):
    """Chế độ điều khiển của từng robot."""

    MANUAL = "MANUAL"
    AUTO = "AUTO"


class RobotStatus(str, Enum):
    """Tám trạng thái nhiệm vụ chuẩn của robot theo thiết kế."""

    IDLE = "IDLE"
    ASSIGNED = "ASSIGNED"
    TO_TABLE = "TO_TABLE"
    SERVING = "SERVING"
    RETURNING = "RETURNING"
    MANUAL = "MANUAL"
    PAUSED = "PAUSED"
    BLOCKED = "BLOCKED"


class OrderStatus(str, Enum):
    """Năm trạng thái vòng đời của một đơn yêu cầu phục vụ bàn."""

    PENDING = "PENDING"
    ASSIGNED = "ASSIGNED"
    IN_PROGRESS = "IN_PROGRESS"
    SERVED = "SERVED"
    CANCELLED = "CANCELLED"


class PlannerType(str, Enum):
    """Hai tổ hợp quy hoạch đường đi bắt buộc của hệ thống."""

    ASTAR_DWA = "ASTAR_DWA"
    DIJKSTRA_DWA = "DIJKSTRA_DWA"


@dataclass
class Order:
    """Bản ghi yêu cầu phục vụ tại một bàn ăn (hỗ trợ tuần tự hóa JSON sạch)."""

    order_id: str
    table_id: str
    created_at: str  # Chuỗi thời gian UTC ISO-8601
    assigned_robot_id: Optional[str] = None
    status: OrderStatus = OrderStatus.PENDING
    served_at: Optional[str] = None
    # Trường nội bộ phục vụ cơ chế retry 2s trong runtime (không ghi vào JSON)
    next_retry_sim_time: float = field(default=0.0, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển đổi sang dictionary thuần JSON (Enum lưu dạng chuỗi)."""
        return {
            "order_id": self.order_id,
            "table_id": self.table_id,
            "created_at": self.created_at,
            "assigned_robot_id": self.assigned_robot_id,
            "status": self.status.value,
            "served_at": self.served_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Order:
        """Khôi phục đối tượng Order từ dictionary đọc từ JSON và kiểm tra trường bắt buộc."""
        required_keys = {"order_id", "table_id", "created_at", "assigned_robot_id", "status", "served_at"}
        missing = required_keys - set(data.keys())
        if missing:
            raise ValueError(f"Bản ghi Order thiếu trường bắt buộc: {sorted(missing)}")
        return cls(
            order_id=str(data["order_id"]),
            table_id=str(data["table_id"]),
            created_at=str(data["created_at"]),
            assigned_robot_id=None if data["assigned_robot_id"] is None else str(data["assigned_robot_id"]),
            status=OrderStatus(str(data["status"])),
            served_at=None if data["served_at"] is None else str(data["served_at"]),
        )


@dataclass
class LidarScan:
    """
    Kết quả một lần quét LiDAR 360 độ của một robot.

    Lưu ý kỹ thuật: hit_types, hit_ids và hit_velocities là siêu dữ liệu bổ trợ từ
    trình mô phỏng (chỉ cung cấp cho các tia thực sự trúng vật thể) nhằm tách lớp
    tĩnh/động trong LocalMap và dự báo ngắn hạn trong DWA, không phải đầu ra thô của LiDAR thật.
    """

    angles: np.ndarray          # Shape (N,), góc tương đối trong Robot Frame (rad)
    ranges: np.ndarray          # Shape (N,), khoảng cách đo (m)
    hit_mask: np.ndarray        # Shape (N,) bool, True nếu tia thực sự trúng vật cản
    points_world: np.ndarray    # Shape (N, 2), tọa độ đầu mút tia trong World Frame
    points_robot: np.ndarray    # Shape (N, 2), tọa độ đầu mút tia trong Robot Frame
    hit_types: list[str]        # Loại đối tượng trúng: "none" | "static" | "person" | "robot"
    hit_ids: list[Optional[str]]
    hit_velocities: np.ndarray  # Shape (N, 2), vận tốc (vx, vy) của vật thể trúng trong World Frame
    timestamp: float            # Thời điểm quét theo thời gian mô phỏng (s)


@dataclass
class MotionProposal:
    """Đề xuất chuyển động trong một tick của robot trước khi kiểm tra va chạm đồng thời."""

    robot_id: str
    v_l: float                  # Vận tốc dài dự kiến tại vành bánh trái (m/s)
    v_r: float                  # Vận tốc dài dự kiến tại vành bánh phải (m/s)
    current_pose: np.ndarray    # Shape (3,) [x, y, theta] đầu tick
    predicted_pose: np.ndarray  # Shape (3,) [x', y', theta'] cuối tick
    tick_trajectory: np.ndarray # Shape (M, 3) các điểm nội suy dọc bước chuyển động trong tick
    is_stop: bool = False


@dataclass
class DWAResult:
    """Kết quả đánh giá và chọn vận tốc của bộ lập kế hoạch cục bộ DWA."""

    v: float                    # Vận tốc dài thân robot được chọn (m/s)
    omega: float                # Vận tốc góc thân robot được chọn (rad/s)
    trajectory: np.ndarray      # Quỹ đạo dự đoán của ứng viên tốt nhất, shape (K, 3)
    score: float                # Tổng điểm đánh giá trong [0, 1]
    is_safe: bool               # Cờ xác nhận tìm được ít nhất 1 quỹ đạo an toàn
    stop_reason: str = ""       # Lý do dừng nếu không có quỹ đạo an toàn hoặc đã tới đích
    goal_score: float = 0.0
    clearance_score: float = 0.0
    speed_score: float = 0.0


@dataclass
class PlannerStats:
    """Thống kê thực thi của thuật toán lập đường toàn cục (A* hoặc Dijkstra)."""

    planner_name: str
    elapsed_time: float   # Thời gian chạy thực tế (giây)
    expanded_nodes: int   # Số ô lưới đã mở rộng (pop hợp lệ khỏi heap)
    path_cost: float      # Tổng chi phí tích lũy trên lưới (mét)
    path_length: float    # Tổng chiều dài hình học đường đi (mét)
    success: bool
    message: str = ""
