"""
Cấu hình tập trung cho Hệ thống Mô phỏng Robot Tự hành Phục vụ Nhà hàng.

Toàn bộ tọa độ bản đồ 30 x 24 m, kích thước vật cản, ghế, điểm phục vụ, bãi đỗ,
tuyến người di chuyển và tham số động học/thuật toán được quản lý duy nhất tại đây.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

# =============================================================================
# 1. THỜI GIAN MÔ PHỎNG VÀ HẠT GIỐNG TÁI HIỆN (SEED)
# =============================================================================
DT: float = 0.1  # Bước thời gian mô phỏng chuẩn (giây)
DEFAULT_SEED: int = 42  # Seed mặc định phục vụ tái hiện kiểm thử

# =============================================================================
# 2. KÍCH THƯỚC BẢN ĐỒ NHÀ HÀNG (30 x 24 m)
# =============================================================================
MAP_WIDTH: float = 30.0   # Chiều rộng theo trục x (m)
MAP_HEIGHT: float = 24.0  # Chiều cao theo trục y (m)
WALL_THICKNESS: float = 0.2  # Độ dày tường biên và tường ngăn bếp (m)

# Bốn tường biên tách góc không chồng lấn diện tích: (id, x, y, width, height)
PERIMETER_WALLS: list[dict[str, Any]] = [
    {"id": "W_BOTTOM", "category": "wall", "x": 0.0, "y": 0.0, "width": 30.0, "height": 0.2},
    {"id": "W_TOP", "category": "wall", "x": 0.0, "y": 23.8, "width": 30.0, "height": 0.2},
    {"id": "W_LEFT", "category": "wall", "x": 0.0, "y": 0.2, "width": 0.2, "height": 23.6},
    {"id": "W_RIGHT", "category": "wall", "x": 29.8, "y": 0.2, "width": 0.2, "height": 23.6},
]

# =============================================================================
# 3. NHÀ BẾP, HAI CỬA THẬT, NĂM BÃI ĐỖ VÀ THIẾT BỊ BẾP
# =============================================================================
KITCHEN_Y_MIN: float = 0.2
KITCHEN_Y_MAX: float = 4.2
KITCHEN_WALL_Y_MIN: float = 4.2
KITCHEN_WALL_Y_MAX: float = 4.4

# Ba đoạn tường ngăn tạo hai cửa thật rộng 2.4 m:
# Cửa trái: x = 5.0..7.4 | Cửa phải: x = 22.6..25.0
KITCHEN_PARTITION_WALLS: list[dict[str, Any]] = [
    {"id": "KW_LEFT", "category": "kitchen_wall", "x": 0.2, "y": 4.2, "width": 4.8, "height": 0.2},
    {"id": "KW_MID", "category": "kitchen_wall", "x": 7.4, "y": 4.2, "width": 15.2, "height": 0.2},
    {"id": "KW_RIGHT", "category": "kitchen_wall", "x": 25.0, "y": 4.2, "width": 4.8, "height": 0.2},
]

KITCHEN_DOORS: list[dict[str, Any]] = [
    {"id": "DOOR_LEFT", "x_min": 5.0, "x_max": 7.4, "y_min": 4.2, "y_max": 4.4},
    {"id": "DOOR_RIGHT", "x_min": 22.6, "x_max": 25.0, "y_min": 4.2, "y_max": 4.4},
]

# Cụm thiết bị nhà bếp duy nhất (góc dưới trái (12.0, 0.5), kích thước 4.0 x 0.8 m)
KITCHEN_EQUIPMENT: list[dict[str, Any]] = [
    {"id": "KE_1", "category": "kitchen_equipment", "x": 12.0, "y": 0.5, "width": 4.0, "height": 0.8},
]

# Năm bãi đỗ mặc định (lớp thông tin chức năng, KHÔNG phải vật cản vật lý)
DEFAULT_PARKING_HEADING: float = math.pi / 2.0
PARKING_SLOTS: list[dict[str, Any]] = [
    {"slot_id": "P_R1", "default_robot_id": "R1", "x": 3.0, "y": 2.2, "theta": DEFAULT_PARKING_HEADING},
    {"slot_id": "P_R2", "default_robot_id": "R2", "x": 9.0, "y": 2.2, "theta": DEFAULT_PARKING_HEADING},
    {"slot_id": "P_R3", "default_robot_id": "R3", "x": 15.0, "y": 2.2, "theta": DEFAULT_PARKING_HEADING},
    {"slot_id": "P_R4", "default_robot_id": "R4", "x": 21.0, "y": 2.2, "theta": DEFAULT_PARKING_HEADING},
    {"slot_id": "P_R5", "default_robot_id": "R5", "x": 27.0, "y": 2.2, "theta": DEFAULT_PARKING_HEADING},
]

# =============================================================================
# 4. MƯỜI BÀN ĂN BỐ TRÍ XEN KẼ, BỐN MƯƠI GHẾ VÀ MƯỜI ĐIỂM PHỤC VỤ
# =============================================================================
RECT_TABLE_WIDTH: float = 1.2
RECT_TABLE_HEIGHT: float = 0.8
RECT_CHAIR_SIZE: float = 0.4
RECT_CHAIR_OFFSET_X: float = 0.95  # Khoảng cách tâm ghế trái/phải tới tâm bàn
RECT_CHAIR_OFFSET_Y: float = 0.75  # Khoảng cách tâm ghế trên/dưới tới tâm bàn

CIRCLE_TABLE_RADIUS: float = 0.65
CIRCLE_CHAIR_RADIUS: float = 0.20
CIRCLE_CHAIR_OFFSET: float = 1.00  # Khoảng cách tâm 4 ghế tới tâm bàn tròn

TABLES_CONFIG: list[dict[str, Any]] = [
    {"id": "T1", "shape": "rectangle", "center": (3.8, 7.7), "service_point": (3.8, 5.9)},
    {"id": "T2", "shape": "circle", "center": (10.0, 8.6), "service_point": (10.0, 6.7)},
    {"id": "T3", "shape": "rectangle", "center": (19.5, 7.6), "service_point": (19.5, 5.8)},
    {"id": "T4", "shape": "circle", "center": (26.5, 9.0), "service_point": (26.5, 7.1)},
    {"id": "T5", "shape": "circle", "center": (5.5, 13.0), "service_point": (5.5, 11.1)},
    {"id": "T6", "shape": "rectangle", "center": (24.5, 14.0), "service_point": (24.5, 12.2)},
    {"id": "T7", "shape": "rectangle", "center": (3.8, 19.2), "service_point": (3.8, 17.4)},
    {"id": "T8", "shape": "circle", "center": (10.0, 20.2), "service_point": (10.0, 18.3)},
    {"id": "T9", "shape": "rectangle", "center": (18.8, 19.0), "service_point": (18.8, 17.2)},
    {"id": "T10", "shape": "circle", "center": (26.0, 20.7), "service_point": (26.0, 18.8)},
]

# =============================================================================
# 5. HỒ CÁ TRUNG TÂM VÀ CÁC VẬT CẢN TĨNH BỔ SUNG
# =============================================================================
# Hồ cá elip chuyển thành đa giác lồi ngoại tiếp 48 cạnh khi khởi tạo
AQUARIUM_CONFIG: dict[str, Any] = {
    "id": "A1",
    "category": "aquarium",
    "center": (15.0, 13.0),
    "semi_a": 2.5,
    "semi_b": 1.6,
    "num_edges": 48,
}

PLANTS_CONFIG: list[dict[str, Any]] = [
    {"id": "P1", "category": "plant", "center": (2.0, 11.0), "radius": 0.40},
    {"id": "P2", "category": "plant", "center": (11.0, 15.8), "radius": 0.45},
    {"id": "P3", "category": "plant", "center": (19.0, 11.0), "radius": 0.45},
    {"id": "P4", "category": "plant", "center": (27.8, 16.8), "radius": 0.45},
    {"id": "P5", "category": "plant", "center": (15.0, 21.8), "radius": 0.45},
]

COLUMNS_CONFIG: list[dict[str, Any]] = [
    {"id": "C1", "category": "column", "shape": "circle", "center": (11.0, 5.8), "radius": 0.35},
    {"id": "C2", "category": "column", "shape": "rectangle", "center": (20.0, 17.0), "width": 0.6, "height": 0.6},
    {"id": "C3", "category": "column", "shape": "circle", "center": (7.0, 22.0), "radius": 0.35},
]

DIVIDERS_CONFIG: list[dict[str, Any]] = [
    {"id": "V1", "category": "divider", "x": 8.4, "y": 11.0, "width": 0.25, "height": 5.5},
    {"id": "V2", "category": "divider", "x": 20.8, "y": 11.0, "width": 0.25, "height": 5.2},
]

CASHIER_CONFIG: dict[str, Any] = {
    "id": "Q1",
    "category": "cashier",
    "x": 27.0,
    "y": 5.2,
    "width": 2.0,
    "height": 0.9,
}

# =============================================================================
# 6. ĐỘNG HỌC DIFFERENTIAL DRIVE ROBOT VÀ AN TOÀN HÌNH HỌC
# =============================================================================
ROBOT_LENGTH: float = 0.60   # Chiều dài thân robot (m)
ROBOT_WIDTH: float = 0.45    # Chiều rộng thân robot (m)
WHEELBASE_L: float = 0.40    # Khoảng cách hai bánh L (m)
ROBOT_BOUNDING_RADIUS: float = 0.375  # Bán kính bao ngoài sqrt(0.3^2 + 0.225^2) (m)
SAFETY_MARGIN: float = 0.10  # Khoảng an toàn bổ sung (m)
ROBOT_INFLATION_RADIUS: float = ROBOT_BOUNDING_RADIUS + SAFETY_MARGIN  # 0.475 m

V_MAX: float = 0.60          # Tốc độ tiến tối đa (m/s)
V_MIN: float = -0.20         # Tốc độ lùi tối đa (m/s)
A_MAX: float = 0.50          # Gia tốc dài tối đa (m/s^2)
OMEGA_MAX: float = 1.20      # Vận tốc góc tối đa (rad/s)
ALPHA_MAX: float = 2.00      # Gia tốc góc tối đa (rad/s^2)
WHEEL_V_MAX: float = 0.85    # Giới hạn vận tốc dài tại vành bánh (m/s)

MAX_TRAJECTORY_POINTS: int = 3000  # Giới hạn lịch sử quỹ đạo thực tế mỗi robot

# =============================================================================
# 7. LƯỚI CHIẾM CHỖ (OCCUPANCY GRID) VÀ QUY HOẠCH ĐƯỜNG ĐI (DWA / GLOBAL)
# =============================================================================
GRID_RESOLUTION: float = 0.25  # Kích thước 1 ô lưới (m) -> 96 hàng x 120 cột

DWA_HORIZON: float = 2.0       # Tầm dự đoán quỹ đạo DWA (giây)
DWA_DT_PRED: float = 0.1       # Bước thời gian dự đoán DWA (giây)
DWA_V_SAMPLES: int = 7         # Số mẫu cơ sở cho vận tốc dài
DWA_W_SAMPLES: int = 13        # Số mẫu cơ sở cho vận tốc góc

DWA_WEIGHT_GOAL: float = 0.45       # Trọng số GoalScore
DWA_WEIGHT_CLEARANCE: float = 0.40  # Trọng số ClearanceScore
DWA_WEIGHT_SPEED: float = 0.15      # Trọng số SpeedScore
DWA_CLEARANCE_SATURATION: float = 2.0  # Khoảng hở bão hòa chuẩn hóa (m)
BRAKING_CONTROL_DELAY: float = 0.1     # Độ trễ điều khiển tính khoảng dừng (s)

WAYPOINT_TOLERANCE: float = 0.15  # Ngưỡng qua waypoint trung gian (m)
GOAL_TOLERANCE: float = 0.15      # Ngưỡng dừng tại đích cuối (m)

# =============================================================================
# 8. PHỤC HỒI (SELF-ESCAPE), REPLANNING VÀ BLOCKED
# =============================================================================
STUCK_REPLAN_TIME: float = 3.0         # Không tiến triển 3s -> thử replan
REPLAN_COOLDOWN: float = 2.0           # Cooldown giữa hai lần replan (s)
ESCAPE_MAX_REVERSE_DIST: float = 0.40  # Quãng đường lùi tối đa trong Self-Escape (m)
ESCAPE_MAX_REVERSE_SPEED: float = 0.15 # Tốc độ lùi tối đa trong Self-Escape (m/s)
BLOCKED_TIMEOUT: float = 15.0          # Không phục hồi được sau 15s -> BLOCKED

# =============================================================================
# 9. CẢM BIẾN LIDAR 360° VÀ LOCAL MAP (NAIVE MAPPING)
# =============================================================================
LIDAR_FOV: float = 2.0 * math.pi
LIDAR_NUM_RAYS: int = 120         # 120 tia (cách nhau 3 độ)
LIDAR_MAX_RANGE: float = 8.0      # Tầm quét tối đa (m)
LIDAR_RAY_STEPS: int = 200        # 200 bước lấy mẫu trên mỗi tia (0.04 m/bước)
LIDAR_MIN_RANGE: float = 0.04     # Khoảng cách tối thiểu hợp lệ khi cộng nhiễu (m)
LIDAR_NOISE_ENABLED: bool = False # Mặc định tắt nhiễu Gaussian
LIDAR_NOISE_STD: float = 0.05     # Độ lệch chuẩn nhiễu Gaussian sigma = 0.05 m

LOCAL_MAP_RES: float = 0.10               # Độ phân giải ô LocalMap (m)
LOCAL_MAP_MAX_STATIC_CELLS: int = 10000   # Giới hạn cứng 10.000 ô tĩnh/robot
LOCAL_MAP_DYNAMIC_TTL: float = 0.5        # Thời gian hết hạn điểm động (s mô phỏng)

# =============================================================================
# 10. SÁU NGƯỜI DI CHUYỂN ĐỘNG (DYNAMIC OBSTACLES)
# =============================================================================
NUM_PEOPLE: int = 6
PERSON_RADIUS: float = 0.25         # Bán kính vùng bao mỗi người (m)
PERSON_SPEED_MIN: float = 0.30      # Tốc độ tối thiểu của người (m/s)
PERSON_SPEED_MAX: float = 0.60      # Tốc độ tối đa của người (m/s)
PERSON_SAFETY_MARGIN: float = 0.05  # Khoảng an toàn bổ sung trên lưới người (m)
PERSON_INFLATION_RADIUS: float = PERSON_RADIUS + PERSON_SAFETY_MARGIN  # 0.30 m

# Ba nhóm tuyến tuần tra (2 người ngoài cửa bếp, 2 người quanh hồ cá, 2 người cụm bàn trên)
PEOPLE_ROUTES_CONFIG: list[dict[str, Any]] = [
    {
        "id": "H1",
        "group": "kitchen_doors",
        "speed": 0.42,
        "waypoints": [(5.8, 5.2), (14.5, 5.2), (9.0, 6.0)],
    },
    {
        "id": "H2",
        "group": "kitchen_doors",
        "speed": 0.46,
        "waypoints": [(24.0, 5.2), (15.8, 5.2), (21.5, 6.2)],
    },
    {
        "id": "H3",
        "group": "aquarium_crossing",
        "speed": 0.45,
        "waypoints": [(10.5, 10.2), (15.0, 9.8), (19.2, 10.0), (15.0, 9.8)],
    },
    {
        "id": "H4",
        "group": "aquarium_crossing",
        "speed": 0.40,
        "waypoints": [(10.5, 16.8), (15.0, 16.2), (18.8, 15.8), (15.0, 16.2)],
    },
    {
        "id": "H5",
        "group": "upper_tables",
        "speed": 0.38,
        "waypoints": [(6.8, 18.0), (13.8, 19.2), (13.8, 22.2)],
    },
    {
        "id": "H6",
        "group": "upper_tables",
        "speed": 0.44,
        "waypoints": [(22.5, 18.5), (16.5, 19.2), (22.5, 21.8)],
    },
]

# =============================================================================
# 11. ĐỘI ROBOT, VÙNG HẸP ƯU TIÊN, LẬP LỊCH VÀ LƯU TRỮ JSON
# =============================================================================
DEFAULT_NUM_ROBOTS: int = 5
SERVING_DURATION: float = 5.0       # Thời gian phục vụ tại bàn (giây mô phỏng)
ORDER_RETRY_INTERVAL: float = 2.0   # Chu kỳ thử lại đơn chưa có đường đi (giây mô phỏng)

PROJECT_ROOT: Path = Path(__file__).resolve().parent
ORDERS_JSON_PATH: Path = PROJECT_ROOT / "data" / "orders.json"
ORDERS_SCHEMA_VERSION: int = 1

# Các vùng cửa/hành lang hẹp để xét quy tắc "robot vào vùng hẹp trước được ưu tiên"
NARROW_ZONES: list[dict[str, Any]] = [
    {"id": "ZONE_DOOR_LEFT", "x_min": 4.4, "x_max": 8.0, "y_min": 3.2, "y_max": 5.4},
    {"id": "ZONE_DOOR_RIGHT", "x_min": 22.0, "x_max": 25.6, "y_min": 3.2, "y_max": 5.4},
    {"id": "ZONE_V1_BOTTOM", "x_min": 7.4, "x_max": 9.8, "y_min": 9.8, "y_max": 12.2},
    {"id": "ZONE_V1_TOP", "x_min": 7.4, "x_max": 10.6, "y_min": 15.2, "y_max": 17.5},
    {"id": "ZONE_V2_BOTTOM", "x_min": 19.4, "x_max": 22.0, "y_min": 9.8, "y_max": 12.2},
    {"id": "ZONE_V2_TOP", "x_min": 19.4, "x_max": 22.0, "y_min": 15.0, "y_max": 17.5},
]

# =============================================================================
# 12. GIAO DIỆN ĐỒ HỌA (TKINTER / MATPLOTLIB) VÀ MÀU SẮC
# =============================================================================
WINDOW_WIDTH: int = 1500
WINDOW_HEIGHT: int = 900
RENDER_MAX_HZ: float = 10.0  # Tối đa 10 Hz cho cập nhật đồ thị
INFO_MAX_HZ: float = 5.0     # Tối đa 5 Hz cho cập nhật bảng thông tin

ROBOT_COLORS: list[str] = [
    "#1f77b4",  # R1 - Xanh dương
    "#d62728",  # R2 - Đỏ
    "#17becf",  # R3 - Xanh ngọc
    "#e377c2",  # R4 - Hồng đậm
    "#bcbd22",  # R5 - Vàng ô-liu
    "#9467bd",  # Dự phòng mở rộng > 5 robot
    "#8c564b",
    "#ff7f0e",
]

TABLE_COLOR_IDLE: str = "#8da0cb"     # Bàn rảnh mặc định
TABLE_COLOR_WAITING: str = "#ff8c00"  # Cam: đang chờ phục vụ
TABLE_COLOR_SERVING: str = "#800080"  # Tím: đang được phục vụ
TABLE_COLOR_SERVED: str = "#2ca02c"   # Xanh lá: đã hoàn thành phục vụ


def validate_config() -> None:
    """Kiểm tra tính hợp lệ cơ bản của bộ thông số cấu hình khi khởi tạo."""
    assert DT > 0.0, "Bước thời gian DT phải dương."
    assert MAP_WIDTH == 30.0 and MAP_HEIGHT == 24.0, "Kích thước bản đồ phải đúng 30 x 24 m."
    expected_radius = math.hypot(ROBOT_LENGTH / 2.0, ROBOT_WIDTH / 2.0)
    assert math.isclose(expected_radius, ROBOT_BOUNDING_RADIUS, rel_tol=1e-9, abs_tol=1e-9), (
        f"Bán kính bao robot ({ROBOT_BOUNDING_RADIUS}) không khớp kích thước thân ({expected_radius})."
    )
    assert math.isclose(
        DWA_WEIGHT_GOAL + DWA_WEIGHT_CLEARANCE + DWA_WEIGHT_SPEED, 1.0, abs_tol=1e-9
    ), "Tổng trọng số DWA phải bằng 1.0."
    assert len(TABLES_CONFIG) == 10, "Phải có đúng 10 bàn ăn."
    assert len(PARKING_SLOTS) >= DEFAULT_NUM_ROBOTS, "Số bãi đỗ phải đủ cho số robot mặc định."
    assert len(PEOPLE_ROUTES_CONFIG) == NUM_PEOPLE, "Phải có đúng cấu hình tuyến cho 6 người."
    assert AQUARIUM_CONFIG["num_edges"] == 48, "Hồ cá trung tâm phải dùng đa giác 48 cạnh."


validate_config()
