"""
Môi trường nhà hàng 30 x 24 m gồm Kitchen, Table và Restaurant.

Tạo và cung cấp danh sách vật cản tĩnh Obstacle thống nhất từ config.py cho:
- Giao diện Matplotlib (World View)
- OccupancyGrid (A* / Dijkstra)
- LiDAR (DWA & LocalMap)
- CollisionChecker (kiểm tra độc lập)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

import config
from src.obstacle import DynamicObstacle, Obstacle, build_circumscribed_ellipse_polygon


@dataclass
class ParkingSlot:
    """Thông tin chức năng của một bãi đỗ robot trong nhà bếp (không phải vật cản)."""

    slot_id: str
    default_robot_id: str
    pose: np.ndarray  # Shape (3,) [x, y, theta]


class Kitchen:
    """Khu vực nhà bếp phía dưới bản đồ (y = 0.2..4.2 m) gồm 2 cửa và danh sách bãi đỗ."""

    def __init__(self, parking_slots_cfg: Optional[list[dict[str, Any]]] = None) -> None:
        self.y_min: float = config.KITCHEN_Y_MIN
        self.y_max: float = config.KITCHEN_Y_MAX
        self.doors: list[dict[str, Any]] = [dict(d) for d in config.KITCHEN_DOORS]

        raw_slots = config.PARKING_SLOTS if parking_slots_cfg is None else parking_slots_cfg
        self.parking_slots: list[ParkingSlot] = [
            ParkingSlot(
                slot_id=str(s["slot_id"]),
                default_robot_id=str(s.get("default_robot_id", f"R{idx + 1}")),
                pose=np.array(
                    [float(s["x"]), float(s["y"]), float(s.get("theta", config.DEFAULT_PARKING_HEADING))],
                    dtype=np.float64,
                ),
            )
            for idx, s in enumerate(raw_slots)
        ]


@dataclass
class Table:
    """
    Đối tượng bàn ăn cố định kèm 4 ghế, điểm phục vụ, trạng thái hiển thị và hàm gọi robot.
    Lưu ý: Robot luôn lấy service_point làm đích đến, tuyệt đối không lấy tâm bàn.
    """

    table_id: str
    shape: str  # "rectangle" | "circle"
    center: np.ndarray         # Shape (2,)
    service_point: np.ndarray  # Shape (2,)
    table_obstacle: Obstacle
    chair_obstacles: list[Obstacle] = field(default_factory=list)
    service_state: str = "IDLE"  # "IDLE" | "WAITING" | "SERVING" | "SERVED"
    _call_handler: Optional[Callable[[str], Any]] = field(default=None, repr=False)

    def bind_call_handler(self, handler: Callable[[str], Any]) -> None:
        """Gắn callback của OrderManager/Simulation cho chức năng gọi robot tại bàn."""
        self._call_handler = handler

    def call_robot(self) -> Any:
        """Kích hoạt yêu cầu gọi robot phục vụ tại bàn này."""
        if self._call_handler is not None:
            return self._call_handler(self.table_id)
        return None


class Restaurant:
    """
    Quản lý toàn bộ hình học và đối tượng trong bản đồ nhà hàng 30 x 24 m.
    Đóng vai trò nguồn dữ liệu hình học duy nhất (Single Source of Truth).
    """

    def __init__(
        self,
        parking_slots_cfg: Optional[list[dict[str, Any]]] = None,
        seed: int = config.DEFAULT_SEED,
    ) -> None:
        self.width: float = config.MAP_WIDTH
        self.height: float = config.MAP_HEIGHT
        self.rng: np.random.Generator = np.random.default_rng(seed)

        self.kitchen: Kitchen = Kitchen(parking_slots_cfg=parking_slots_cfg)
        self.tables: dict[str, Table] = {}
        self.static_obstacles: list[Obstacle] = []
        # Lớp trang trí không phải vật cản vật lý (như mặt nước Ellipse bên trong hồ cá A1)
        self.decorative_elements: list[dict[str, Any]] = []
        self.dynamic_obstacles: list[DynamicObstacle] = []

        self._build_static_environment()
        self._build_dynamic_people()

    def _build_static_environment(self) -> None:
        """Khởi tạo đầy đủ tường, bếp, 10 bàn, 40 ghế, hồ cá A1 (48 cạnh), cây, cột, vách, quầy."""
        # 1. Bốn tường biên (dày 0.2 m)
        for w in config.PERIMETER_WALLS:
            self.static_obstacles.append(
                Obstacle(
                    obstacle_id=w["id"],
                    category=w["category"],
                    shape_type="rectangle",
                    x=w["x"],
                    y=w["y"],
                    width=w["width"],
                    height=w["height"],
                    style={"facecolor": "#4a4a4a", "edgecolor": "#2b2b2b"},
                )
            )

        # 2. Ba đoạn tường ngăn nhà bếp (chừa 2 cửa thật rộng 2.4 m)
        for kw in config.KITCHEN_PARTITION_WALLS:
            self.static_obstacles.append(
                Obstacle(
                    obstacle_id=kw["id"],
                    category=kw["category"],
                    shape_type="rectangle",
                    x=kw["x"],
                    y=kw["y"],
                    width=kw["width"],
                    height=kw["height"],
                    style={"facecolor": "#5c5c5c", "edgecolor": "#2b2b2b"},
                )
            )

        # 3. Cụm thiết bị nhà bếp
        for ke in config.KITCHEN_EQUIPMENT:
            self.static_obstacles.append(
                Obstacle(
                    obstacle_id=ke["id"],
                    category=ke["category"],
                    shape_type="rectangle",
                    x=ke["x"],
                    y=ke["y"],
                    width=ke["width"],
                    height=ke["height"],
                    style={"facecolor": "#7f8c8d", "edgecolor": "#34495e"},
                )
            )

        # 4. Mười bàn ăn xen kẽ (5 chữ nhật, 5 tròn) và 40 ghế xung quanh
        for tcfg in config.TABLES_CONFIG:
            tid = str(tcfg["id"])
            shape = str(tcfg["shape"]).lower()
            cx, cy = float(tcfg["center"][0]), float(tcfg["center"][1])
            sx, sy = float(tcfg["service_point"][0]), float(tcfg["service_point"][1])

            chairs: list[Obstacle] = []
            if shape == "rectangle":
                tw, th = config.RECT_TABLE_WIDTH, config.RECT_TABLE_HEIGHT
                table_obs = Obstacle(
                    obstacle_id=tid,
                    category="table",
                    shape_type="rectangle",
                    x=cx - 0.5 * tw,
                    y=cy - 0.5 * th,
                    width=tw,
                    height=th,
                    style={"facecolor": config.TABLE_COLOR_IDLE, "edgecolor": "#2c3e50"},
                )
                cs = config.RECT_CHAIR_SIZE
                chair_centers = [
                    (cx - config.RECT_CHAIR_OFFSET_X, cy),  # Ghế trái
                    (cx + config.RECT_CHAIR_OFFSET_X, cy),  # Ghế phải
                    (cx, cy - config.RECT_CHAIR_OFFSET_Y),  # Ghế dưới
                    (cx, cy + config.RECT_CHAIR_OFFSET_Y),  # Ghế trên
                ]
                for idx, (chx, chy) in enumerate(chair_centers, start=1):
                    chairs.append(
                        Obstacle(
                            obstacle_id=f"{tid}_CH{idx}",
                            category="chair",
                            shape_type="rectangle",
                            x=chx - 0.5 * cs,
                            y=chy - 0.5 * cs,
                            width=cs,
                            height=cs,
                            style={"facecolor": "#c49a6c", "edgecolor": "#7d5a3c"},
                        )
                    )
            elif shape == "circle":
                table_obs = Obstacle(
                    obstacle_id=tid,
                    category="table",
                    shape_type="circle",
                    center=(cx, cy),
                    radius=config.CIRCLE_TABLE_RADIUS,
                    style={"facecolor": config.TABLE_COLOR_IDLE, "edgecolor": "#2c3e50"},
                )
                off = config.CIRCLE_CHAIR_OFFSET
                chair_centers = [
                    (cx - off, cy),
                    (cx + off, cy),
                    (cx, cy - off),
                    (cx, cy + off),
                ]
                for idx, (chx, chy) in enumerate(chair_centers, start=1):
                    chairs.append(
                        Obstacle(
                            obstacle_id=f"{tid}_CH{idx}",
                            category="chair",
                            shape_type="circle",
                            center=(chx, chy),
                            radius=config.CIRCLE_CHAIR_RADIUS,
                            style={"facecolor": "#c49a6c", "edgecolor": "#7d5a3c"},
                        )
                    )
            else:
                raise ValueError(f"Hình dạng bàn không hợp lệ: {shape}")

            self.static_obstacles.append(table_obs)
            self.static_obstacles.extend(chairs)
            self.tables[tid] = Table(
                table_id=tid,
                shape=shape,
                center=np.array([cx, cy], dtype=np.float64),
                service_point=np.array([sx, sy], dtype=np.float64),
                table_obstacle=table_obs,
                chair_obstacles=chairs,
            )

        # 5. Hồ cá trung tâm A1: chuyển elip thành đa giác lồi ngoại tiếp 48 cạnh
        aq = config.AQUARIUM_CONFIG
        aq_vertices = build_circumscribed_ellipse_polygon(
            center=aq["center"],
            semi_a=aq["semi_a"],
            semi_b=aq["semi_b"],
            num_edges=aq["num_edges"],
        )
        self.aquarium_obstacle = Obstacle(
            obstacle_id=aq["id"],
            category=aq["category"],
            shape_type="polygon",
            vertices=aq_vertices,
            style={"facecolor": "#b3e5fc", "edgecolor": "#0277bd"},
        )
        self.static_obstacles.append(self.aquarium_obstacle)
        # Lớp mặt nước Ellipse bên trong chỉ mang tính trang trí trên GUI, KHÔNG phải vật cản
        self.decorative_elements.append(
            {
                "id": "A1_WATER_DECOR",
                "shape": "ellipse",
                "center": aq["center"],
                "width": 2.0 * float(aq["semi_a"]),
                "height": 2.0 * float(aq["semi_b"]),
                "is_physical": False,
                "style": {"facecolor": "#4fc3f7", "edgecolor": "#0288d1", "alpha": 0.65},
            }
        )

        # 6. Năm chậu cây P1..P5
        for pcfg in config.PLANTS_CONFIG:
            self.static_obstacles.append(
                Obstacle(
                    obstacle_id=pcfg["id"],
                    category=pcfg["category"],
                    shape_type="circle",
                    center=pcfg["center"],
                    radius=pcfg["radius"],
                    style={"facecolor": "#66bb6a", "edgecolor": "#2e7d32"},
                )
            )

        # 7. Ba cột nhà C1..C3
        for ccfg in config.COLUMNS_CONFIG:
            if ccfg["shape"] == "circle":
                self.static_obstacles.append(
                    Obstacle(
                        obstacle_id=ccfg["id"],
                        category=ccfg["category"],
                        shape_type="circle",
                        center=ccfg["center"],
                        radius=ccfg["radius"],
                        style={"facecolor": "#90a4ae", "edgecolor": "#455a64"},
                    )
                )
            else:
                cx, cy = float(ccfg["center"][0]), float(ccfg["center"][1])
                w, h = float(ccfg["width"]), float(ccfg["height"])
                self.static_obstacles.append(
                    Obstacle(
                        obstacle_id=ccfg["id"],
                        category=ccfg["category"],
                        shape_type="rectangle",
                        x=cx - 0.5 * w,
                        y=cy - 0.5 * h,
                        width=w,
                        height=h,
                        style={"facecolor": "#90a4ae", "edgecolor": "#455a64"},
                    )
                )

        # 8. Hai vách ngăn V1, V2
        for vcfg in config.DIVIDERS_CONFIG:
            self.static_obstacles.append(
                Obstacle(
                    obstacle_id=vcfg["id"],
                    category=vcfg["category"],
                    shape_type="rectangle",
                    x=vcfg["x"],
                    y=vcfg["y"],
                    width=vcfg["width"],
                    height=vcfg["height"],
                    style={"facecolor": "#8d6e63", "edgecolor": "#4e342e"},
                )
            )

        # 9. Quầy thu ngân Q1
        qcfg = config.CASHIER_CONFIG
        self.static_obstacles.append(
            Obstacle(
                obstacle_id=qcfg["id"],
                category=qcfg["category"],
                shape_type="rectangle",
                x=qcfg["x"],
                y=qcfg["y"],
                width=qcfg["width"],
                height=qcfg["height"],
                style={"facecolor": "#ffb74d", "edgecolor": "#e65100"},
            )
        )

    def _build_dynamic_people(self) -> None:
        """Khởi tạo 6 người di chuyển động từ cấu hình tuyến trong config.py."""
        self.dynamic_obstacles = [
            DynamicObstacle(
                person_id=pcfg["id"],
                waypoints=pcfg["waypoints"],
                speed=float(pcfg["speed"]),
                group=pcfg["group"],
                radius=config.PERSON_RADIUS,
            )
            for pcfg in config.PEOPLE_ROUTES_CONFIG
        ]

    # -------------------------------------------------------------------------
    # PHƯƠNG THỨC TRA CỨU THỐNG NHẤT
    # -------------------------------------------------------------------------
    def get_static_obstacles(self) -> list[Obstacle]:
        """Trả về danh sách toàn bộ vật cản vật lý tĩnh thống nhất."""
        return self.static_obstacles

    def get_dynamic_obstacles(self) -> list[DynamicObstacle]:
        """Trả về danh sách 6 người di chuyển động."""
        return self.dynamic_obstacles

    def get_table(self, table_id: str) -> Table:
        """Tra cứu đối tượng Table theo mã bàn (T1..T10)."""
        if table_id not in self.tables:
            raise KeyError(f"Không tồn tại bàn ăn có mã: {table_id}")
        return self.tables[table_id]

    def get_service_point(self, table_id: str) -> np.ndarray:
        """Trả về bản sao tọa độ điểm phục vụ của bàn (không phải tâm bàn)."""
        return self.get_table(table_id).service_point.copy()

    def get_parking_slots(self) -> list[ParkingSlot]:
        """Trả về danh sách bãi đỗ đã cấu hình trong nhà bếp."""
        return self.kitchen.parking_slots

    def reset_people(self, seed: Optional[int] = None) -> None:
        """Đặt lại vị trí và tuyến đi của 6 người theo seed để đảm bảo tính tái hiện."""
        rng = None if seed is None else np.random.default_rng(seed)
        for person in self.dynamic_obstacles:
            person.reset(rng=rng)
        for table in self.tables.values():
            if table.service_state != "SERVED":
                table.service_state = "IDLE"
