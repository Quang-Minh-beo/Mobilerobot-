# Hệ thống Mô phỏng Robot Tự hành Phục vụ Nhà hàng (30 × 24 m)

Đồ án môn **Mobile Robot** — Xây dựng bằng **Python 3.11**, **NumPy**, **Matplotlib** và **Tkinter/ttk** theo kiến trúc tách biệt hoàn toàn giữa lõi thuật toán mô phỏng (headless) và giao diện đồ họa trực quan.

---

## 1. Tính năng cốt lõi & Phương pháp kỹ thuật

- **Bản đồ nhà hàng cố định `30 × 24 m`**:
  - **10 bàn ăn** (`T1..T10`: 5 bàn chữ nhật `1.2 × 0.8 m`, 5 bàn tròn `r = 0.65 m`), **40 ghế**, **10 điểm phục vụ** cạnh bàn (không bao giờ điều hướng vào tâm bàn).
  - **Nhà bếp** (`y = 0.2..4.2 m`) có **2 cửa thật rộng `2.4 m`** (`DOOR_LEFT`, `DOOR_RIGHT`), **5 bãi đỗ mặc định** (`P_R1..P_R5`) và cụm thiết bị bếp (`KE_1`).
  - **Hồ cá trung tâm `A1`** mô hình hóa bằng **đa giác lồi ngoại tiếp 48 cạnh** kèm mặt nước `Ellipse` trang trí, **5 chậu cây** (`P1..P5`), **3 cột nhà** (`C1..C3`), **2 vách ngăn** (`V1, V2`) và **quầy thu ngân** (`Q1`).
- **6 người di chuyển động (`DynamicObstacle`)**: bán kính `0.25 m`, tốc độ `0.3–0.6 m/s`, tự lập đường trên lưới mở rộng `0.30 m` (không đi xuyên vật cản tĩnh).
- **Đội nhiều robot vi sai hai bánh (`Differential_Robot`)**:
  - Động học thuận / nghịch (Forward & Inverse Kinematics) và tích phân rời rạc **Euler** (`dt = 0.1 s`, `L = 0.40 m`, thân `0.60 × 0.45 m`, bán kính bao `R = 0.375 m`, giới hạn vành bánh `0.85 m/s`).
  - Mặc định **5 robot** (`R1..R5`), hỗ trợ thêm / chọn / xóa robot động (chỉ cho phép xóa robot đang `IDLE` tại đúng bãi đỗ bếp và không giữ đơn).
- **Hai tổ hợp quy hoạch đường đi cho từng robot**:
  - **`A* + DWA`** (`src/planners/astar.py` + `src/planners/dwa.py`) với heuristic octile chấp nhận được.
  - **`Dijkstra + DWA`** (`src/planners/dijkstra.py` + `src/planners/dwa.py`) đảm bảo cùng chi phí đường tối ưu (`<= 1e-9`).
- **Cảm biến LiDAR 360° & Bản đồ cục bộ (`LocalMap` — Naive Mapping)**:
  - `120` tia, tầm quét `8.0 m`, `200` bước lấy mẫu/tia, ma trận xoay 2D `World ↔ Robot Frame`, tùy chọn nhiễu Gaussian (`σ = 0.05 m`, tắt mặc định).
  - DWA chỉ sử dụng các điểm trúng LiDAR thực sự quan sát được (`hit_mask == True`).
  - `LocalMap` giới hạn cứng `10,000` ô tĩnh/robot, tách riêng lớp vật cản động tự hết hạn sau `0.5 s`.
- **Kiểm tra va chạm độc lập, Giải quyết xung đột & `Self-Escape`**:
  - `CollisionChecker` kiểm tra hình học độc lập (kể cả đoạn quét liên tick chống xuyên vách mỏng và chuyển động tương đối giữa hai tác nhân động) ở cả chế độ **Auto** lẫn **Manual**.
  - Khóa ưu tiên 3 bậc tại vùng hẹp + kiểm tra lặp hội tụ cố định (`Fixed-Point Validation`).
  - Tự lập lại đường sau `3.0 s` không tiến triển, xoay tại chỗ an toàn trước khi lùi có điều kiện (`<= 0.40 m`, `<= 0.15 m/s`), và chuyển `BLOCKED` giữ nguyên đơn sau `15.0 s`.
- **Quản lý đơn hàng, Lập lịch FIFO & Lưu trữ JSON nguyên tử**:
  - Hàng đợi FIFO chọn robot `IDLE` có đường đi khả thi ngắn nhất, retry `2.0 s` không chặn đầu hàng đợi, phục vụ đủ `5.0 s` tại bàn rồi tự quay về đúng bãi đỗ nhà bếp.
  - Ghi JSON nguyên tử (`data/orders.json`, `schema_version = 1`), khôi phục các đơn dở dang khi khởi động lại và khóa bảo vệ không ghi đè âm thầm nếu phát hiện file JSON bị hỏng.
- **Giao diện Desktop 3 góc nhìn (`src/gui.py`)**:
  - `World View` (`30 × 24 m`), `LiDAR View` (Robot Frame) và `Local Map View` (World Frame), 6 lớp bật/tắt độc lập, điều khiển bàn phím Manual an toàn và bảng thống kê trực tiếp.

---

## 2. Cấu trúc thư mục

```text
D:\project_mobilerobot\
├── config.py                  # Cấu hình tập trung bản đồ 30x24m, động học, cảm biến, GUI
├── main.py                    # Điểm khởi chạy ứng dụng Desktop Tkinter/Matplotlib
├── requirements.txt           # Chỉ gồm numpy và matplotlib
├── README.md                  # Hướng dẫn cài đặt, chạy ứng dụng và kiểm thử
├── data/
│   └── orders.json            # Lưu trữ đơn hàng và lịch sử phục vụ (JSON nguyên tử)
├── docs/
│   └── test_report.md         # Báo cáo kiểm thử, hiệu năng và số liệu thực đo
├── src/
│   ├── models.py              # Enum & Dataclass dùng chung (Order, LidarScan, DWAResult...)
│   ├── robot.py               # Động học thuận/nghịch, Euler, thân 4 góc & Manual
│   ├── obstacle.py            # Vật cản tĩnh (Rectangle/Circle/Polygon 48 cạnh) & DynamicObstacle
│   ├── restaurant.py          # Nhà hàng 30x24m, Kitchen 2 cửa, 10 Table, 40 ghế, 6 người
│   ├── occupancy_grid.py      # Lưới chiếm chỗ 0.25m, mở rộng an toàn & chống cắt góc
│   ├── collision.py           # Kiểm tra va chạm hình học độc lập tĩnh/động/liên tick
│   ├── navigation.py          # Waypoint tracking, tích hợp DWA, Replan, Self-Escape & BLOCKED
│   ├── orders.py              # Vòng đời đơn hàng, chống trùng bàn & lưu trữ JSON an toàn
│   ├── scheduler.py           # Lập lịch FIFO chọn robot IDLE khả thi gần nhất & retry 2.0s
│   ├── fleet.py               # Quản lý đội nhiều robot, vùng hẹp & giải quyết xung đột
│   ├── simulation.py          # Vòng lặp mô phỏng trung tâm đơn luồng 10 bước
│   ├── gui.py                 # Giao diện Tkinter/ttk + FigureCanvasTkAgg (0 dòng thuật toán)
│   ├── planners/
│   │   ├── astar.py           # Quy hoạch đường đi toàn cục A* (8 hướng, octile heuristic)
│   │   ├── dijkstra.py        # Quy hoạch đường đi toàn cục Dijkstra (8 hướng)
│   │   └── dwa.py             # Quy hoạch cục bộ Dynamic Window Approach từ điểm trúng LiDAR
│   └── sensors/
│       ├── lidar.py           # Mô phỏng cảm biến LiDAR 360° (120 tia x 200 bước)
│       └── local_map.py       # Bản đồ cục bộ Naive Mapping (cap 10.000 ô tĩnh, TTL động 0.5s)
└── tests/
    ├── test_kinematics.py     # Unit test động học & mô hình dữ liệu
    ├── test_grid_planners.py  # Unit test hình học bản đồ 30x24m, OccupancyGrid, A* & Dijkstra
    ├── test_lidar_mapping.py  # Unit test LiDAR ray casting, ma trận xoay 2D & LocalMap
    ├── test_dwa_collision.py  # Unit test CollisionChecker, DWA, đơn robot Auto & Self-Escape
    ├── test_orders_scheduler.py # Unit test OrderManager, Scheduler FIFO & JSON bền vững
    ├── test_simulation.py     # Integration test đa robot, 4 nút phiên & 10 bàn + 6 người
    └── test_performance.py    # Kiểm thử p95 < 100ms, độ bền >= 30 phút & thực đo A* vs Dijkstra
```

---

## 3. Cài đặt môi trường trên Windows

Dự án sử dụng **Python 3.11** (môi trường khuyến nghị đã cấu hình sẵn tại `D:\Conda_Envs\mobilerobot\python.exe`):

```powershell
# 1. Di chuyển tới thư mục dự án
Set-Location "D:\project_mobilerobot"

# 2. Kiểm tra Python, NumPy, Matplotlib và Tkinter
D:\Conda_Envs\mobilerobot\python.exe -c "import sys, numpy, matplotlib, tkinter; print(sys.version)"

# 3. Cài đặt thư viện (nếu tạo môi trường mới)
D:\Conda_Envs\mobilerobot\python.exe -m pip install -r requirements.txt
```

> **Lưu ý**: `tkinter` đi kèm sẵn trong bộ cài Python chuẩn / Conda trên Windows, không cài qua `pip`. Trong VS Code / IDE, chọn Python Interpreter là `D:\Conda_Envs\mobilerobot\python.exe`.

---

## 4. Hướng dẫn khởi chạy ứng dụng

```powershell
Set-Location "D:\project_mobilerobot"

# Chạy giao diện chính (mặc định 5 robot, A* + DWA, tắt nhiễu LiDAR)
D:\Conda_Envs\mobilerobot\python.exe main.py

# Tùy chọn dòng lệnh: khởi chạy với Dijkstra + DWA và bật nhiễu Gaussian LiDAR (sigma = 0.05 m)
D:\Conda_Envs\mobilerobot\python.exe main.py --planner DIJKSTRA_DWA --lidar-noise --seed 42
```

### Thao tác trên Giao diện (GUI)
- **World View (`30 × 24 m`)**:
  - **Nhấp chuột vào thân Robot**: chọn robot để xem `LiDAR View`, `Local Map View` và thông số chi tiết.
  - **Nhấp chuột vào Bàn ăn (`T1..T10`)** (hoặc nhấn nút trong tab *Gọi Bàn*): tạo yêu cầu phục vụ bàn.
- **4 Nút điều khiển phiên**:
  - `▶ Start`: bắt đầu hoặc tiếp tục mô phỏng.
  - `⏸ Pause`: tạm dừng toàn bộ thời gian, robot, người đi bộ và đồng hồ phục vụ.
  - `⏹ Stop All`: dừng ngay toàn bộ robot và giữ nguyên đơn hàng; **6 người đi bộ vẫn tiếp tục di chuyển** nếu phiên đang chạy.
  - `↺ Reset`: đưa phiên về `Pause`, đặt lại robot về bãi đỗ bếp, xóa `LocalMap`/quỹ đạo thực tế, xếp lại các đơn chưa xong về `PENDING` và **giữ nguyên lịch sử đơn đã phục vụ (`SERVED`)**.
- **Chế độ Manual (Bàn phím)**:
  - Chọn robot → chuyển Mode sang `Manual (Bàn phím)`.
  - Dùng phím `↑` (tiến), `↓` (lùi), `←` (quay trái), `→` (quay phải), `Space` (dừng khẩn cấp).
  - Khi **nhả phím**, **cửa sổ mất tiêu điểm (`FocusOut`)**, **đổi sang robot khác** hoặc **chuyển về `Auto`**, lệnh Manual tự động dừng ngay về `(0, 0)` và luôn đi qua `CollisionChecker`.

---

## 5. Chạy bộ kiểm thử tự động (`unittest` Headless)

Toàn bộ 7 bộ kiểm thử trong `tests/` chạy hoàn toàn độc lập không cần mở cửa sổ GUI:

```powershell
Set-Location "D:\project_mobilerobot"

# Chạy toàn bộ 7 bộ kiểm thử (bao gồm kiểm thử độ bền >= 30 phút mô phỏng)
D:\Conda_Envs\mobilerobot\python.exe -B -m unittest discover -s tests -v

# Hoặc chạy riêng từng giai đoạn
D:\Conda_Envs\mobilerobot\python.exe -B -m unittest tests.test_kinematics -v
D:\Conda_Envs\mobilerobot\python.exe -B -m unittest tests.test_grid_planners -v
D:\Conda_Envs\mobilerobot\python.exe -B -m unittest tests.test_lidar_mapping -v
D:\Conda_Envs\mobilerobot\python.exe -B -m unittest tests.test_dwa_collision -v
D:\Conda_Envs\mobilerobot\python.exe -B -m unittest tests.test_orders_scheduler -v
D:\Conda_Envs\mobilerobot\python.exe -B -m unittest tests.test_simulation -v
D:\Conda_Envs\mobilerobot\python.exe -B -m unittest tests.test_performance -v
```

Xem chi tiết toàn bộ số liệu đo đạc thực nghiệm và ma trận nghiệm thu 10 yêu cầu bắt buộc tại [docs/test_report.md](./docs/test_report.md).
