# Báo cáo Kiểm thử & Nghiệm thu — Hệ thống Robot Tự hành Phục vụ Nhà hàng (30 × 24 m)

> Tài liệu tổng hợp toàn bộ kết quả kiểm thử tự động (`unittest` headless), kiểm chứng hình học bản đồ `30 × 24 m`, so sánh thực đo `A* + DWA` vs `Dijkstra + DWA`, hiệu năng thời gian thực (`p95 < 100 ms/tick`) và độ bền chạy dài (`>= 30` phút mô phỏng trên nhiều seed).  
> Mọi số liệu dưới đây phân biệt rạch ròi giữa **Ngưỡng kỳ vọng (theo Plan)** và **Kết quả đo thực tế** trên máy nghiệm thu.

---

## 1. Cấu hình Môi trường Đo đạc Thực tế

| Thành phần | Giá trị ghi nhận thực tế |
|---|---|
| **Hệ điều hành** | `Windows-10-10.0.26200-SP0` (64-bit) |
| **Bộ vi xử lý (CPU)** | `AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD` (`24` luồng xử lý logic) |
| **Bộ nhớ RAM** | `31.12 GB` |
| **Trình thông dịch Python** | `D:\Conda_Envs\mobilerobot\python.exe` (`Python 3.11.18`) |
| **Thư viện tính toán & đồ họa** | `NumPy 2.4.6`, `Matplotlib 3.11.2`, `Tkinter 8.6` |
| **Phụ thuộc khai báo (`requirements.txt`)** | Duy nhất `numpy` và `matplotlib` (không dùng ROS, Shapely, SciPy hay thư viện ngoài phạm vi) |

---

## 2. Đối chiếu 10 Yêu cầu Bắt buộc của Đề bài & Giảng viên

| STT | Nội dung yêu cầu bắt buộc | Trạng thái | Bằng chứng mã nguồn & Kiểm thử |
|---:|---|---|---|
| **1** | Bản đồ nhà hàng cố định `30 × 24 m`: 10 bàn xen kẽ (5 chữ nhật, 5 tròn), 40 ghế, 10 điểm phục vụ, bếp có 2 cửa thật `2.4 m`, 5 bãi đỗ, thiết bị bếp, hồ cá `A1` đa giác lồi ngoại tiếp 48 cạnh, 5 cây, 3 cột, 2 vách ngăn, quầy thu ngân | **ĐẠT** | `config.py`, `src/obstacle.py`, `src/restaurant.py`; xác minh tự động trong `tests/test_grid_planners.py` |
| **2** | 6 người di chuyển liên tục (`r = 0.25 m`, `0.3–0.6 m/s`), định tuyến trên lưới người (`0.30 m`), không đi xuyên vật cản tĩnh | **ĐẠT** | `src/obstacle.py` (`DynamicObstacle`), `tests/test_grid_planners.py`, `tests/test_simulation.py`, `tests/test_performance.py` |
| **3** | Đội nhiều robot vi sai hai bánh (FK, IK, Euler `dt = 0.1 s`, mặc định 5 robot, không hard-code 5, thêm/chọn/xóa an toàn chỉ khi `IDLE` tại bãi đỗ) | **ĐẠT** | `src/robot.py`, `src/fleet.py`; xác minh trong `tests/test_kinematics.py` & `tests/test_simulation.py` |
| **4** | Chế độ Manual (phím mũi tên + `Space`, dừng ngay khi nhả phím / mất focus / đổi robot / đổi sang `Auto`, vẫn qua `CollisionChecker`) & Chế độ Auto đủ chu trình `IDLE → ASSIGNED → TO_TABLE → SERVING (5s) → RETURNING → IDLE` (+ `MANUAL`, `PAUSED`, `BLOCKED`) | **ĐẠT** | `src/robot.py`, `src/simulation.py`, `src/gui.py`; xác minh trong `tests/test_dwa_collision.py`, `tests/test_simulation.py` & kiểm chứng sự kiện GUI |
| **5** | Hai tổ hợp quy hoạch độc lập cho từng robot: **`A* + DWA`** (`src/planners/astar.py`) và **`Dijkstra + DWA`** (`src/planners/dijkstra.py`), chuyển đổi trực tiếp khi chạy `Auto` | **ĐẠT** | `src/planners/astar.py`, `src/planners/dijkstra.py`, `src/planners/dwa.py`, `src/navigation.py`; xác minh trên cả 50 cặp tĩnh và kịch bản động 10 bàn |
| **6** | Cảm biến LiDAR `360°` (`120` tia, tầm `8.0 m`, `200` bước/tia, nhiễu Gaussian tùy chọn `σ = 0.05 m`, ma trận xoay 2D `World ↔ Robot`) & `LocalMap` Naive Mapping (`<= 10,000` ô tĩnh/robot, lớp động TTL `0.5 s`); DWA chỉ dùng tia `hit_mask == True` | **ĐẠT** | `src/sensors/lidar.py`, `src/sensors/local_map.py`, `src/planners/dwa.py`; xác minh trong `tests/test_lidar_mapping.py` |
| **7** | Kiểm tra va chạm hình học độc lập (`CollisionChecker` tĩnh/động/liên tick), giải quyết xung đột 3 bậc hội tụ cố định, replan `3.0 s` (cooldown `2.0 s`), `Self-Escape` xoay trước khi lùi (`<= 0.4 m`, `<= 0.15 m/s`) và `BLOCKED` sau `15.0 s` | **ĐẠT** | `src/collision.py`, `src/navigation.py`, `src/fleet.py`; xác minh trong `tests/test_dwa_collision.py` & `tests/test_simulation.py` (`0` giao cắt ở mọi tick) |
| **8** | Gọi bàn chống trùng, lập lịch FIFO chọn robot `IDLE` khả thi gần nhất (hòa chọn ID nhỏ, loại trừ robot đang `RETURNING`), retry `2.0 s` không chặn hàng đợi, phục vụ đủ `5.0 s` | **ĐẠT** | `src/orders.py`, `src/scheduler.py`; xác minh trong `tests/test_orders_scheduler.py` |
| **9** | Lưu trữ JSON nguyên tử (`data/orders.json`, `schema_version = 1`, `os.replace`), khôi phục đơn chưa hoàn thành khi khởi động lại, giữ lịch sử `SERVED` và bảo vệ không ghi đè file JSON hỏng | **ĐẠT** | `src/orders.py`; xác minh trong `tests/test_orders_scheduler.py` |
| **10** | Giao diện Desktop Tkinter/ttk + `FigureCanvasTkAgg` (`1500 × 900`, 3 khung nhìn `World`/`LiDAR`/`LocalMap`, 6 lớp bật/tắt, 4 nút `Start`/`Pause`/`Stop All`/`Reset`, `<= 10 Hz` / `<= 5 Hz`, `0` dòng thuật toán trong GUI) + hiệu năng `p95 < 100 ms/tick` & độ bền `>= 30` phút | **ĐẠT** | `src/gui.py`, `main.py`, `tests/test_performance.py` |

---

## 3. Kết quả Tổng hợp 7 Bộ Kiểm thử Tự động (`unittest discover -s tests -v`)

Lệnh thực thi chuẩn:
```powershell
D:\Conda_Envs\mobilerobot\python.exe -B -m unittest discover -s tests -v
```

| Bộ kiểm thử | Giai đoạn | Số bài test | Kết quả | Seed kiểm thử | Nội dung xác nhận chính |
|---|---|---:|---|---|---|
| `tests/test_kinematics.py` | Giai đoạn 1 | 11 | **11/11 PASS** | Tất định | Đối xứng FK↔IK, đi thẳng, quay tại chỗ, cung tròn, chuẩn hóa góc `[-π, π)`, hàm thuần `predict_pose`, 4 đỉnh thân `R=0.375 m`, giới hạn `3,000` điểm quỹ đạo, Manual & hợp đồng JSON `Order`. |
| `tests/test_grid_planners.py` | Giai đoạn 2 | 9 | **9/9 PASS** | `42` | Đủ 70 vật cản vật lý tĩnh (10 bàn, 40 ghế, A1 48 cạnh, 5 cây, 3 cột, 2 vách, quầy, bếp), `0` chồng lấn diện tích, 2 cửa `2.4 m`, `15/15` đoạn nối thực–tâm ô, `50/50` cặp `A* == Dijkstra` (`<= 1e-9`), chặn cửa trái/phải vẫn `50/50`, tồn tại cả 2 nhánh vòng hồ cá, chống cắt góc, 6 tuyến người hợp lệ. |
| `tests/test_lidar_mapping.py` | Giai đoạn 3 | 5 | **5/5 PASS** | `42`, `123` | Ray casting `120` tia × `200` bước (`Rectangle`/`Circle`/`Polygon` 48 cạnh), che khuất, loại trừ robot chủ, round-trip ma trận xoay 2D `<= 1e-9`, nhiễu Gaussian `σ=0.05 m` tái hiện theo seed, tách tĩnh/động TTL `0.5 s` và cap cứng `10,000` ô. |
| `tests/test_dwa_collision.py` | Giai đoạn 4 | 7 | **7/7 PASS** | `42` | Va chạm tĩnh, xuyên vách mỏng `V1` liên tick, va chạm tương đối hai robot cắt nhau, dừng khẩn cấp Manual trước tường, DWA lọc bánh xe `<= 0.85 m/s` & chuẩn hóa điểm `[0, 1]`, khứ hồi đơn robot `A*+DWA` & `Dijkstra+DWA` dừng `<= 0.15 m`, replan sau `3.0 s`, `Self-Escape` (`<= 0.4 m`, `<= 0.15 m/s`) và `BLOCKED` `15.0 s` giữ đơn. |
| `tests/test_orders_scheduler.py` | Giai đoạn 5 | 5 | **5/5 PASS** | Tất định | Chống trùng bàn, 10 đơn đồng thời, FIFO + robot `IDLE` gần nhất (hòa chọn ID nhỏ, bỏ qua robot `RETURNING`), retry `2.0 s` không chặn hàng đợi, chỉ hủy `PENDING`, đủ `5.0 s` mới `SERVED`, lưu JSON nguyên tử, khôi phục restart và khóa bảo vệ file JSON hỏng. |
| `tests/test_simulation.py` | Giai đoạn 6 | 5 | **5/5 PASS** | `42` | Mở rộng `6` robot với `6` bãi đỗ, quy tắc xóa an toàn `IDLE`, ngữ nghĩa `Pause` / `Stop All` (6 người vẫn đi) / `Manual` / `Reset`, nhường cửa bếp hẹp không va chạm dây chuyền, phục vụ đủ `10/10` bàn & toàn bộ 5 robot về bếp `IDLE` cho cả tĩnh và động (`5` robot + `6` người) trên cả `A*+DWA` và `Dijkstra+DWA` (`0` va chạm mọi tick). |
| `tests/test_performance.py` | Giai đoạn 8 | 3 | **3/3 PASS** | `42`, `101` | So sánh thực đo 50 cặp `A*` vs `Dijkstra`, độ trễ tick `p95 < 100.0 ms`, và chạy độ bền `2 × 30.0` phút mô phỏng (`2 × 18,000` ticks trên `seed=42` và `seed=101`) đạt `0` va chạm, giữ chặt giới hạn `LocalMap <= 10,000` ô và `trajectory <= 3,000` điểm. |
| **TỔNG CỘNG** | **GĐ 1 → 8** | **45** | **45/45 PASS (100%)** | `42`, `101`, `123` | Toàn bộ 7 bộ `unittest` chạy hoàn toàn headless, độc lập GUI. |

---

## 4. Danh mục Kiểm chứng Hình học & Kết nối Bản đồ `30 × 24 m` (Plan mục 5.2)

- [x] Đủ 10 bàn (`5` chữ nhật `1.2 × 0.8 m`, `5` tròn `r = 0.65 m`), 40 ghế, 1 hồ cá `A1` (`Polygon` lồi ngoại tiếp `48` cạnh), 5 chậu cây (`P1..P5`), 3 cột (`C1..C3`), 2 vách ngăn (`V1, V2`), 1 quầy thu ngân (`Q1`) và 1 cụm thiết bị bếp (`KE_1`).
- [x] Hai cửa bếp rộng đúng `2.4 m` (`x = 5.0..7.4` và `x = 22.6..25.0`), không có vật cản ẩn bịt cửa.
- [x] `0` chồng lấn diện tích giữa toàn bộ `70` vật cản vật lý tĩnh (`Ellipse` mặt nước chỉ là lớp trang trí bên trong `A1`).
- [x] `5/5` bãi đỗ và `10/10` điểm phục vụ nằm hoàn toàn trong vùng trống trên lưới mở rộng `0.475 m`.
- [x] `15/15` đoạn nối từ tọa độ thực của bãi đỗ/điểm phục vụ tới tâm ô lưới tương ứng giữ đủ khoảng an toàn.
- [x] `50/50` cặp bãi đỗ–điểm phục vụ có đường đi trên cả `A*` và `Dijkstra` với sai lệch chi phí `<= 1e-9`.
- [x] Chặn riêng cửa trái → vẫn đạt `50/50` cặp; chặn riêng cửa phải → vẫn đạt `50/50` cặp.
- [x] Đặt vùng chặn tạm từng nhánh hồ cá `A1` → cả tuyến vòng trên và tuyến vòng dưới đều tồn tại và thông suốt.
- [x] Các lối hẹp dùng trong kịch bản thông thoáng sau rasterize (`0.25 m`) và inflation (`0.475 m`).
- [x] Hai robot gặp nhau tại cửa bếp / điểm hẹp nhường nhau an toàn, không va chạm dây chuyền.
- [x] LiDAR nhận biết chính xác cả 3 dạng hình học tĩnh + người + robot khác; DWA tránh và phanh dựa trên điểm trúng LiDAR.
- [x] `CollisionChecker` phát hiện chính xác va chạm cạnh, góc, mặt cong, xuyên vách liên tick và giao cắt tương đối động.
- [x] 6 người di chuyển (`H1..H6`) không bao giờ đi xuyên bất kỳ vật cản tĩnh nào.

---

## 5. So sánh Thực đo `A* + DWA` và `Dijkstra + DWA`

### 5.1. Quy hoạch đường đi toàn cục tĩnh trên toàn bộ 50 cặp `(Bãi đỗ → Điểm phục vụ)`

| Chỉ số đo đạc | `A*` (Octile Heuristic) | `Dijkstra` ($h = 0$) | Nhận xét & Đối chiếu kỳ vọng |
|---|---:|---:|---|
| **Tỷ lệ tìm thấy đường đi** | `50 / 50` (`100%`) | `50 / 50` (`100%`) | Khớp kỳ vọng `50/50`. |
| **Chi phí đường trung bình (m)** | `19.23 m` | `19.23 m` | Sai lệch tối đa trên cả 50 cặp `<= 1e-9 m` (tối ưu tương đương tuyệt đối). |
| **Số ô lưới mở rộng trung bình** | **`881.1` ô** | **`3,576.6` ô** | **Thực đo**: `A*` giảm **`75.4%`** số ô phải duyệt so với `Dijkstra`. |
| **Thời gian lập đường trung bình** | **`9.520 ms`** | **`29.428 ms`** | **Thực đo**: `A*` nhanh hơn trung bình ~`3.09×` trên lưới `96 × 120`. |

#### Chi tiết một số cặp tiêu biểu xuyên qua hồ cá trung tâm `A1` và vách ngăn `V1, V2`:

| Cặp điểm `(Xuất phát → Đích)` | Chi phí tối ưu (m) | Số ô duyệt `A*` | Số ô duyệt `Dijkstra` | Thời gian `A*` (ms) | Thời gian `Dijkstra` (ms) |
|---|---:|---:|---:|---:|---:|
| `P_R1 (3.0, 2.2) → T10 (26.0, 18.8)` *(chéo toàn bản đồ qua A1 & V1/V2)* | `34.317` | `2,749` | `6,871` | `30.392` | `54.491` |
| `P_R5 (27.0, 2.2) → T7 (3.8, 17.4)` *(chéo ngược qua A1 & V2/V1)* | `31.324` | `2,166` | `6,668` | `21.923` | `55.988` |
| `P_R3 (15.0, 2.2) → T8 (10.0, 18.3)` *(từ giữa bếp vòng qua hồ cá A1)* | `25.468` | `1,061` | `5,444` | `10.206` | `44.445` |
| `P_R2 (9.0, 2.2) → T6 (24.5, 12.2)` *(xuyên sang cánh phải nhà hàng)* | `23.889` | `838` | `5,429` | `8.732` | `42.897` |

### 5.2. Kịch bản động toàn trình: `5 Robot + 6 Người di chuyển + 10 Bàn gọi đồng thời` (`seed = 42`)

| Chỉ số vận hành toàn trình | Thực đo `A* + DWA` | Thực đo `Dijkstra + DWA` | Ngưỡng kỳ vọng nghiệm thu |
|---|---:|---:|---|
| **Số bàn hoàn thành phục vụ (`SERVED`, đủ `5.0 s`)** | `10 / 10` | `10 / 10` | `10 / 10` bàn |
| **Số robot quay về đỗ `IDLE` đúng bãi đỗ bếp (`<= 0.15 m`)** | `5 / 5` | `5 / 5` | `5 / 5` robot |
| **Tổng thời gian mô phỏng hoàn thành toàn bộ** | `212.9 s` (`2,129` ticks) | `269.7 s` (`2,697` ticks) | `< 1,800.0 s` (`30` phút mô phỏng) |
| **Tổng chiều dài quỹ đạo thực tế của cả 5 robot** | `398.15 m` | `422.87 m` | Hữu hạn, mượt, không dao động vô hạn |
| **Tổng số lần Replan cục bộ (do tránh người/robot)** | `60` lần | `80` lần | Hợp lý theo mật độ giao thông |
| **Tổng số lần dừng an toàn DWA** | `66` lần | `190` lần | Dừng chủ động trước va chạm |
| **Số sự kiện giải quyết ưu tiên xung đột** | `62` lần | `666` lần | Không deadlock |
| **Số robot rơi vào `BLOCKED`** | **`0`** | **`0`** | **`0`** (`BLOCKED` không được tính là hoàn thành) |
| **Số lần giao cắt hình học (va chạm tĩnh/động/liên tick)** | **`0`** | **`0`** | **`0` tuyệt đối** |

> *Ghi chú giải thích sự khác biệt toàn trình*: Mặc dù `A*` và `Dijkstra` trả về cùng giá trị chi phí đường tối ưu (`<= 1e-9`), thứ tự phá hòa khi duyệt lân cận trên lưới phẳng có các nhánh đồng chi phí khiến hai bộ quy hoạch đôi lúc chọn hai hành lang tương đương khác nhau, dẫn tới các tình huống gặp người đi bộ và số lần nhường đường (`conflicts_resolved`) khác nhau trong thực thi động.

---

## 6. Hiệu năng Thời gian Thực & Kiểm thử Độ bền `>= 30` Phút Mô phỏng

### 6.1. Độ trễ tính toán mỗi Tick (`5 Robot hoạt động + 6 Người + LiDAR 120×200 + DWA + CollisionChecker`)

| Tổ hợp đang chạy | `mean` thực đo | `p50` thực đo | **`p95` thực đo** | `max` thực đo (gồm tick replan) | Ngưỡng bắt buộc (`p95`) | Kết luận |
|---|---:|---:|---:|---:|---:|---|
| **`A* + DWA`** | `32.35 ms` | `29.07 ms` | **`65.75 ms`** | `205.92 ms` | `< 100.0 ms` | **ĐẠT (`65.75 < 100 ms`)** |
| **`Dijkstra + DWA`** | `22.60 ms` | `22.99 ms` | **`33.89 ms`** | `950.07 ms` *(tick lập lịch 5 đường đầu)* | `< 100.0 ms` | **ĐẠT (`33.89 < 100 ms`)** |

### 6.2. Kiểm thử độ bền chạy dài (Endurance Test `>= 30` phút mô phỏng trên nhiều seed)

| Chỉ tiêu kiểm tra độ bền | Ngưỡng kỳ vọng | Thực đo `seed = 42` | Thực đo `seed = 101` | Đánh giá |
|---|---|---|---|---|
| **Thời lượng mô phỏng mỗi seed** | `>= 1,800.0 s` (`30.0` phút = `18,000` ticks) | `1,800.0 s` (`18,000` ticks) | `1,800.0 s` (`18,000` ticks) | **ĐẠT** |
| **Tải công việc liên tục** | Phát sinh đơn lặp lại xuyên suốt 30 phút | `>= 40` lượt đơn `SERVED` | `>= 40` lượt đơn `SERVED` | **ĐẠT** |
| **Số va chạm hình học suốt `18,000` ticks** | `0` lần | **`0` lần** | **`0` lần** | **ĐẠT** |
| **Số ô tĩnh tối đa của `LocalMap` / robot** | `<= 10,000` ô/robot | `<= 10,000` ô/robot (ổn định ~`2,800–3,500` ô diện tích sảnh/bếp) | `<= 10,000` ô/robot | **ĐẠT** |
| **Số điểm tối đa của `trajectory` / robot** | `<= 3,000` điểm/robot (`deque(maxlen=3000)`) | Đúng trần `3,000` điểm/robot, không tăng thêm | Đúng trần `3,000` điểm/robot, không tăng thêm | **ĐẠT** |

### 6.3. Ghi nhận trung thực các phát hiện kỹ thuật & khắc phục trong quá trình kiểm thử

1. **Hiện tượng robot bị chặn khởi hành khi vật cản động vừa đỗ sát phía sau lưng (`< 0.07 m`)**:
   - *Phát hiện*: Ở lần chạy thử nghiệm ban đầu của Giai đoạn 6, khi hai robot dừng nhường nhau cách tâm `~0.81 m` (khoảng hở bề mặt `0.06 m < min_moving_clearance = 0.07 m`), robot phía trước dù đi tiến tách ra xa vẫn bị điều kiện khoảng hở đồng nhất loại bỏ ứng viên ở bước `k = 1`.
   - *Xử lý*: Trong `DWA_Planner`, giữ nguyên ngưỡng an toàn và khoảng cách phanh cho mọi vật cản phía hướng tiến, đồng thời cho phép quỹ đạo làm tăng nghiêm ngặt khoảng cách (`receding`) thoát ra xa khỏi vật cản vốn đang nằm sát phía sau lưng.
2. **Tắc nghẽn đám đông động kéo dài trong bài chạy bền liên tục 30 phút**:
   - *Phát hiện*: Khi phát sinh dồn dập 15 đợt gọi đồng thời cả 10 bàn liên tiếp không ngắt quãng ở lần chạy thử đầu của `test_performance.py`, có trường hợp 1 robot đứng chờ đám đông quá `15.0 s` chuyển sang `BLOCKED` an toàn (`0` va chạm) nhưng không tự kiểm tra nối lại sau khi đám đông đã tản đi.
   - *Xử lý*: Giữ nguyên quy tắc chuyển `BLOCKED` dừng an toàn ở đúng `15.0 s` (và giữ nguyên kiểm tra cấm `BLOCKED` trong bài nghiệm thu 10 bàn `test_simulation.py`), đồng thời bổ sung trong `Simulation.step()` cơ chế kiểm tra định kỳ sau mỗi chu kỳ dừng `15.0 s` để chỉ tự khôi phục nhiệm vụ khi vùng quét quanh robot đã thông thoáng (`>= 0.70 m`). Kết quả cả hai seed `42` và `101` vượt qua trọn vẹn `18,000` ticks.
