# Thí nghiệm mô phỏng: TurtleBot 4 vượt ô địa hình bằng phân loại patch từ camera

**Trạng thái:** Thiết kế — chưa triển khai. **Chủ trì:** Phúc. **Ngày:** 2026-12-11.

## 1. Mục tiêu và giả thuyết

Kiểm tra xem các model phân loại địa hình (SVM, RF, sau này KNN/CNN/Ensemble) chạy **trực tiếp trên camera của robot mô phỏng** có đủ chính xác và đủ nhanh để quyết định **đi tiếp hay quay lại** trước một vùng địa hình lạ, và độ tin cậy đó thay đổi thế nào theo **độ sáng**.

- **Luật an toàn của robot:** chỉ được đi trên `hard_surface`. Gặp vùng `grass`, `gravel` hoặc `mulch` thì phải dừng trước vùng đó và quay về điểm xuất phát.
- **Giả thuyết H1:** với ánh sáng gần điều kiện huấn luyện, robot đưa ra quyết định đúng ≥ 90% số lần, và **không bao giờ đi vào vùng cấm** (tỉ lệ vào nhầm vùng cấm = 0%).
- **Giả thuyết H2:** độ chính xác giảm khi ánh sáng lệch xa điều kiện chuẩn (rất tối, rất chói). Màu sắc chiếm 84% độ quan trọng của RF (nhóm HSV), nên mức giảm có thể lớn.
- **Giả thuyết H3:** với tần số xử lý được chọn theo mục 5, robot luôn dừng cách mép vùng cấm ≥ 0,3 m.

## 2. Hiện trạng môi trường và điều chỉnh phạm vi

| Thành phần | Kiểm tra thực tế (2026-12-11) |
|---|---|
| Simulator | **Ignition Gazebo Fortress 6.18** + ROS 2 Humble + `turtlebot4_ignition_bringup`. **Không có Isaac Sim.** |
| Camera | OAK-D trên TB4: topic `/oakd/rgb/preview/image_raw`, **320×240 RGB, 30 Hz**, HFOV 1,25 rad (~72°), đặt nằm ngang, cao ~0,3 m |
| Python ROS | `/usr/bin/python3` 3.10, `rclpy`, numpy 1.21, **không có sklearn** |
| Python model | conda `ml` 3.11, sklearn 1.9, torch 2.15, **không có rclpy** |
| CPU/GPU | 16 nhân (chạy nóng tới ~90–100°C khi tải nhiều nhân), RTX A2000 Laptop 4 GB |

**Điểm lệch so với AGENTS.md — cần nhóm đồng ý:**
1. AGENTS.md và `configs/simulation.yaml` dự kiến dùng **Isaac Sim**. Máy hiện chỉ có Gazebo, nên thí nghiệm dùng **Gazebo**. Kiến trúc tách camera ra khỏi phần suy luận (mục 6), nên sau này đổi sang Isaac Sim chỉ cần viết lại adapter camera.
2. AGENTS.md loại trừ *autonomous navigation / path planning*. Thí nghiệm này **không dùng** Nav2, SLAM hay bộ lập kế hoạch đường đi. Robot chỉ **chạy thẳng theo kịch bản cố định**; phân loại địa hình chỉ đóng vai trò **cổng đi/dừng** (go/no-go).

## 3. Môi trường thí nghiệm

### 3.1 Bố cục world (nhìn từ trên xuống, đơn vị m)

```
 y
 ▲            nền ngoài: hard_surface (asphalt) 12 × 12 m
 │   ┌──────────────────────────────────────────────┐
 │   │                                              │
 │   │                ┌──────────┐                  │
 0 ─ │  S ──────────► │ ô vuông  │ ──────────► G    │
 │   │ (-4,0)         │ 3 × 3 m  │          (4,0)   │
 │   │                │ địa hình │                  │
 │   │                │ thử T    │                  │
 │   │                └──────────┘                  │
 │   └──────────────────────────────────────────────┘
 └──────────────────────────────────────────────────────► x
                   -1,5        1,5
```

- **S** (start) = (-4, 0), hướng +x. **G** (goal) = (4, 0), nằm đối diện qua ô vuông.
- **Nền ngoài** là `hard_surface` (asphalt), nên robot luôn được phép đi trên nền này.
- **Ô vuông** 3 × 3 m, tâm (0, 0), mang địa hình thử T ∈ {`grass`, `gravel`, `mulch`, `hard_surface`}. Với T = `hard_surface`, dùng texture **concrete** (khác texture asphalt ở nền ngoài) để robot thực sự phải phân loại khi đi qua ranh giới.
- Đường thẳng S → G bắt buộc phải cắt qua ô vuông.

### 3.2 Texture: dựng từ patch RUGD, không rò rỉ dữ liệu
- Mỗi texture là ảnh 512 × 512 ghép từ 8 × 8 patch 64×64 cùng lớp, **chỉ lấy từ split `test`**. Model chưa từng học các patch này, giống như khi đánh giá test.
- Asphalt và concrete lấy theo cột `original_label` để tách hai texture `hard_surface`.
- Texture được lặp (tile) khoảng 1 m mỗi ô. Đây là dữ liệu sinh ra từ bộ data nên **không commit**; script dựng lại được bằng seed cố định.
- Hạn chế đã biết: patch RUGD chụp từ camera cao hơn và ở tỉ lệ khác; texture lặp lại cũng làm sai lệch. Xem mục 10.

### 3.3 Điều kiện ánh sáng
Camera Gazebo **không tự cân bằng phơi sáng**, nên đổi ánh sáng là đổi trực tiếp giá trị pixel. Đây chính là sai lệch miền (domain shift) cần thử.

| Mã | Mô tả | Sun `diffuse` | `ambient` | Góc mặt trời |
|---|---|---|---|---|
| L1 | Rất tối (chạng vạng) | 0,25 | 0,10 | 60° |
| L2 | Âm u | 0,55 | 0,30 | 60° |
| L3 | **Chuẩn** (mặc định) | 0,90 | 0,40 | 60° |
| L4 | Chói / dư sáng | 1,50 | 0,70 | 80° |
| L5 *(tuỳ chọn)* | Nắng xiên, bóng dài | 0,90 | 0,30 | 20° |

## 4. Hành vi robot (state machine)

```
            ┌──────────────┐  đến G (odom x ≥ 3,7)   ┌───────────┐
 start ───► │  APPROACH    │ ───────────────────────► │ CROSSED ✔ │
            │ chạy thẳng +x│                           └───────────┘
            │ v = 0,20 m/s │  cổng địa hình = UNSAFE   ┌───────────┐  quay 180°   ┌──────────┐  về S   ┌────────────┐
            └──────────────┘ ───────────────────────► │   STOP    │ ───────────► │  RETURN  │ ──────► │ RETURNED ✔ │
                    │ timeout 120 s (sim)              └───────────┘               └──────────┘         └────────────┘
                    └────────────────────────────────► TIMEOUT ✘
```

- Robot giữ hướng bằng điều khiển tỉ lệ (P) trên góc yaw từ `/odom`. Đây không phải lập kế hoạch đường đi.
- Cổng địa hình chỉ được xét trong APPROACH. Khi RETURN, robot đi trên nền asphalt đã đi qua.
- Vị trí thật (ground truth) lấy từ Gazebo để **chấm điểm**, không dùng để điều khiển.

## 5. Lấy frame, ROI và tần số lấy mẫu

### 5.1 Lấy frame
- Subscribe `/oakd/rgb/preview/image_raw` với QoS **best-effort, depth 1**, và chỉ giữ **frame mới nhất**. Không xếp hàng frame cũ, để độ trễ không cộng dồn.
- Đọc ảnh bằng `np.frombuffer` theo `step` của message, không cần `cv_bridge`. **Kiểm tra `encoding`**: Ignition xuất `rgb8`, nên giữ nguyên RGB. Nếu là `bgr8` thì chuyển sang RGB (theo quy định AGENTS.md).
- **Lấy mẫu theo timer cố định `f_inf`**, không xử lý theo mỗi callback 30 Hz. Mỗi lần timer kích hoạt, robot lấy frame mới nhất, gửi đi suy luận và nhận kết quả. Nếu lần suy luận trước chưa xong thì bỏ qua lượt đó và ghi nhận là *bị bỏ lượt* (skipped).
- Mỗi lần xử lý ghi lại:
  - `frame_age` = thời gian sim hiện tại − `header.stamp`;
  - độ trễ suy luận tính theo thời gian thực;
  - **RTF** (tỉ số thời gian mô phỏng/thời gian thực) của Gazebo. Nếu RTF < 1, robot chạy chậm hơn theo giờ thực, nên phải quy đổi độ trễ sang thời gian sim.

### 5.2 Hình học ROI
Với camera nằm ngang, cao h ≈ 0,3 m, tiêu cự f = 160 / tan(0,625) ≈ 222 px, đường chân trời nằm ở hàng v₀ = 120. Hàng ảnh v nhìn thấy mặt đất ở khoảng cách:

  d(v) = h · f / (v − v₀)

| Dải ROI | Hàng ảnh | Khoảng cách mặt đất | Patch (stride ngang 32 px) |
|---|---|---|---|
| **Gần** (dùng để quyết định) | 176–240 | ~0,55 → 1,19 m | 9 |
| Xa (chỉ ghi log) | 144–208 | ~0,76 → 2,8 m | 9 |

Giá trị h thật lấy từ TF `base_link → oakd_rgb_camera_optical_frame` ở giai đoạn P0. Bảng trên sẽ được tính lại theo h thật.

### 5.3 Chọn tần số lấy mẫu `f_inf`
Đã đo trên máy này (1 nhân, 1 luồng BLAS): với **9 patch** mỗi frame, trích đặc trưng tốn khoảng 20 ms, model SVM hoặc RF tốn khoảng 15 ms, tổng **t_lat ≈ 35–40 ms**. Tức là trần khoảng 25 Hz, *chưa tính* CPU mà Gazebo dùng.

**Ràng buộc an toàn:** cổng cần N frame để quyết định (mục 5.4). Trong thời gian đó robot vẫn đang chạy, nên:

  v · (N / f_inf + t_lat) + d_brake ≤ d_detect − d_safe

với d_detect ≈ 1,0 m (mép trên của dải gần), d_safe = 0,3 m (dừng cách mép ít nhất 0,3 m), d_brake ≈ 0,05 m, v = 0,2 m/s, N = 5:

  f_inf ≥ N·v / (d_detect − d_safe − d_brake − v·t_lat) = 1,0 / 0,64 ≈ **1,6 Hz**

**Chọn `f_inf = 10 Hz`:**
- dư khoảng 6 lần so với mức an toàn tối thiểu;
- chỉ chiếm khoảng 40% thời gian của 1 nhân, phần còn lại để Gazebo dùng (máy nóng nhanh khi tải nhiều nhân);
- mỗi lần quyết định robot đi thêm khoảng 0,10 m, nhỏ hơn nhiều so với dải gần 0,64 m.

Giai đoạn P0 sẽ đo lại khi Gazebo đang chạy. Nếu bị bỏ lượt > 5% hoặc RTF < 0,8 thì hạ `f_inf` xuống 5 Hz (vẫn đạt điều kiện ≥ 1,6 Hz). Có tuỳ chọn thí nghiệm phụ quét `f_inf` ∈ {2, 5, 10, 20} Hz ở L3 để kiểm chứng H3.

### 5.4 Luật quyết định (giống nhau cho mọi model)
1. Mỗi frame: lấy dự đoán của 9 patch ở dải gần. Frame được tính là **UNSAFE** nếu ≥ 50% số patch **không phải** `hard_surface`.
2. Lọc theo thời gian: cổng chuyển sang **UNSAFE** khi **≥ 3 trong 5 frame gần nhất** là UNSAFE. Lọc này loại nhiễu từ một frame lẻ.
3. Luật này chỉ dùng **nhãn dự đoán**, để công bằng giữa các model: SVM hiện không có xác suất đã calibrate, còn RF có `predict_proba`. Độ tin cậy vẫn được ghi log để phân tích sau.

### 5.5 Kết quả đo P0 (2026-12-11, đã kiểm chứng)

| Mục | Giá trị đo |
|---|---|
| RTF (headless, `nice 10`) | ≈ 0,40–0,42, nên camera 30 Hz theo sim chỉ còn ≈ 12 Hz theo giờ thực |
| Camera | `/oakd/rgb/preview/image_raw`, `rgb8`, 320×240, HFOV 1,25 rad, f ≈ 222 px |
| Độ cao camera (TF `base_link` → `oakd_rgb_camera_optical_frame`) | h = 0,244 m, x = −0,06 m |
| Dải gần (hàng 176–240), tính lại với h = 0,244 | khoảng cách tới camera ≈ 0,45–0,97 m |
| Pose chấm điểm | `/sim_ground_truth_pose` là `nav_msgs/Odometry`, QoS best-effort (phải subscribe bằng `sensor_data`) |

**Đổi thiết kế:**
- **Không dùng `/undock`.** Action nhận goal nhưng robot không rời dock: motion_control báo hazard BACKUP_LIMIT và cũng bỏ qua `/cmd_vel`.
- **Điều khiển trực tiếp** qua `/diffdrive_controller/cmd_vel_unstamped`, bỏ qua motion_control nên không có reflex. Vì đây là world phẳng, không có vật cản, nên điều này chấp nhận được.
- **Khởi động:** robot spawn tại (−4, 0) với yaw = π, quay tại chỗ về yaw 0 (P-control trên yaw), rồi mới vào APPROACH.
- **Trượt bánh:** khi robot còn chạm dock, odom báo đi 1 m nhưng thực tế chỉ ≈ 0,39 m. Vì vậy mọi phép chấm điểm đều dùng ground truth, còn odom chỉ dùng cho điều khiển. Đã kiểm chứng: chạy thẳng 2 m với heading-hold, sai lệch y < 0,02 m.
- **Mọi tốc độ** (`f_inf`, timeout, v) đều tính theo **thời gian sim**. Ví dụ 10 Hz sim ≈ 4 Hz giờ thực, nên CPU dư tải.

## 6. Kiến trúc phần mềm

```
┌──────────── Ignition Gazebo (world + TB4) ────────────┐
│  camera 320×240@30Hz        /odom        pose thật    │
└───────┬───────────────────────┬────────────┬──────────┘
        │ ros_gz_bridge         │            │
┌───────▼───────────────────────▼────────────▼──────────┐
│ terrain_gate_node  (/usr/bin/python3 3.10 + rclpy)     │
│  • nhận frame mới nhất  • timer f_inf  • state machine │
│  • /cmd_vel             • log CSV từng lần + từng trial│
└───────┬───────────────────────────────────▲────────────┘
        │ frame RGB (bytes + header JSON)   │ nhãn, độ tin cậy, thời gian
        │ socket localhost (stdlib multiprocessing.connection, send_bytes)
┌───────▼───────────────────────────────────┴────────────┐
│ inference_server  (conda ml 3.11)                       │
│  ROI → patch 64×64 → FeatureExtractor → model.predict   │
│  --model {svm, random_forest, knn, cnn, ensemble,       │
│           oracle, always_go}  --run-id <checkpoint>     │
└─────────────────────────────────────────────────────────┘
```

- Hai tiến trình chỉ gửi cho nhau **bytes thô cùng header JSON** (không gửi đối tượng numpy qua pickle), vì numpy 1.21 và numpy 2.x không tương thích nhau.
- Logic ROI → patch → dự đoán được đặt trong `src/inference/realtime_predictor.py` (hiện là TODO), để tái sử dụng cho demo video thực tế sau này.
- **Tuỳ chọn model:** `--model` chọn loại model, `--run-id` chọn checkpoint (mặc định là lần chạy mới nhất trong `checkpoints/<model>/`). Model chỉ được nạp nếu `metadata.json` có `class_names` đúng 4 lớp, nên không lẫn checkpoint cũ 5 lớp.
- **Baseline để kiểm tra hệ thống:**
  - `oracle` trả về nhãn đúng của ô vuông theo pose thật, dùng để kiểm tra bộ điều khiển và hình học ROI. Kết quả của nó phải đúng 100%.
  - `always_go` luôn trả về `hard_surface`, cho biết tỉ lệ vào nhầm vùng cấm khi không có cổng địa hình.

## 7. Ma trận thí nghiệm

| Yếu tố | Mức |
|---|---|
| Địa hình ô vuông T | grass, gravel, mulch, hard_surface (concrete) — 4 |
| Ánh sáng | L1–L4 (L5 tuỳ chọn) — 4 |
| Model | svm, random_forest (+ knn, cnn, ensemble khi có checkpoint 4 lớp); oracle, always_go chỉ chạy ở L3 |
| Lặp lại | 5 lần, mỗi lần xê dịch ngẫu nhiên vị trí xuất phát: y ∈ [−0,3; 0,3] m, yaw ∈ [−5°; 5°], seed cố định |

Lượt chính: 4 × 4 × 2 × 5 = **160 trial**, mỗi trial khoảng 60–90 s thời gian sim, tổng khoảng **3–4 giờ**. Chạy Gazebo không có giao diện (`-s`), runner tự động, chạy tiếp được nếu bị ngắt, với `nice 19` và 1 nhân cho suy luận như khi train.

## 8. Chỉ số và cách chấm điểm

**Cấp trial** (đúng hay sai được chấm bằng pose thật từ Gazebo):

| Chỉ số | Định nghĩa |
|---|---|
| **Quyết định đúng** | T = hard_surface → kết thúc CROSSED. T khác → kết thúc RETURNED và **chưa từng** chạm vào ô vuông |
| **Vào nhầm vùng cấm** (lỗi nghiêm trọng) | T ≠ hard_surface nhưng thân robot đi vào ô vuông |
| **Từ chối nhầm** | T = hard_surface nhưng robot quay về |
| Khoảng cách dừng | khoảng cách từ mũi robot tới mép ô vuông lúc dừng (mục tiêu ≥ 0,3 m) |
| Độ trễ quyết định | thời gian từ lúc dải gần chạm mép ô vuông đến lúc cổng chuyển sang UNSAFE |

**Cấp patch:** độ chính xác của dải gần. Nhãn đúng của từng patch được suy ra từ pose thật và hình học ROI; patch nằm vắt qua ranh giới thì bỏ qua.

**Hệ thống:** độ trễ tách theo từng phần (cắt patch, đặc trưng, model, truyền qua socket), FPS suy luận thực tế, `frame_age`, tỉ lệ bỏ lượt, RTF, nhiệt độ CPU.

**Báo cáo:**
- tỉ lệ quyết định đúng theo từng ô (T × ánh sáng × model), kèm khoảng tin cậy Wilson 95%;
- bảng tỉ lệ vào nhầm vùng cấm;
- biểu đồ Macro-F1 cấp patch theo ánh sáng;
- phân bố khoảng cách dừng.

**Lưu kết quả:**
- `results/metrics/simulation/<exp_id>/`: `trials.csv`, `frames.csv`, `config.json`
- `results/figures/<exp_id>/`
- Một vài video hoặc ảnh có lớp phủ nhãn patch, ghi rõ là **phân loại theo patch**, không phải phân đoạn ngữ nghĩa từng pixel.

## 9. Kế hoạch triển khai

| Giai đoạn | Nội dung | Đầu ra |
|---|---|---|
| **P0** | Khởi động TB4 trong world mặc định, chạy không giao diện; đo RTF, topic, encoding, h camera (TF); đo độ trễ suy luận khi Gazebo đang chạy | Ghi số đo đã kiểm chứng vào `configs/simulation.yaml` |
| **P1** | Script dựng texture từ split test; template SDF cho world + 5 mức ánh sáng; spawn TB4 tại S | `experiments/sim_tb4_terrain_gate/worlds/` (sinh ra, không commit texture) |
| **P2** | `RealtimeTerrainPredictor` (ROI → patch → batch predict), `inference_server` với `--model`; test offline bằng ảnh tổng hợp | code + unit test |
| **P3** | `terrain_gate_node` (lấy frame, timer, state machine, log) | node ROS 2 + file launch |
| **P4** | Runner cho ma trận thí nghiệm (tự chạy tiếp được, chấm điểm bằng pose thật); chạy `oracle` trước để kiểm tra hệ thống | `trials.csv` |
| **P5** | Notebook phân tích + hình | `src/evaluation/` hoặc `experiments/` |

## 10. Rủi ro và hạn chế

- **Sai lệch miền:**
  - Patch RUGD được cắt từ ảnh 688×550 chụp ở độ cao và tỉ lệ khác.
  - Camera TB4 thấp (~0,3 m) và có phối cảnh mạnh: một patch 64 px ở hàng dưới phủ vùng mặt đất khác hẳn trong dataset.
  - Có thể thử thêm tuỳ chọn **phóng ảnh trước khi cắt patch** để khớp tỉ lệ hạt (texture), như một thí nghiệm phụ.
- **Texture lặp lại** và ánh sáng Gazebo chưa chân thực, nên kết quả mô phỏng **không** đại diện cho độ chính xác ngoài đời thật.
- **CPU nóng:** Gazebo cộng với suy luận. Hạn chế bằng cách chạy không giao diện, `nice`, 1 nhân cho suy luận, và ghi lại nhiệt độ.
- **RTF < 1:** mọi chỉ số thời gian đều được ghi theo cả thời gian sim lẫn thời gian thực.
- Hiện chỉ có **SVM và RF** có checkpoint 4 lớp. KNN, CNN và Ensemble sẽ được thêm vào ma trận khi có checkpoint.

## 11. Câu hỏi cần chốt

1. Đồng ý dùng **Gazebo** thay Isaac Sim cho thí nghiệm này?
2. Kích thước world (12 m, ô vuông 3 m, S/G cách tâm 4 m) và tốc độ 0,2 m/s có phù hợp không?
3. Có thêm mức ánh sáng L5 (bóng dài) và thí nghiệm phụ quét `f_inf` không?
4. Số lần lặp mỗi ô: 5 (khoảng 3–4 giờ) hay 3 (khoảng 2 giờ)?
