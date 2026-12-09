# NVIDIA Isaac Sim Integration — Scaffold Only (Planned)

Thư mục `src/simulation/` dành cho giai đoạn tích hợp mô hình phân loại địa hình vào camera của robot mô phỏng trên **NVIDIA Isaac Sim**.

## Trạng thái hiện tại
- **Status:** Planned / Scaffold Only (`Not Implemented`).
- Chưa cài đặt Isaac Sim, chưa tải robot USD assets và chưa xác nhận phiên bản Isaac Sim thực tế.

## Phạm vi và giới hạn
- Chỉ thực hiện **terrain classification theo patch 64×64** từ RGB camera của robot mô phỏng (không phải pixel-level semantic segmentation).
- **Không** triển khai Reinforcement Learning, SLAM, autonomous navigation hoặc path planning trong giai đoạn hiện tại.
- **Không** tự động cài Isaac Sim, **không** tải robot assets tự động và **không** giả định API Isaac Sim theo phiên bản chưa kiểm chứng.

## Tách biệt môi trường
- Nếu phiên bản Python hoặc thư viện của Isaac Sim không tương thích với conda environment `ML-terrain` dùng cho training, phải **tách riêng môi trường chạy Isaac Sim** khỏi môi trường training (ví dụ qua adapter hoặc process/IPC tách biệt), tuyệt đối không trộn dependency vào `requirements.txt`.

## Cấu trúc module dự kiến
- `camera_interface.py`: Định nghĩa `CameraFrame` và adapter đọc RGB frame từ camera Isaac Sim.
- `terrain_classifier.py`: Cầu nối từ `CameraFrame` sang `BasePatchPredictor` / `RealtimeTerrainPredictor` trong `src/inference/`.
- `robot_demo.py`: Script điều phối demo nhận diện địa hình và đo latency/FPS theo `configs/simulation.yaml`.
