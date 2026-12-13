# Mô phỏng Gazebo

Dự án chỉ chạy mô phỏng trên **Gazebo** (Ignition Fortress + ROS 2 Humble + TurtleBot 4). Cách chạy, kịch bản và giới hạn
nằm trong [experiments/sim_tb4_semantic_nav/README.md](../../experiments/sim_tb4_semantic_nav/README.md).

| File | Trạng thái |
| --- | --- |
| `semantic_mapping.py` | **Đang dùng.** Chiếu kết quả phân loại patch xuống mặt đất, dựng semantic map, đổi sang occupancy và chấm điểm map. NumPy thuần, không phụ thuộc simulator |
| `camera_interface.py`, `terrain_classifier.py`, `robot_demo.py` | **Không dùng.** Scaffold cũ cho Isaac Sim, chưa được triển khai |

Đây là phân loại theo patch 64×64, không phải phân đoạn ngữ nghĩa từng pixel.
