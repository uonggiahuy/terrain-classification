# Thực nghiệm Semantic Costmap + Nav2 trên Gazebo

**Mục tiêu:** đo xem sai số của mô hình phân loại ảnh hưởng thế nào tới bản đồ và tới việc robot TurtleBot 4 đi từ A đến B. Trong mỗi kịch bản, ảnh đầu vào, planner và controller giống nhau cho mọi mô hình; biến duy nhất là semantic map.

## 1. Kịch bản

| Kịch bản | Nền | Lớp được đi | Ánh sáng | Yếu tố kiểm tra |
| --- | --- | --- | --- | --- |
| `road` | grass | hard_surface | Thường (L3) | Mốc so sánh: đường rộng hình chữ S |
| `trail` | mulch | gravel | Thường (L3) | Lớp được đi dễ bị nhầm với nền; đường xe bị cấm nằm ngay cạnh |
| `dusk` | gravel | hard_surface | Tối (L1) | Đường thẳng bị chặn, phải vòng qua lối rộng 1,25 m |

## 2. Phương pháp

Chi tiết từng bước và lý do chọn tham số: [IMPLEMENTATION.md](IMPLEMENTATION.md).

1. **Địa hình.** Map 10 × 10 m. Mỗi vùng là một lưới tam giác 5 cm, dùng chung cho hiển thị và va chạm. Độ cao gồm mặt đất lượn nhẹ cộng độ gồ ghề riêng của từng lớp (`relief` trong `config.yaml`). Texture ghép từ patch RUGD của tập test. Cờ xanh là A, cờ đỏ là B; vòng đỏ là sai số đích cho phép.
2. **Thu ảnh.** Camera có thông số của TurtleBot 4, đi theo lưới 1 m × 4 hướng, bám theo độ cao và độ dốc mặt đất: 400 ảnh mỗi map. Camera này không nhìn thấy cờ.
3. **Bản đồ.** Mỗi patch được phân loại qua `src.inference.TerrainClassifier` (KNN, SVM, Random Forest, MSR-TerrainCNN, Adaptive Ensemble) rồi chiếu xuống mặt đất, giả định mặt đất phẳng cục bộ. Mỗi ô 0,25 m lấy nhãn đa số. Ô chưa quan sát để Unknown và bị cấm đi.
4. **Điều hướng.** Nav2 với cấu hình gốc của TurtleBot 4, 5 lượt cho mỗi bản đồ. Bản đồ ground truth làm đối chứng.

**Chỉ số:** (1) Accuracy, Macro-F1 của patch; (2) Accuracy, mIoU của bản đồ, FP (mở nhầm vùng cấm), FN (chặn nhầm đường); (3) tỉ lệ tới đích, vi phạm vùng cấm, quãng đường, thời gian.

## 3. Kết quả

![Ba map nhìn từ trên](../../results/figures/semantic_nav_comparison/gazebo_overview.png)

| Kịch bản | Bản đồ | Patch Macro-F1 | Accuracy bản đồ | mIoU | FP | FN | Tới đích | Quãng đường (m) | Thời gian (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `road` | Bản đồ chuẩn | – | – | – | – | – | 5/5 | 11,4 | 47,1 |
| `road` | KNN | 0,955 | 0,975 | 0,956 | 0,028 | 0,000 | 5/5 | 11,4 | 47,4 |
| `road` | SVM | 0,872 | 0,970 | 0,930 | 0,020 | 0,000 | 5/5 | 11,4 | 47,2 |
| `road` | Random Forest | 0,890 | 0,974 | 0,936 | 0,018 | 0,000 | 5/5 | 11,4 | 47,3 |
| `road` | MSR-TerrainCNN | 0,968 | 0,984 | 0,971 | 0,018 | 0,000 | 5/5 | 11,4 | 47,3 |
| `road` | Adaptive Ensemble | 0,965 | 0,983 | 0,966 | 0,016 | 0,000 | 5/5 | 11,4 | 47,0 |
| `trail` | Bản đồ chuẩn | – | – | – | – | – | 5/5 | 12,6 | 51,5 |
| `trail` | KNN | 0,964 | 0,953 | 0,909 | 0,019 | 0,010 | 5/5 | 12,6 | 51,8 |
| `trail` | SVM | 0,895 | 0,896 | 0,815 | 0,002 | 0,210 | 5/5 | 12,1 | 50,0 |
| `trail` | Random Forest | 0,889 | 0,899 | 0,824 | 0,001 | 0,231 | 5/5 | 11,9 | 51,3 |
| `trail` | MSR-TerrainCNN | 0,952 | 0,944 | 0,897 | 0,009 | 0,062 | 5/5 | 12,5 | 51,1 |
| `trail` | Adaptive Ensemble | 0,937 | 0,932 | 0,879 | 0,007 | 0,100 | 5/5 | 12,5 | 51,1 |
| `dusk` | Bản đồ chuẩn | – | – | – | – | – | 5/5 | 12,6 | 51,6 |
| `dusk` | KNN | 0,606 | 0,448 | 0,500 | 0,029 | 0,000 | 5/5 | 12,4 | 50,0 |
| `dusk` | SVM | 0,699 | 0,609 | 0,577 | 0,012 | 0,021 | 5/5 | 12,5 | 50,9 |
| `dusk` | Random Forest | 0,688 | 0,537 | 0,536 | 0,003 | 0,116 | 5/5 | 12,4 | 50,1 |
| `dusk` | MSR-TerrainCNN | 0,554 | 0,414 | 0,494 | 0,011 | 0,013 | 5/5 | 12,5 | 50,4 |
| `dusk` | Adaptive Ensemble | 0,544 | 0,409 | 0,492 | 0,007 | 0,026 | 5/5 | 12,6 | 51,7 |

Cả 90 lượt đều tới đích và tâm robot không lần nào đi vào vùng cấm.

- **Điều hướng không phân biệt được các mô hình.** Sai số bản đồ chưa đủ lớn để cắt đứt lối đi. Chưa có căn cứ để nói mô hình nào giúp robot đi tốt hơn.
- **`trail`:** SVM và Random Forest chặn nhầm 21–23% đường gravel; KNN, CNN và Ensemble chỉ 1–10%.
- **`dusk`:** mọi mô hình nhầm phần lớn gravel thành mulch. CNN nhầm mà vẫn tự tin, nên khoảng 96% patch không được chuyển cho SVM và Random Forest, và Ensemble kém theo. Robot vẫn đi đúng vì cả hai lớp đều bị cấm.

![Quỹ đạo trên từng bản đồ](../../results/figures/semantic_nav_comparison/trajectories.png)

Số liệu đầy đủ: [comparison.csv](../../results/metrics/simulation/semantic_nav_comparison/comparison.csv).

## 4. Chạy lại

Các lệnh `python` dùng môi trường conda của dự án; script `.sh` tự nạp ROS 2.

```bash
cd experiments/sim_tb4_semantic_nav
python make_world.py                    # dựng cả 3 world
./run_capture.sh trail                  # thu ảnh, khoảng 1–2 phút
python build_maps.py --scenario trail   # bản đồ của từng mô hình
./run_navigation.sh trail true          # chạy Nav2; `true` mở giao diện Gazebo
python evaluate.py                      # bảng và hình tổng hợp
```

- `run_navigation.sh` bỏ qua các lượt đã xong; thêm `--trials N` để chạy nhiều lượt hơn.
- Mô hình thiếu trọng số được ghi là `skipped`. Khi đã có trọng số (xem mục "Cài đặt" trong `README.md` ở thư mục gốc), chạy lại từ `build_maps.py`.
- Thêm kịch bản: tạo `scenarios/<tên>.yaml` và khai báo trong `scenario.py`.

## 5. Demo realtime

Ở thực nghiệm trên, bản đồ được dựng trước khi robot chạy. Trong demo này, robot khởi hành với **bản đồ trống**: mô hình nhận dạng ảnh camera trong lúc chạy, bản đồ lớn dần và Nav2 liên tục lập lại đường tới đích.

```bash
./realtime/run_demo.sh        # cần đã chạy make_world.py; mở http://127.0.0.1:8765, Ctrl+C để thoát
```

Trên trang web: chọn kịch bản, mô hình, tốc độ, đích (bấm lên bản đồ nhỏ), rồi bấm **Bắt đầu**.

- Gazebo chạy ngầm và tính vật lý, ảnh camera. Cảnh 3D trên trang web chỉ để xem; mô hình không nhìn thấy cảnh này mà nhận ảnh ở khung "Camera của robot".
- Robot biết vị trí của mình (lấy từ Gazebo) và tọa độ đích. Vùng nào đi được hoàn toàn do mô hình quyết định. Robot chỉ đi trên đất mô hình đã nhận là đi được: nó tới điểm xa nhất đã biết trên tuyến rồi nhìn tiếp.
- Mỗi patch chỉ bỏ phiếu bằng phần giữa, ô ở gần có trọng số lớn hơn, và robot đứng yên thì không cộng thêm phiếu. Khi bị kẹt, robot lùi lại và quan sát lại.
- Demo tắt các cảm biến không dùng (lidar, IR, ảnh độ sâu) để mô phỏng chạy gần thời gian thật.
- Kết quả từng lượt nằm ở `generated/realtime/` và **không** thuộc bảng 90 lượt ở trên.
- Thư viện hiển thị: three.js r160 (giấy phép MIT), lưu sẵn ở `realtime/web/vendor/` nên không cần mạng.
- Gazebo dùng card NVIDIA nếu có, vì GPU tích hợp còn phải vẽ trang web. Gazebo đôi khi lỗi lúc khởi động trên card này; demo tự mở lại, sau cùng quay về GPU tích hợp.

**Kết quả thử ngày 16/12/2026.** 16 lượt chạy hết: mỗi cặp kịch bản và mô hình một lượt, riêng CNN trên lối sỏi hai lượt. Cả 16 lượt đều tới đích. KNN trong kịch bản trời tối đi 0,29 m trong vùng cấm, các lượt khác 0 m. SVM trong kịch bản trời tối bị kẹt một lần rồi tự thoát ra.

![Bản đồ robot tự dựng và quỹ đạo](../../results/figures/realtime_demo_20261216/runs.png)

Số liệu: [runs.csv](../../results/metrics/simulation/realtime_demo_20261216/runs.csv). Đây là các lượt sau khi đã sửa cách chọn đường; các lượt trong lúc dò lỗi không được tính, trong đó có lượt thất bại. Một lượt cho mỗi trường hợp chỉ cho thấy demo hoạt động, không đủ để ước lượng tỉ lệ thành công hay so sánh mô hình.

## 6. Giới hạn

- Robot dùng vị trí thật từ Gazebo, nên kết quả không gồm sai số định vị.
- Node `motion_control` của robot bị tắt vì nó gửi vận tốc 0 liên tục và chặn Nav2; các phản xạ an toàn cũng tắt theo.
- Texture lấy từ chính RUGD, nên đây không phải độ chính xác ngoài thực địa.
- Ba kịch bản khác nhau ở nhiều yếu tố cùng lúc: chỉ so sánh các mô hình trong cùng một kịch bản.
- Mỗi bản đồ chỉ có 5 lượt và các lượt gần như trùng nhau, nên 5/5 không chứng minh tỉ lệ thành công 100%.
- Một lượt Random Forest trên `trail` mất 60 s thay vì khoảng 49 s: Nav2 báo robot không tiến được, tự lập lại đường rồi tới đích.
- Nav2 hai lần không khởi động được trước các lượt Ensemble trên `dusk` (lỗi giao tiếp ROS). Script khởi động lại Gazebo; không lượt nào bị bỏ khỏi bảng.
