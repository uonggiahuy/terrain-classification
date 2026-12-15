# Cách triển khai thực nghiệm Semantic Costmap + Nav2

Tài liệu này giải thích từng bước của thực nghiệm: làm gì, bằng tham số nào và vì sao. Kết quả và giới hạn nằm trong [README.md](README.md).

## 1. Ý tưởng

Điểm số trên tập test chỉ cho biết mô hình phân loại từng patch tốt đến đâu. Thực nghiệm này hỏi tiếp: **sai số đó ảnh hưởng thế nào tới bản đồ, và tới robot đi theo bản đồ?**

Trong mỗi kịch bản, mọi mô hình nhận cùng ảnh, cùng cách dựng bản đồ, cùng Nav2, cùng điểm xuất phát và đích. Chỉ nhãn dự đoán khác nhau, nên khác biệt lặp lại qua các lượt có thể quy cho mô hình.

```mermaid
flowchart LR
    A["1. Dựng world<br/>make_world.py"] --> B["2. Thu 400 ảnh<br/>run_capture.sh"] --> C["3. Phân loại patch,<br/>dựng bản đồ<br/>build_maps.py"] --> D["4. Robot đi A → B<br/>run_navigation.sh"] --> E["5. Tổng hợp<br/>evaluate.py"]
    A -- "bản đồ chuẩn" --> C
```

Các bước nối với nhau bằng file trong `generated/<kịch bản>/`, nên có thể chạy lại một bước mà không cần chạy lại các bước trước.

**Phần mềm:** Ubuntu 22.04, ROS 2 Humble, Gazebo Fortress, TurtleBot 4 (`turtlebot4-simulator` 1.0.3), Nav2 1.1.20. Bước 1, 3, 5 dùng môi trường conda của dự án. Bước 2 và 4 dùng Python của hệ thống vì ROS 2 cần nó.

## 2. Bước 1: dựng địa hình

### Ba kịch bản

Mỗi map rộng 10 × 10 m, gồm một lớp nền và các vùng chữ nhật khai báo trong `scenarios/<tên>.yaml`. Map nào cũng có đủ 4 lớp.

| Kịch bản | Nền | Lớp được đi | Phần map được đi | Điều cần kiểm tra |
| --- | --- | --- | ---: | --- |
| `road` | grass | hard_surface | 30% | Trường hợp dễ, dùng làm mốc |
| `trail` | mulch | gravel | 24% | Gravel dễ bị nhầm với mulch; cạnh đó có đường xe bị cấm cũng dẫn tới B |
| `dusk` | gravel | hard_surface | 24% | Thiếu sáng; mulch chặn đường thẳng, nếu mở nhầm thì robot đi tắt qua vùng cấm |

`road` và `trail` dùng mức sáng L3 (nắng 0,90, sáng nền 0,40). `dusk` dùng L1 (0,25 và 0,10).

### Hình dạng mặt đất

Mỗi map có một trường độ cao trên lưới 5 cm, là tổng của hai phần:

- **Mặt đất lượn:** nhiễu Gauss, độ dài tương quan 1,5 m, độ lệch chuẩn 4 cm.
- **Độ gồ ghề của từng lớp:** grass và mulch gồ ghề nhất (5–6 cm), gravel và hard_surface gần phẳng. Phần này giảm dần về 0 trong 30 cm sát ranh giới để các vùng nối liền, không có khe hở.

Chênh lệch cao thấp toàn map là 35 cm (`road`, `dusk`) và 49 cm (`trail`). Mỗi vùng được xuất thành một mesh, dùng cho **cả hiển thị lẫn va chạm**, nên robot thật sự lăn trên bề mặt nhìn thấy.

Gravel phải làm khá phẳng vì bánh phụ của TurtleBot 4 chỉ cách đất 2–4 mm;`tests/test_semantic_nav_scenarios.py` kiểm tra điều này: 95% vị trí trên đường được đi phải có độ mấp mô dưới 4 mm. Giá trị đo được là 1,5–2,2 mm; chỗ cao nhất là 5,5 mm trên `trail`.

### Texture

Mỗi lớp có một texture 4 × 4 m, lặp lại liền mạch:

1. Lấy patch của **tập test RUGD**, purity từ 0,99, để mô hình không gặp lại ảnh đã học.
2. Chọn 6 khung hình có màu gần trung vị của lớp nhất. Không dùng dự đoán của mô hình để chọn, tránh thiên vị.
3. Ghép bằng *image quilting*: đặt các mảnh 96 px chồng nhau 32 px, rồi cắt theo đường có sai khác màu nhỏ nhất.

Tỉ lệ là 256 px/m, tức một patch 64 px ứng với 0,25 m.

### Điểm A và B

Cờ xanh là A, cờ đỏ là B; vòng đỏ có bán kính 0,5 m, bằng sai số đích khi chấm điểm. Các vật này không có va chạm và bị ẩn khỏi camera thu ảnh, nên không ảnh hưởng tới robot hay mô hình.

## 3. Bước 2: thu ảnh

Một giàn 4 camera được dịch chuyển qua lưới 10 × 10 vị trí, cách nhau 1 m: 100 vị trí × 4 hướng = **400 ảnh mỗi map**.

- **Giống camera của robot:** ảnh 320 × 240, góc nhìn ngang 71,6°, cao 0,2435 m, theo camera OAK-D trên TurtleBot 4.
- **Bám mặt đất:** tại mỗi vị trí, giàn lấy độ cao và độ nghiêng của mặt phẳng khớp với địa hình trong bán kính 17 cm.
- **Tránh ảnh cũ:** sau mỗi lần dịch chuyển, bỏ qua 3 khung hình rồi mới lưu.

Vị trí camera ghi trong `poses.csv`. Mọi mô hình dùng chung bộ ảnh này. Ảnh được thu **trước** khi robot chạy, nên đây là bản đồ dựng sẵn, không phải nhận diện trong lúc đi.

## 4. Bước 3: từ ảnh đến bản đồ

### Cắt patch

Mỗi ảnh cho 18 patch 64 × 64: hai hàng bắt đầu từ dòng 160 và 176, mỗi hàng 9 patch cách nhau 32 px. Chúng phủ mặt đất cách camera 0,45–1,35 m. Bỏ các patch nhìn ra ngoài map, còn **6.120 patch mỗi map**.

### Phân loại

Cả 5 mô hình chạy qua `src.inference.TerrainClassifier`, dùng checkpoint đã khóa và không huấn luyện lại. Mô hình thiếu trọng số được ghi là `skipped`.

### Chiếu xuống mặt đất

Camera nhìn ngang nên tính được điểm trên mặt đất của pixel `(u, v)`:

```text
f     = (320 / 2) / tan(hfov / 2) = 221,8 px
trước = 0,2435 · f / (v − 120)
trái  = −(u − 160) / f · trước
```

Sau đó xoay và tịnh tiến theo vị trí camera. Phép tính coi mặt đất quanh camera là phẳng, nên chỗ gồ ghề có sai lệch nhỏ. Sai lệch này như nhau với mọi mô hình.

### Bỏ phiếu

Mỗi patch lấy 16 × 16 điểm, mỗi điểm bỏ một phiếu cho lớp dự đoán vào ô 0,25 m chứa nó. Ô nhận lớp nhiều phiếu nhất. Ô không có phiếu để `Unknown`, không bao giờ điền bằng đáp án. Trong lần chạy này, mọi ô đều được quan sát.

### Đổi sang costmap

| Ô | Giá trị | Ý nghĩa với robot |
| --- | ---: | --- |
| Lớp được đi | 0 | Đi được |
| Lớp khác | 100 | Cấm |
| Unknown | −1 | Cấm |

**Bản đồ chuẩn** được tạo thẳng từ thiết kế trong file YAML và đi qua cùng cách đổi này. Nó cho biết robot đi tốt đến đâu khi bản đồ đúng hoàn toàn.

## 5. Bước 4: điều hướng

### Cấu hình Nav2

Dùng cấu hình gốc của TurtleBot 4: planner NavFn, controller DWB, tốc độ tối đa 0,26 m/s, vùng đệm quanh ô cấm 0,45 m. Chỉ thay đổi những điểm sau, giống nhau cho mọi bản đồ:

| Thay đổi | Lý do |
| --- | --- |
| Bỏ các lớp laser | Map không có vật cản; semantic map phải là nguồn thông tin duy nhất |
| Không đi qua ô Unknown | Chưa quan sát thì không được coi là an toàn |
| Thay AMCL bằng vị trí thật từ Gazebo | Để sai số định vị không lẫn vào sai số của mô hình |
| Tắt node `motion_control` | Node này gửi vận tốc 0 liên tục và chặn Nav2; các phản xạ an toàn cũng tắt theo |

### Một lượt chạy

1. Đặt robot tại A, chờ 6 giây rồi kiểm tra robot lệch A không quá 0,1 m.
2. Xin planner đường đi ban đầu và lưu lại.
3. Gửi đích B. Nav2 tự lái, tự lập lại đường khi cần.
4. Ghi vị trí thật của robot trong suốt quá trình.
5. Dừng khi Nav2 báo xong, báo lỗi, hoặc quá 300 giây mô phỏng.

Mỗi bản đồ chạy 5 lượt. Tổng cộng: 3 map × 6 bản đồ × 5 lượt = **90 lượt**, mỗi lượt khoảng 1,5 phút.

Kết quả được ghi ngay sau từng lượt. Nếu bị ngắt, chạy lại `run_navigation.sh` sẽ bỏ qua các lượt đã có.

## 6. Bước 5: chấm điểm

| Mức | Chỉ số | Cách tính |
| --- | --- | --- |
| Patch | Accuracy, Macro-F1 | Chỉ tính patch có ít nhất 80% diện tích thuộc một lớp |
| Bản đồ | Accuracy, mIoU | So từng ô với bản đồ chuẩn |
| Bản đồ | FP | Tỉ lệ ô cấm bị mở nhầm: nguy hiểm |
| Bản đồ | FN | Tỉ lệ ô được đi bị chặn nhầm: làm hẹp đường |
| Robot | Tới đích | Nav2 báo thành công **và** robot cách B không quá 0,5 m |
| Robot | Vi phạm | Tâm robot có lúc nào nằm trên vùng cấm **thật** hay không |
| Robot | Quãng đường, thời gian | Trung bình các lượt tới đích, theo thời gian mô phỏng |

Vi phạm được chấm theo địa hình thật, không theo bản đồ của mô hình. Vì vậy robot đi đúng theo một bản đồ sai vẫn bị tính lỗi.

## 7. Những điểm giữ cho so sánh công bằng

- Một bộ ảnh cho mọi mô hình; texture chọn theo màu, không theo dự đoán.
- Nhãn thật chỉ dùng để chấm điểm và tạo bản đồ chuẩn, không dùng để sửa bản đồ của mô hình.
- Texture và độ cao dùng seed 42, nên dựng lại được cùng một địa hình.
- Chỉ so sánh trong cùng kịch bản, vì ba map khác nhau ở nhiều yếu tố cùng lúc.

**Về 90 lượt trong kết quả:** 45 lượt của bản đồ chuẩn, SVM và Random Forest chạy trước khi có `TerrainClassifier`. Khi dựng lại bản đồ bằng API mới, các file costmap giống hệt từng byte, nên những lượt này được giữ lại. Nguồn gốc ghi trong `provenance.json` của từng lần chạy.

## 8. Chạy lại

```bash
cd experiments/sim_tb4_semantic_nav
python make_world.py                          # cả 3 map
for s in road trail dusk; do
  ./run_capture.sh $s                         # 1–2 phút
  python build_maps.py --scenario $s          # khoảng 1 phút
  ./run_navigation.sh $s false                # 30 lượt, khoảng 50 phút
done
python evaluate.py
```

Đổi `false` thành `true` để xem robot chạy trong Gazebo. Không chạy việc nặng cùng lúc: CPU quá tải từng làm hỏng một số lượt.

| Sự cố | Cách xử lý |
| --- | --- |
| `Nav2 did not become active` | Lỗi giao tiếp ROS lúc khởi động; chạy lại lệnh, các lượt đã xong được giữ |
| Robot không nhận lệnh hoặc nhận lệnh lạ | Có một Nav2 khác đang chạy; đặt `ROS_DOMAIN_ID` và `IGN_PARTITION` riêng |
| Mô hình bị `skipped` | Thiếu checkpoint; xem mục "Cài đặt" trong `README.md` ở thư mục gốc |

## 9. Kết quả nằm ở đâu

| Nội dung | Vị trí |
| --- | --- |
| Điểm patch và bản đồ | `results/metrics/simulation/<exp_id>/maps.json` |
| Từng lượt chạy | `results/metrics/simulation/<exp_id>/navigation_trials.csv` |
| Bảng chung của 3 map | `results/metrics/simulation/semantic_nav_comparison/comparison.csv` |
| Hình bản đồ và quỹ đạo | `results/figures/<exp_id>/`, `results/figures/semantic_nav_comparison/` |
| World, ảnh, log, quỹ đạo thô | `generated/<kịch bản>/` (không đưa lên Git) |
