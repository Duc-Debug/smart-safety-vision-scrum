# Quy tắc ghép Người – Mũ bảo hộ & Kế hoạch kiểm thử (US06)

> **User Story:** `[US06][P0] Chốt và kiểm thử quy tắc ghép người với mũ` (Sprint 1 — Chốt demo)  
> **Mô tả:** Là cán bộ an toàn, tôi muốn mũ được ghép đúng người để giảm cảnh báo sai.  
> **Mã nguồn chuẩn hóa:** `engine/rule_engine.py` (`SafetyRuleEngine`)  
> **Bộ kiểm thử tự động:** `tests/test_person_helmet_matching.py`

---

## 1. Mục tiêu & Tiêu chí nghiệm thu

Tài liệu này chốt chính thức công thức hình học, các ngưỡng cấu hình, thuật toán phân giải tranh chấp 1–1 và bộ ca kiểm thử cho quy tắc ghép `person` – `helmet` nhằm đáp ứng 3 tiêu chí nghiệm thu của **US06**:

1. Thống nhất công thức và ngưỡng ghép trong `SafetyRuleEngine` và cập nhật test plan.
2. Kiểm thử đầy đủ các nhóm tình huống: **có mũ**, **thiếu mũ**, **sát ngưỡng**, và **hai người đứng gần một mũ**.
3. Đảm bảo bất biến: **một chiếc mũ chỉ được gán cho tối đa một người**.

---

## 2. Công thức & Ngưỡng ghép thống nhất

### 2.1. Ước lượng vùng đầu (`HeadRegion`)

1. **Từ khung `person` phát hiện (`estimate_head_and_torso`):**  
   Cho `person_bbox = [x1, y1, x2, y2]` với $w = \max(0, x_2 - x_1)$ và $h = \max(0, y_2 - y_1)$:
   - $\text{head\_x1} = x_1 + 0.15 \cdot w$
   - $\text{head\_x2} = x_2 - 0.15 \cdot w$ *(thu hẹp 15% mỗi bên ngang để tránh lấn sang đầu người đứng sát cạnh)*
   - $\text{head\_y1} = \max(0.0,\; y_1 - 0.08 \cdot h)$ *(mở rộng 8% lên trên để bao trọn chóp mũ)*
   - $\text{head\_y2} = y_1 + 0.30 \cdot h$

2. **Từ khung `vest` độc lập khi detector bỏ sót `person` (`infer_person_from_vest`):**  
   Chỉ kích hoạt khi tâm `vest` không nằm trong bất kỳ `person_bbox` nào đã phát hiện (có biên đáy `PERSON_BOTTOM_MARGIN_PIXELS = 15.0` px).  
   Cho `vest_bbox = [vx1, vy1, vx2, vy2]` với $vw = \max(0, vx_2 - vx_1)$ và $vh = \max(0, vy_2 - vy_1)$:
   - $\text{head\_x1} = \max(0.0,\; vx_1 - 0.05 \cdot vw)$
   - $\text{head\_x2} = \min(\text{img\_w},\; vx_2 + 0.05 \cdot vw)$ *(nếu có `img_w`)*
   - $\text{head\_y1} = \max(0.0,\; vy_1 - 0.55 \cdot vh)$
   - $\text{head\_y2} = vy_1 + 0.15 \cdot vh$

### 2.2. Điều kiện đủ tư cách ghép (`match_helmet_to_head`)

Cho khung mũ `helmet_bbox = [hx1, hy1, hx2, hy2]` và vùng đầu `head_bbox`:

1. **Điều kiện khung hợp lệ:** Cả `helmet_bbox` và `head_bbox` phải có diện tích dương (`has_positive_area`: chiều rộng $> 10^{-6}$ và chiều cao $> 10^{-6}$). Khung suy biến bằng 0 sẽ bị loại bỏ.
2. **Tâm khung mũ:** $(hx, hy) = \left(\frac{hx_1 + hx_2}{2},\; \frac{hy_1 + hy_2}{2}\right)$.
3. **Tỉ lệ diện tích giao (Containment Ratio):**
   $$\text{inter\_ratio} = \frac{\text{Area}(\text{helmet\_bbox} \cap \text{head\_bbox})}{\text{Area}(\text{helmet\_bbox})}$$
4. **Điều kiện ghép kép (OR):** Một cặp `(worker, helmet)` đủ điều kiện ghép khi và chỉ khi thỏa **ít nhất một** trong hai vế:
   - **Point-in-Box:** $\text{head\_x1} \le hx \le \text{head\_x2}$ và $\text{head\_y1} \le hy \le \text{head\_y2}$; **HOẶC**
   - **Intersection Ratio:** $\text{inter\_ratio} + \varepsilon \ge \theta$, với ngưỡng $\theta = 0.30$ và dung sai số thực $\varepsilon = 10^{-9}$ (`RATIO_EPSILON`) nhằm tránh lỗi làm tròn IEEE-754 ngay tại biên `0.30`.

### 2.3. Phân giải tranh chấp & Ràng buộc độc quyền 1–1

- **Ưu tiên giai đoạn:** Các `PersonDetected` (Bước 1) được ghép trước; các `InferredPersonFromVest` (Bước 2) chỉ được phép ghép với tập mũ chưa sử dụng (`used_helmets`).
- **Sắp xếp toàn cục trong từng giai đoạn:** Với mọi cặp `(worker, helmet)` đủ điều kiện, tính khoảng cách Euclid từ tâm mũ đến tâm `head_bbox`:
  $$d = \sqrt{(hx - \text{head\_cx})^2 + (hy - \text{head\_cy})^2}$$
  Các cặp ứng viên được sắp xếp tăng dần theo bộ khóa tất định:
  ```text
  (round(dist, 6), -round(inter_ratio, 6), -helmet.conf, worker_idx, helmet_idx)
  ```
  1. Ưu tiên mũ **gần tâm vùng đầu nhất**.
  2. Nếu hòa khoảng cách, ưu tiên cặp có **tỉ lệ diện tích giao lớn hơn**.
  3. Nếu vẫn hòa, ưu tiên phát hiện mũ có **độ tin cậy `conf` cao hơn**.
  4. Cuối cùng ổn định theo chỉ số `(worker_idx, helmet_idx)`.
- **Khóa độc quyền 1–1:** Khi duyệt danh sách đã sắp xếp, chỉ gán khi `worker` chưa có mũ và `helmet` chưa nằm trong `used_helmets`. Do đó:
  - Mỗi người nhận **tối đa 1 chiếc mũ**.
  - Mỗi chiếc mũ chỉ được gán cho **tối đa 1 người** (không phụ thuộc thứ tự danh sách phát hiện đầu vào).

### 2.4. Bảng tổng hợp hằng số & ngưỡng cấu hình

| Hằng số trong `SafetyRuleEngine` | Giá trị chốt | Ý nghĩa |
| :--- | :---: | :--- |
| `HELMET_HEAD_RATIO_THRESHOLD` | `0.30` | Ngưỡng tỉ lệ diện tích mũ nằm trong `head_bbox` (người phát hiện) |
| `INFERRED_HELMET_HEAD_THRESHOLD` | `0.30` | Ngưỡng tỉ lệ diện tích mũ nằm trong `inferred_head_bbox` (người nội suy từ vest) |
| `VEST_TORSO_RATIO_THRESHOLD` | `0.25` | Ngưỡng tỉ lệ diện tích áo vest nằm trong `torso_bbox` |
| `CLIPPED_BORDER_PIXELS` | `5.0` px | Ngưỡng mép trên khung hình xác định `HeadRegionOccludedOrClipped` (`R05`) |
| `PERSON_BOTTOM_MARGIN_PIXELS` | `15.0` px | Biên mở rộng đáy `person_bbox` để chặn tạo người ảo trùng từ áo vest |
| `RATIO_EPSILON` | `1e-9` | Dung sai dấu phẩy động IEEE-754 tại đúng biên ngưỡng |

---

## 3. Kế hoạch kiểm thử (Test Plan)

### 3.1. Lệnh chạy kiểm thử tự động

Tại thư mục gốc dự án (`smart-safety-vision-scrum`):

```bash
python -m unittest discover -s tests -v
```

### 3.2. Ma trận ca kiểm thử (`tests/test_person_helmet_matching.py`)

| Mã TC | Nhóm kiểm thử | Tên test case | Kịch bản & Dữ liệu đầu vào | Kết quả kỳ vọng |
| :--- | :--- | :--- | :--- | :--- |
| `TC-F01` | Công thức hình học | `test_head_and_torso_region_formula` | Khung `person` bình thường và sát mép trên ảnh | Đúng tọa độ `head_bbox`, `torso_bbox`, cắt biên trên tại `0.0` |
| `TC-F02` | Công thức hình học | `test_intersection_ratio_calculation` | Bao trọn (`1.0`), giao một phần (`0.5`), tách rời (`0.0`), diện tích `0` | Trả về đúng tỉ lệ `intersection_area / item_area` |
| `TC-H01` | Ca có mũ | `test_person_with_helmet_and_vest_is_compliant_r01` | 1 người + 1 mũ trong `head_bbox` + 1 áo vest | `COMPLIANT` (`R01`), có `HelmetAssociated` & `matched_helmet_bbox` |
| `TC-H02` | Ca có mũ | `test_person_with_helmet_without_vest_is_warning_r02` | 1 người + 1 mũ trong `head_bbox`, không có áo vest | `WARNING_NO_VEST` (`R02`), `helmet_ok = 1` |
| `TC-H03` | Ca có mũ | `test_helmet_matched_by_intersection_ratio_when_center_outside_head` | Tâm mũ nằm ngoài `head_bbox` nhưng `inter_ratio = 0.40 >= 0.30` | Được ghép (`HelmetAssociated`, `R02`) |
| `TC-H04` | Ca có mũ | `test_person_near_top_border_with_helmet_is_still_compliant` | `head_y1 <= 5px` nhưng có mũ khớp vùng đầu + vest | Vẫn kết luận `COMPLIANT` (`R01`), không bị đánh `R05` |
| `TC-M01` | Ca thiếu mũ | `test_person_without_any_helmet_in_scene_is_danger_r03` | 1 người, không có mũ trong khung hình | `DANGER_NO_HELMET` (`R03`), `matched_helmet_bbox = None` |
| `TC-M02` | Ca thiếu mũ | `test_helmet_held_at_waist_or_on_ground_is_not_matched` | Mũ cầm ngang hông (trong `person_bbox` nhưng ngoài `head_bbox`) hoặc dưới đất | Không ghép mũ, `DANGER_NO_HELMET` (`R03`) |
| `TC-M03` | Ca thiếu mũ | `test_inferred_worker_from_vest_without_helmet_is_danger_r04` | Chỉ có áo vest độc lập, không có mũ phía trên | `InferredPersonFromVest`, `DANGER_NO_HELMET` (`R04`) |
| `TC-M04` | Ca thiếu mũ | `test_clipped_head_without_helmet_is_insufficient_evidence_r05` | `head_y1 <= 5px`, không có mũ | `INSUFFICIENT_EVIDENCE` (`R05`) |
| `TC-M05` | Ca thiếu mũ | `test_degenerate_zero_area_helmet_is_ignored` | Khung mũ suy biến diện tích `0` nằm trong `head_bbox` | Bị loại bỏ, không ghép (`R03`) |
| `TC-B01` | Ca sát ngưỡng | `test_below_threshold_029_not_matched` | Tâm mũ ngoài `head_bbox`, `inter_ratio = 0.29` | Không ghép (`R03`) |
| `TC-B02` | Ca sát ngưỡng | `test_just_below_threshold_0299_not_matched` | Tâm mũ ngoài `head_bbox`, `inter_ratio = 0.299` | Không ghép (`R03`) |
| `TC-B03` | Ca sát ngưỡng | `test_exact_threshold_030_matched` | Tâm mũ ngoài `head_bbox`, `inter_ratio = 0.30` đúng biên | Được ghép (`HelmetAssociated`, `R02`) |
| `TC-B04` | Ca sát ngưỡng | `test_exact_threshold_030_with_ieee754_float_drift_matched` | Tọa độ số thực `(40.3 - 37.3) / 10.0` (lệch IEEE-754 ~`1e-16`) | Được ghép nhờ `RATIO_EPSILON = 1e-9` |
| `TC-B05` | Ca sát ngưỡng | `test_above_threshold_031_matched` | Tâm mũ ngoài `head_bbox`, `inter_ratio = 0.31` | Được ghép (`HelmetAssociated`, `R02`) |
| `TC-B06` | Ca sát ngưỡng | `test_point_in_box_corner_boundary_when_ratio_below_030` | `inter_ratio = 0.25 < 0.30`, tâm đặt đúng góc biên `head_bbox` vs lệch ngoài `0.02px` | Đúng biên -> ghép; lệch ngoài `0.02px` -> không ghép |
| `TC-C01` | 2 người gần 1 mũ & 1–1 | `test_two_people_near_one_helmet_assigns_only_closer_person_order_independent` | 2 người chồng vùng đầu quanh 1 mũ, đảo ngược thứ tự `[A, B]` và `[B, A]` | Chỉ người gần tâm mũ hơn được gán (`helmet_ok = 1`, `danger = 1`) |
| `TC-C02` | 2 người gần 1 mũ & 1–1 | `test_two_people_equidistant_from_one_helmet_breaks_tie_by_overlap_ratio` | 2 người cách tâm mũ bằng nhau (`dist = 20.0`), tỉ lệ giao khác nhau | Người có `inter_ratio` lớn hơn thắng hòa tất định; chỉ 1 người nhận mũ |
| `TC-C03` | 2 người gần 1 mũ & 1–1 | `test_two_adjacent_people_with_two_helmets_match_their_own_helmets` | 2 người đứng sát nhau cùng đội mũ | Mỗi người khớp đúng mũ của mình (1–1) |
| `TC-C04` | 2 người gần 1 mũ & 1–1 | `test_one_person_with_two_candidate_helmets_takes_only_closest_leaving_other_available` | 1 người có 2 mũ ứng viên, người thứ 2 đứng cạnh | Người 1 lấy mũ gần nhất, mũ còn lại gán cho người 2 |
| `TC-C05` | 2 người gần 1 mũ & 1–1 | `test_detected_person_and_inferred_vest_worker_cannot_share_one_helmet` | 1 `person` và 1 `vest` độc lập cùng giao với 1 mũ | Tối đa 1 người được gán mũ (`matched == 1`) |
| `TC-C06` | 2 người gần 1 mũ & 1–1 | `test_two_inferred_vest_workers_near_one_helmet_order_independent` | 2 `vest` độc lập cạnh tranh 1 mũ, đảo thứ tự `[v1, v2]` và `[v2, v1]` | Người nội suy gần tâm mũ hơn thắng trong mọi thứ tự; chỉ 1 mũ được gán |
| `TC-C07` | Kiểm chứng ảnh mẫu | `test_demo_images_one_to_one_exclusivity_invariant` | Chạy `YOLOv8s` + NMS + `SafetyRuleEngine` trên toàn bộ `docs/demo_image/*.jpg` | Không có mũ nào bị gán trùng cho $\ge 2$ người; số liệu tổng hợp nhất quán |

---

## 4. Đối chiếu trên bộ ảnh mẫu (`docs/demo_image/`) với `YOLOv8s`

| Ảnh mẫu | Kích thước | `person` | `helmet` | `helmet_ok` | `danger_no_helmet` | `insufficient_evidence` | Bất biến 1 mũ $\le$ 1 người |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `000015.jpg` | `690x458` | 6 | 4 | 4 | 2 | 0 | Đạt (4/4 mũ duy nhất) |
| `4.jpg` | `2121x1414` | 5 | 5 | 5 | 0 | 0 | Đạt (5/5 mũ duy nhất) |
| `5.jpg` | `825x619` | 10 | 11 | 10 | 0 | 0 | Đạt (10/10 mũ duy nhất) |
| `image_from_china(391).jpg` | `1216x911` | 6 | 5 | 5 | 1 | 0 | Đạt (5/5 mũ duy nhất) |
| `image_from_china(59).jpg` | `1216x912` | 4 | 0 | 0 | 4 | 0 | Đạt (0 mũ) |
