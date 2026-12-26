from typing import List, Dict, Tuple, Optional, Set
import math
from .schemas import DetectedObject, WorkerEvaluation, SummaryMetrics

CLASS_NAMES: Dict[int, str] = {
    0: 'boots',
    1: 'gloves',
    2: 'goggles',
    3: 'helmet',
    4: 'person',
    5: 'vest'
}


class SafetyRuleEngine:
    """Lõi suy diễn luật an toàn lao động (Rule-Based Reasoning Engine).

    Thực hiện phân tích không gian hình học (Spatial & Geometric Association),
    khởi tạo cơ sở sự kiện (Fact Base) và áp dụng chuỗi suy diễn tiến (Forward Chaining)
    để phân loại rủi ro và đánh giá tuân thủ trang bị bảo hộ cá nhân (PPE).
    """

    HELMET_HEAD_RATIO_THRESHOLD: float = 0.30
    VEST_TORSO_RATIO_THRESHOLD: float = 0.25
    INFERRED_HELMET_HEAD_THRESHOLD: float = 0.30
    CLIPPED_BORDER_PIXELS: float = 5.0
    PERSON_BOTTOM_MARGIN_PIXELS: float = 15.0
    RATIO_EPSILON: float = 1e-9

    @staticmethod
    def has_positive_area(box: List[float]) -> bool:
        """Kiểm tra bounding box có diện tích dương hợp lệ hay không."""
        return (box[2] - box[0]) > 1e-6 and (box[3] - box[1]) > 1e-6

    @staticmethod
    def get_box_center(box: List[float]) -> Tuple[float, float]:
        """Tính tọa độ tâm (cx, cy) của bounding box."""
        return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0

    @staticmethod
    def is_point_inside_box(px: float, py: float, box: List[float], bottom_margin: float = 0.0) -> bool:
        """Kiểm tra một điểm (px, py) có nằm trong bounding box (có thể mở rộng nhẹ mép dưới) hay không."""
        return (box[0] <= px <= box[2]) and (box[1] <= py <= box[3] + bottom_margin)

    @staticmethod
    def compute_intersection_ratio(item_bbox: List[float], target_region: List[float]) -> float:
        """Tính tỉ lệ phần diện tích của item nằm lọt bên trong target region.

        ratio = intersection_area / item_area
        """
        ix1 = max(item_bbox[0], target_region[0])
        iy1 = max(item_bbox[1], target_region[1])
        ix2 = min(item_bbox[2], target_region[2])
        iy2 = min(item_bbox[3], target_region[3])

        inter_w = max(0.0, ix2 - ix1)
        inter_h = max(0.0, iy2 - iy1)
        intersection_area = inter_w * inter_h

        item_w = max(0.0, item_bbox[2] - item_bbox[0])
        item_h = max(0.0, item_bbox[3] - item_bbox[1])
        item_area = item_w * item_h

        if item_area <= 1e-6:
            return 0.0

        return intersection_area / item_area

    # Giữ alias cho calculate_intersection_coverage để tương thích
    calculate_intersection_coverage = compute_intersection_ratio

    @classmethod
    def match_helmet_to_head(
        cls,
        helmet_bbox: List[float],
        head_bbox: List[float],
        ratio_threshold: Optional[float] = None,
    ) -> Tuple[bool, float, float]:
        """Đánh giá một khung mũ có đủ điều kiện ghép với vùng đầu hay không.

        Điều kiện ghép kép:
        1. Cả helmet_bbox và head_bbox đều có diện tích dương hợp lệ.
        2. Tâm helmet nằm trong head_bbox (Point-in-Box) HOẶC
           intersection_area / helmet_area + RATIO_EPSILON >= ratio_threshold.

        Trả về: (is_matched, center_distance, intersection_ratio).
        """
        threshold = cls.HELMET_HEAD_RATIO_THRESHOLD if ratio_threshold is None else ratio_threshold
        if not cls.has_positive_area(helmet_bbox) or not cls.has_positive_area(head_bbox):
            return False, float("inf"), 0.0

        hx, hy = cls.get_box_center(helmet_bbox)
        head_cx, head_cy = cls.get_box_center(head_bbox)
        is_center_in_head = cls.is_point_inside_box(hx, hy, head_bbox)
        inter_ratio = cls.compute_intersection_ratio(helmet_bbox, head_bbox)
        is_matched = is_center_in_head or (inter_ratio + cls.RATIO_EPSILON >= threshold)
        dist = math.hypot(hx - head_cx, hy - head_cy)
        return is_matched, dist, inter_ratio

    @classmethod
    def estimate_head_and_torso(cls, bbox: List[float], img_h: Optional[float] = None) -> Tuple[List[float], List[float]]:
        """Ước tính vùng đầu (HeadRegion) và vùng thân áo (TorsoRegion) từ khung người.

        - Thu hẹp chiều ngang vùng đầu để tránh nhận nhầm mũ của người đứng sát bên cạnh:
          head_bbox = [x1 + 0.15 * w, max(0.0, y1 - 0.08 * h), x2 - 0.15 * w, y1 + 0.30 * h]
        - torso_bbox = [x1 + 0.10 * w, y1 + 0.20 * h, x2 - 0.10 * w, y1 + 0.72 * h]
        """
        x1, y1, x2, y2 = bbox
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)

        head_x1 = x1 + 0.15 * w
        head_y1 = max(0.0, y1 - 0.08 * h)
        head_x2 = x2 - 0.15 * w
        head_y2 = y1 + 0.30 * h
        head_bbox = [head_x1, head_y1, head_x2, head_y2]

        torso_x1 = x1 + 0.10 * w
        torso_y1 = y1 + 0.20 * h
        torso_x2 = x2 - 0.10 * w
        torso_y2 = y1 + 0.72 * h
        torso_bbox = [torso_x1, torso_y1, torso_x2, torso_y2]

        return head_bbox, torso_bbox

    # Alias tương thích ngược
    estimate_person_regions = estimate_head_and_torso

    @classmethod
    def infer_person_from_vest(cls, vest_bbox: List[float], img_w: Optional[float] = None, img_h: Optional[float] = None) -> Tuple[List[float], List[float]]:
        """Nội suy khung người và vùng đầu giả định từ chiếc áo bảo hộ độc lập khi detector bỏ sót person.

        Vest thông thường chiếm ~46% chiều cao cơ thể người.
        """
        vx1, vy1, vx2, vy2 = vest_bbox
        vw = max(0.0, vx2 - vx1)
        vh = max(0.0, vy2 - vy1)

        # Ước lượng chiều cao người từ chiều cao vest
        est_person_h = vh / 0.46

        # Vùng đầu giả định nằm ngay trên áo vest
        head_y1 = max(0.0, vy1 - 0.55 * vh)
        head_y2 = vy1 + 0.15 * vh
        head_x1 = max(0.0, vx1 - 0.05 * vw)
        head_x2 = vx2 + 0.05 * vw
        if img_w is not None:
            head_x2 = min(img_w, head_x2)
        head_bbox = [head_x1, head_y1, head_x2, head_y2]

        # Khung người nội suy giả định
        px1 = max(0.0, vx1 - 0.15 * vw)
        px2 = vx2 + 0.15 * vw
        if img_w is not None:
            px2 = min(img_w, px2)
        py1 = head_y1
        py2 = vy2 + 0.85 * vh
        if img_h is not None:
            py2 = min(img_h, py2)
        inferred_person_bbox = [px1, py1, px2, py2]

        return inferred_person_bbox, head_bbox

    def evaluate(self, detections: List[DetectedObject], img_w: Optional[float] = None, img_h: Optional[float] = None) -> Tuple[List[WorkerEvaluation], SummaryMetrics]:
        """Thực hiện liên kết không gian và suy diễn luật trên toàn bộ đối tượng phát hiện."""
        persons = [d for d in detections if d.cls_name == 'person']
        helmets = [d for d in detections if d.cls_name == 'helmet']
        vests = [d for d in detections if d.cls_name == 'vest']

        # Dữ liệu chuẩn bị cho từng người
        worker_candidates: List[Dict] = []
        for idx, p in enumerate(persons):
            head_box, torso_box = self.estimate_head_and_torso(p.bbox, img_h)
            worker_candidates.append({
                "worker_id": f"Worker_{idx + 1:02d}",
                "is_inferred": False,
                "person_bbox": p.bbox,
                "head_bbox": head_box,
                "torso_bbox": torso_box,
                "associated_helmet": None,
                "associated_vest": None,
                "has_vest": False,
                "source_obj_id": p.obj_id
            })

        used_vests: Set[int] = set()
        used_helmets: Set[int] = set()

        # -------------------------------------------------------------
        # BƯỚC 1: LIÊN KẾT VEST & HELMET VỚI PERSON PHÁT HIỆN
        # -------------------------------------------------------------

        # 1.1. Liên kết Vest với Person (Point-in-Box + Intersection)
        # Tất cả các vest có tâm nằm trong person_bbox HOẶC ratio >= 0.25 với torso_bbox
        # đều được gán cho người đó và thêm vào used_vests (tránh áo phanh ngực sinh 2 box)
        for c_idx, cand in enumerate(worker_candidates):
            for v_idx, vest in enumerate(vests):
                if not self.has_positive_area(vest.bbox):
                    continue
                vx, vy = self.get_box_center(vest.bbox)
                is_center_in_person = self.is_point_inside_box(vx, vy, cand["person_bbox"])
                inter_ratio = self.compute_intersection_ratio(vest.bbox, cand["torso_bbox"])

                if is_center_in_person or (inter_ratio + self.RATIO_EPSILON >= self.VEST_TORSO_RATIO_THRESHOLD):
                    cand["has_vest"] = True
                    if cand["associated_vest"] is None:
                        cand["associated_vest"] = vest
                    used_vests.add(v_idx)

        # 1.2. Liên kết Helmet với Person (Point-in-Box + Intersection + Ghép 1-1 gần tâm nhất)
        # Một helmet khớp nếu tâm (hx, hy) nằm trong head_bbox HOẶC ratio >= 0.30
        helmet_match_candidates: List[Tuple[float, float, float, int, int]] = []
        for c_idx, cand in enumerate(worker_candidates):
            for h_idx, helmet in enumerate(helmets):
                is_matched, dist, inter_ratio = self.match_helmet_to_head(
                    helmet.bbox,
                    cand["head_bbox"],
                    self.HELMET_HEAD_RATIO_THRESHOLD,
                )
                if is_matched:
                    helmet_match_candidates.append(
                        (round(dist, 6), -round(inter_ratio, 6), -float(helmet.conf), c_idx, h_idx)
                    )

        # Sắp xếp toàn cục: gần tâm đầu nhất -> tỉ lệ giao lớn nhất -> conf cao nhất -> chỉ số ổn định
        helmet_match_candidates.sort()
        assigned_candidates_helmet: Set[int] = set()

        for _, _, _, c_idx, h_idx in helmet_match_candidates:
            if c_idx not in assigned_candidates_helmet and h_idx not in used_helmets:
                worker_candidates[c_idx]["associated_helmet"] = helmets[h_idx]
                assigned_candidates_helmet.add(c_idx)
                used_helmets.add(h_idx)

        # -------------------------------------------------------------
        # BƯỚC 2: KIỂM SOÁT CHẶT CHẼ FALLBACK RULE (InferredPersonFromVest)
        # -------------------------------------------------------------
        # Trước khi tạo InferredPersonFromVest từ vest chưa dùng, kiểm tra xem tâm vest
        # có nằm trong (hoặc sát mép dưới 15px) bất kỳ person_bbox nào đã tồn tại không.
        # Nếu có -> BỎ QUA HOÀN TOÀN (coi như vest thuộc về người đã có nhưng bị lệch).
        inferred_candidates: List[Dict] = []
        for v_idx, vest in enumerate(vests):
            if v_idx in used_vests:
                continue
            if not self.has_positive_area(vest.bbox):
                used_vests.add(v_idx)
                continue

            vx, vy = self.get_box_center(vest.bbox)

            # Kiểm tra xem vest có thuộc về bất kỳ person nào đã phát hiện không
            is_inside_existing_person = False
            for p in persons:
                if self.is_point_inside_box(vx, vy, p.bbox, bottom_margin=self.PERSON_BOTTOM_MARGIN_PIXELS):
                    is_inside_existing_person = True
                    break

            if is_inside_existing_person:
                # Bỏ qua hoàn toàn, đánh dấu đã xử lý để không tạo người ảo
                used_vests.add(v_idx)
                continue

            # Chỉ tạo InferredPersonFromVest khi chiếc vest thực sự nằm ở không gian độc lập
            inferred_p_box, inferred_h_box = self.infer_person_from_vest(vest.bbox, img_w, img_h)
            used_vests.add(v_idx)

            worker_id = f"Worker_{len(worker_candidates) + len(inferred_candidates) + 1:02d}"
            inferred_candidates.append({
                "worker_id": worker_id,
                "is_inferred": True,
                "person_bbox": inferred_p_box,
                "head_bbox": inferred_h_box,
                "torso_bbox": vest.bbox,
                "associated_helmet": None,
                "associated_vest": vest,
                "has_vest": True,
                "source_obj_id": vest.obj_id
            })

        # Ghép toàn cục 1-1 cho các InferredPersonFromVest với các helmet chưa dùng
        inferred_helmet_candidates: List[Tuple[float, float, float, int, int]] = []
        for inf_idx, inf_cand in enumerate(inferred_candidates):
            for h_idx, helmet in enumerate(helmets):
                if h_idx in used_helmets:
                    continue
                is_matched, dist, inter_ratio = self.match_helmet_to_head(
                    helmet.bbox,
                    inf_cand["head_bbox"],
                    self.INFERRED_HELMET_HEAD_THRESHOLD,
                )
                if is_matched:
                    inferred_helmet_candidates.append(
                        (round(dist, 6), -round(inter_ratio, 6), -float(helmet.conf), inf_idx, h_idx)
                    )

        inferred_helmet_candidates.sort()
        assigned_inferred_helmet: Set[int] = set()
        for _, _, _, inf_idx, h_idx in inferred_helmet_candidates:
            if inf_idx not in assigned_inferred_helmet and h_idx not in used_helmets:
                inferred_candidates[inf_idx]["associated_helmet"] = helmets[h_idx]
                assigned_inferred_helmet.add(inf_idx)
                used_helmets.add(h_idx)

        worker_candidates.extend(inferred_candidates)

        # -------------------------------------------------------------
        # BƯỚC 3: ÁP DỤNG FACT BASE & RULE BASE CHO TỪNG WORKER
        # -------------------------------------------------------------
        evaluations: List[WorkerEvaluation] = []
        for cand in worker_candidates:
            facts: List[str] = []

            # Fact: Nguồn gốc đối tượng
            if cand["is_inferred"]:
                facts.append("InferredPersonFromVest")
            else:
                facts.append("PersonDetected")

            # Fact: Vùng đầu rõ ràng hay bị cắt / khuất sát mép trên
            head_y1 = cand["head_bbox"][1]
            if head_y1 > self.CLIPPED_BORDER_PIXELS:
                facts.append("HeadRegionClear")
            else:
                facts.append("HeadRegionOccludedOrClipped")

            # Fact: Liên kết bảo hộ
            has_helmet = cand["associated_helmet"] is not None
            has_vest = cand["has_vest"] or (cand["associated_vest"] is not None)

            if has_helmet:
                facts.append("HelmetAssociated")
            if has_vest:
                facts.append("VestAssociated")

            # Áp dụng tập luật theo độ ưu tiên:
            status = ""
            risk_level = ""
            rule_id = ""
            explanation = ""

            is_clipped = "HeadRegionOccludedOrClipped" in facts
            is_clear = "HeadRegionClear" in facts

            # Nếu có nón bảo hộ, dù đầu sát mép trên vẫn chứng minh được an toàn
            if has_helmet and has_vest:
                # Rule R01
                rule_id = "R01"
                status = "COMPLIANT"
                risk_level = "SAFE"
                explanation = "Full Compliance: Safety helmet correctly worn on head and safety vest equipped."
            elif has_helmet and not has_vest:
                # Rule R02
                rule_id = "R02"
                status = "WARNING_NO_VEST"
                risk_level = "WARNING"
                explanation = "Safety helmet equipped, but high-visibility safety vest is missing."
            elif not has_helmet and is_clipped:
                # Rule R05
                rule_id = "R05"
                status = "INSUFFICIENT_EVIDENCE"
                risk_level = "UNCERTAIN"
                explanation = "Head region occluded or clipped at upper frame boundary; insufficient evidence for violation."
            elif not has_helmet and is_clear:
                if not cand["is_inferred"]:
                    # Rule R03
                    rule_id = "R03"
                    status = "DANGER_NO_HELMET"
                    risk_level = "HIGH RISK"
                    explanation = "CRITICAL VIOLATION: Worker detected with clear head region but NO SAFETY HELMET worn."
                else:
                    # Rule R04
                    rule_id = "R04"
                    status = "DANGER_NO_HELMET"
                    risk_level = "HIGH RISK"
                    explanation = "CRITICAL VIOLATION (Inferred from vest): Worker wearing safety vest but NO HELMET detected above."
            else:
                rule_id = "R05"
                status = "INSUFFICIENT_EVIDENCE"
                risk_level = "UNCERTAIN"
                explanation = "Positional data insufficient for definitive classification."

            evaluations.append(WorkerEvaluation(
                worker_id=cand["worker_id"],
                person_bbox=[round(coord, 2) for coord in cand["person_bbox"]],
                head_bbox=[round(coord, 2) for coord in cand["head_bbox"]],
                facts=facts,
                status=status,
                risk_level=risk_level,
                rule_id=rule_id,
                explanation=explanation,
                matched_helmet_bbox=[round(coord, 2) for coord in cand["associated_helmet"].bbox] if has_helmet else None,
            ))

        # -------------------------------------------------------------
        # BƯỚC 4: TÍNH TOÁN SUMMARY METRICS
        # -------------------------------------------------------------
        total_workers = len(evaluations)
        insufficient_ev = sum(1 for e in evaluations if e.status == "INSUFFICIENT_EVIDENCE")
        valid_evaluated = total_workers - insufficient_ev
        helmet_ok = sum(1 for e in evaluations if e.status in ["COMPLIANT", "WARNING_NO_VEST"])
        danger_no_helmet = sum(1 for e in evaluations if e.status == "DANGER_NO_HELMET")

        helmet_compliance_rate = round((helmet_ok / valid_evaluated * 100), 1) if valid_evaluated > 0 else 0.0
        danger_rate = round((danger_no_helmet / valid_evaluated * 100), 1) if valid_evaluated > 0 else 0.0
        is_scene_dangerous = danger_no_helmet > 0

        summary = SummaryMetrics(
            detected_people=len(persons),
            detected_helmets=len(helmets),
            inferred_workers=total_workers - len(persons),
            total_workers=total_workers,
            valid_evaluated=valid_evaluated,
            helmet_ok=helmet_ok,
            danger_no_helmet=danger_no_helmet,
            insufficient_evidence=insufficient_ev,
            helmet_compliance_rate=helmet_compliance_rate,
            danger_rate=danger_rate,
            is_scene_dangerous=is_scene_dangerous
        )

        return evaluations, summary
