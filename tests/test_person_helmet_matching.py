import glob
import os
import unittest
from typing import List

from engine.rule_engine import CLASS_NAMES, SafetyRuleEngine
from engine.schemas import DetectedObject


def make_obj(
    obj_id: str,
    cls_name: str,
    bbox: List[float],
    conf: float = 0.90,
) -> DetectedObject:
    cls_map = {name: cid for cid, name in CLASS_NAMES.items()}
    return DetectedObject(
        obj_id=obj_id,
        cls_id=cls_map[cls_name],
        cls_name=cls_name,
        conf=conf,
        bbox=bbox,
    )


class TestMatchingFormula(unittest.TestCase):
    """Kiểm thử công thức hình học ước lượng vùng đầu/thân và tỉ lệ giao diện tích."""

    def test_head_and_torso_region_formula(self) -> None:
        head_bbox, torso_bbox = SafetyRuleEngine.estimate_head_and_torso(
            [100.0, 200.0, 200.0, 400.0]
        )
        self.assertEqual(head_bbox, [115.0, 184.0, 185.0, 260.0])
        self.assertEqual(torso_bbox, [110.0, 240.0, 190.0, 344.0])

        # Kiểm tra cắt biên trên tại 0.0 khi y1 - 0.08*h < 0
        clipped_head, _ = SafetyRuleEngine.estimate_head_and_torso(
            [10.0, 5.0, 110.0, 205.0]
        )
        self.assertEqual(clipped_head, [25.0, 0.0, 95.0, 65.0])

    def test_intersection_ratio_calculation(self) -> None:
        target = [0.0, 0.0, 100.0, 100.0]
        self.assertAlmostEqual(
            SafetyRuleEngine.compute_intersection_ratio([20.0, 20.0, 40.0, 40.0], target),
            1.0,
        )
        self.assertAlmostEqual(
            SafetyRuleEngine.compute_intersection_ratio([90.0, 20.0, 110.0, 40.0], target),
            0.5,
        )
        self.assertAlmostEqual(
            SafetyRuleEngine.compute_intersection_ratio([120.0, 120.0, 140.0, 140.0], target),
            0.0,
        )
        self.assertAlmostEqual(
            SafetyRuleEngine.compute_intersection_ratio([30.0, 30.0, 30.0, 40.0], target),
            0.0,
        )


class TestWorkerWithHelmet(unittest.TestCase):
    """Kiểm thử các ca người lao động có đội mũ hợp lệ."""

    def setUp(self) -> None:
        self.engine = SafetyRuleEngine()

    def test_person_with_helmet_and_vest_is_compliant_r01(self) -> None:
        detections = [
            make_obj("p1", "person", [100.0, 100.0, 200.0, 300.0]),
            make_obj("h1", "helmet", [135.0, 95.0, 165.0, 125.0]),
            make_obj("v1", "vest", [120.0, 150.0, 180.0, 230.0]),
        ]
        evals, summary = self.engine.evaluate(detections, img_w=640, img_h=480)

        self.assertEqual(len(evals), 1)
        self.assertEqual(evals[0].status, "COMPLIANT")
        self.assertEqual(evals[0].rule_id, "R01")
        self.assertIn("HelmetAssociated", evals[0].facts)
        self.assertIn("VestAssociated", evals[0].facts)
        self.assertEqual(evals[0].matched_helmet_bbox, [135.0, 95.0, 165.0, 125.0])
        self.assertEqual(summary.helmet_ok, 1)
        self.assertEqual(summary.danger_no_helmet, 0)

    def test_person_with_helmet_without_vest_is_warning_r02(self) -> None:
        detections = [
            make_obj("p1", "person", [100.0, 100.0, 200.0, 300.0]),
            make_obj("h1", "helmet", [135.0, 95.0, 165.0, 125.0]),
        ]
        evals, summary = self.engine.evaluate(detections, img_w=640, img_h=480)

        self.assertEqual(len(evals), 1)
        self.assertEqual(evals[0].status, "WARNING_NO_VEST")
        self.assertEqual(evals[0].rule_id, "R02")
        self.assertIn("HelmetAssociated", evals[0].facts)
        self.assertEqual(summary.helmet_ok, 1)
        self.assertEqual(summary.danger_no_helmet, 0)

    def test_helmet_matched_by_intersection_ratio_when_center_outside_head(self) -> None:
        # person [0, 100, 100, 200] -> head_bbox = [15, 92, 85, 130]
        # helmet [40, 86, 60, 96] có tâm (50, 91) nằm ngoài head_y1=92, nhưng giao 4/10 = 0.40 >= 0.30
        detections = [
            make_obj("p1", "person", [0.0, 100.0, 100.0, 200.0]),
            make_obj("h1", "helmet", [40.0, 86.0, 60.0, 96.0]),
        ]
        evals, _ = self.engine.evaluate(detections, img_w=640, img_h=480)

        self.assertEqual(evals[0].rule_id, "R02")
        self.assertIn("HelmetAssociated", evals[0].facts)
        self.assertEqual(evals[0].matched_helmet_bbox, [40.0, 86.0, 60.0, 96.0])

    def test_person_near_top_border_with_helmet_is_still_compliant(self) -> None:
        # head_y1 = max(0, 4 - 16) = 0 <= 5px (HeadRegionOccludedOrClipped), nhưng đã thấy rõ mũ
        detections = [
            make_obj("p1", "person", [100.0, 4.0, 200.0, 204.0]),
            make_obj("h1", "helmet", [135.0, 5.0, 165.0, 35.0]),
            make_obj("v1", "vest", [120.0, 60.0, 180.0, 140.0]),
        ]
        evals, _ = self.engine.evaluate(detections, img_w=640, img_h=480)

        self.assertEqual(evals[0].status, "COMPLIANT")
        self.assertEqual(evals[0].rule_id, "R01")


class TestWorkerWithoutHelmet(unittest.TestCase):
    """Kiểm thử các ca thiếu mũ, mũ nằm sai vị trí hoặc không đủ bằng chứng."""

    def setUp(self) -> None:
        self.engine = SafetyRuleEngine()

    def test_person_without_any_helmet_in_scene_is_danger_r03(self) -> None:
        detections = [make_obj("p1", "person", [100.0, 100.0, 200.0, 300.0])]
        evals, summary = self.engine.evaluate(detections, img_w=640, img_h=480)

        self.assertEqual(evals[0].status, "DANGER_NO_HELMET")
        self.assertEqual(evals[0].rule_id, "R03")
        self.assertIsNone(evals[0].matched_helmet_bbox)
        self.assertEqual(summary.danger_no_helmet, 1)
        self.assertTrue(summary.is_scene_dangerous)

    def test_helmet_held_at_waist_or_on_ground_is_not_matched(self) -> None:
        # Mũ cầm ở ngang hông (nằm trong person_bbox nhưng hoàn toàn ngoài head_bbox) hoặc rơi dưới đất
        detections = [
            make_obj("p1", "person", [100.0, 100.0, 200.0, 300.0]),
            make_obj("h_waist", "helmet", [135.0, 190.0, 165.0, 220.0]),
            make_obj("h_ground", "helmet", [20.0, 270.0, 50.0, 300.0]),
        ]
        evals, summary = self.engine.evaluate(detections, img_w=640, img_h=480)

        self.assertEqual(evals[0].status, "DANGER_NO_HELMET")
        self.assertEqual(evals[0].rule_id, "R03")
        self.assertNotIn("HelmetAssociated", evals[0].facts)
        self.assertIsNone(evals[0].matched_helmet_bbox)
        self.assertEqual(summary.helmet_ok, 0)
        self.assertEqual(summary.danger_no_helmet, 1)

    def test_inferred_worker_from_vest_without_helmet_is_danger_r04(self) -> None:
        detections = [make_obj("v1", "vest", [200.0, 200.0, 260.0, 300.0])]
        evals, summary = self.engine.evaluate(detections, img_w=640, img_h=480)

        self.assertEqual(len(evals), 1)
        self.assertIn("InferredPersonFromVest", evals[0].facts)
        self.assertEqual(evals[0].status, "DANGER_NO_HELMET")
        self.assertEqual(evals[0].rule_id, "R04")
        self.assertIsNone(evals[0].matched_helmet_bbox)
        self.assertEqual(summary.inferred_workers, 1)

    def test_clipped_head_without_helmet_is_insufficient_evidence_r05(self) -> None:
        detections = [make_obj("p1", "person", [100.0, 4.0, 200.0, 204.0])]
        evals, summary = self.engine.evaluate(detections, img_w=640, img_h=480)

        self.assertEqual(evals[0].status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(evals[0].rule_id, "R05")
        self.assertEqual(summary.insufficient_evidence, 1)

    def test_degenerate_zero_area_helmet_is_ignored(self) -> None:
        detections = [
            make_obj("p1", "person", [100.0, 100.0, 200.0, 300.0]),
            make_obj("h_bad", "helmet", [150.0, 110.0, 150.0, 110.0]),
        ]
        evals, _ = self.engine.evaluate(detections, img_w=640, img_h=480)

        self.assertEqual(evals[0].status, "DANGER_NO_HELMET")
        self.assertEqual(evals[0].rule_id, "R03")
        self.assertIsNone(evals[0].matched_helmet_bbox)


class TestThresholdBoundaries(unittest.TestCase):
    """Kiểm thử các ca sát ngưỡng HELMET_HEAD_RATIO_THRESHOLD = 0.30 và biên Point-in-Box."""

    def setUp(self) -> None:
        self.engine = SafetyRuleEngine()
        # person [0, 100, 100, 200] -> head_bbox = [15.0, 92.0, 85.0, 130.0]
        self.person = make_obj("p1", "person", [0.0, 100.0, 100.0, 200.0])

    def test_below_threshold_029_not_matched(self) -> None:
        # helmet 10x10 tại y=[127.1, 137.1]: tâm (45, 132.1) ngoài head_bbox, giao 2.9/10 = 0.29 < 0.30
        helmet = make_obj("h1", "helmet", [40.0, 127.1, 50.0, 137.1])
        evals, _ = self.engine.evaluate([self.person, helmet])

        self.assertEqual(evals[0].status, "DANGER_NO_HELMET")
        self.assertIsNone(evals[0].matched_helmet_bbox)

    def test_just_below_threshold_0299_not_matched(self) -> None:
        # giao 2.99/10 = 0.299 < 0.30
        helmet = make_obj("h1", "helmet", [40.0, 127.01, 50.0, 137.01])
        evals, _ = self.engine.evaluate([self.person, helmet])

        self.assertEqual(evals[0].status, "DANGER_NO_HELMET")
        self.assertIsNone(evals[0].matched_helmet_bbox)

    def test_exact_threshold_030_matched(self) -> None:
        # giao 3.0/10 = 0.30 đúng bằng ngưỡng, tâm (45, 132.0) ngoài head_bbox
        helmet = make_obj("h1", "helmet", [40.0, 127.0, 50.0, 137.0])
        evals, _ = self.engine.evaluate([self.person, helmet])

        self.assertEqual(evals[0].status, "WARNING_NO_VEST")
        self.assertIn("HelmetAssociated", evals[0].facts)
        self.assertEqual(evals[0].matched_helmet_bbox, [40.0, 127.0, 50.0, 137.0])

    def test_exact_threshold_030_with_ieee754_float_drift_matched(self) -> None:
        # person [0, 10.3, 100, 110.3] -> head_y2 = 40.3
        # (40.3 - 37.3) / 10.0 = 0.29999999999999966 trong IEEE-754 nhưng toán học đúng bằng 0.30
        person_float = make_obj("p1", "person", [0.0, 10.3, 100.0, 110.3])
        helmet_float = make_obj("h1", "helmet", [40.0, 37.3, 50.0, 47.3])
        evals, _ = self.engine.evaluate([person_float, helmet_float])

        self.assertIn("HelmetAssociated", evals[0].facts)
        self.assertEqual(evals[0].matched_helmet_bbox, [40.0, 37.3, 50.0, 47.3])

    def test_above_threshold_031_matched(self) -> None:
        # giao 3.1/10 = 0.31 > 0.30
        helmet = make_obj("h1", "helmet", [40.0, 126.9, 50.0, 136.9])
        evals, _ = self.engine.evaluate([self.person, helmet])

        self.assertIn("HelmetAssociated", evals[0].facts)
        self.assertEqual(evals[0].matched_helmet_bbox, [40.0, 126.9, 50.0, 136.9])

    def test_point_in_box_corner_boundary_when_ratio_below_030(self) -> None:
        # helmet 40x40 đặt tâm đúng tại góc (head_x2, head_y2) = (85.0, 130.0)
        # Diện tích giao chỉ 1 góc tư: (20*20) / (40*40) = 0.25 < 0.30 -> phụ thuộc hoàn toàn vào Point-in-Box
        on_edge_helmet = make_obj("h_edge", "helmet", [65.0, 110.0, 105.0, 150.0])
        evals_in, _ = self.engine.evaluate([self.person, on_edge_helmet])
        self.assertIn("HelmetAssociated", evals_in[0].facts)

        # Dịch ra ngoài biên 0.02px -> tâm (85.02, 130.02) nằm ngoài head_bbox và ratio ~0.2495 < 0.30
        outside_edge_helmet = make_obj("h_out", "helmet", [65.02, 110.02, 105.02, 150.02])
        evals_out, _ = self.engine.evaluate([self.person, outside_edge_helmet])
        self.assertNotIn("HelmetAssociated", evals_out[0].facts)
        self.assertIsNone(evals_out[0].matched_helmet_bbox)


class TestCrowdedAndExclusivity(unittest.TestCase):
    """Kiểm thử hai người đứng gần một mũ và ràng buộc 1 mũ chỉ gán tối đa cho 1 người."""

    def setUp(self) -> None:
        self.engine = SafetyRuleEngine()

    def test_two_people_near_one_helmet_assigns_only_closer_person_order_independent(self) -> None:
        # Person A: head_bbox = [15, 84, 85, 160], tâm (50, 122)
        # Person B: head_bbox = [45, 84, 115, 160], tâm (80, 122)
        # Helmet: [40, 107, 70, 137], tâm (55, 122) nằm trong cả 2 head_bbox; dist_A=5 < dist_B=25
        person_a = make_obj("pA", "person", [0.0, 100.0, 100.0, 300.0])
        person_b = make_obj("pB", "person", [30.0, 100.0, 130.0, 300.0])
        shared_helmet = make_obj("h1", "helmet", [40.0, 107.0, 70.0, 137.0])

        for order in ([person_a, person_b, shared_helmet], [person_b, person_a, shared_helmet]):
            evals, summary = self.engine.evaluate(order)
            by_person_box = {tuple(ev.person_bbox): ev for ev in evals}

            ev_a = by_person_box[(0.0, 100.0, 100.0, 300.0)]
            ev_b = by_person_box[(30.0, 100.0, 130.0, 300.0)]

            self.assertEqual(ev_a.matched_helmet_bbox, [40.0, 107.0, 70.0, 137.0])
            self.assertIn("HelmetAssociated", ev_a.facts)
            self.assertIsNone(ev_b.matched_helmet_bbox)
            self.assertEqual(ev_b.status, "DANGER_NO_HELMET")
            self.assertEqual(summary.helmet_ok, 1)
            self.assertEqual(summary.danger_no_helmet, 1)

    def test_two_people_equidistant_from_one_helmet_breaks_tie_by_overlap_ratio(self) -> None:
        # Person A (w=40): head_bbox = [26, 84, 54, 160], tâm (40, 122)
        # Person B (w=120): head_bbox = [38, 84, 122, 160], tâm (80, 122)
        # Helmet [44, 107, 76, 137], tâm (60, 122) -> dist_A = dist_B = 20.0
        # Tỉ lệ giao: A = 10/32 = 0.3125, B = 32/32 = 1.0 -> Person B thắng hòa tất định
        person_a = make_obj("pA", "person", [20.0, 100.0, 60.0, 300.0])
        person_b = make_obj("pB", "person", [20.0, 100.0, 140.0, 300.0])
        helmet = make_obj("h1", "helmet", [44.0, 107.0, 76.0, 137.0])

        for order in ([person_a, person_b, helmet], [person_b, person_a, helmet]):
            evals, summary = self.engine.evaluate(order)
            by_person_box = {tuple(ev.person_bbox): ev for ev in evals}

            self.assertIsNone(by_person_box[(20.0, 100.0, 60.0, 300.0)].matched_helmet_bbox)
            self.assertEqual(
                by_person_box[(20.0, 100.0, 140.0, 300.0)].matched_helmet_bbox,
                [44.0, 107.0, 76.0, 137.0],
            )
            self.assertEqual(summary.helmet_ok, 1)

    def test_two_adjacent_people_with_two_helmets_match_their_own_helmets(self) -> None:
        person_a = make_obj("pA", "person", [0.0, 100.0, 100.0, 300.0])
        person_b = make_obj("pB", "person", [50.0, 100.0, 150.0, 300.0])
        helmet_a = make_obj("hA", "helmet", [35.0, 105.0, 65.0, 135.0])
        helmet_b = make_obj("hB", "helmet", [85.0, 105.0, 115.0, 135.0])

        evals, summary = self.engine.evaluate([person_a, person_b, helmet_b, helmet_a])
        by_person_box = {tuple(ev.person_bbox): ev for ev in evals}

        self.assertEqual(
            by_person_box[(0.0, 100.0, 100.0, 300.0)].matched_helmet_bbox,
            [35.0, 105.0, 65.0, 135.0],
        )
        self.assertEqual(
            by_person_box[(50.0, 100.0, 150.0, 300.0)].matched_helmet_bbox,
            [85.0, 105.0, 115.0, 135.0],
        )
        self.assertEqual(summary.helmet_ok, 2)

    def test_one_person_with_two_candidate_helmets_takes_only_closest_leaving_other_available(self) -> None:
        # Helmet 1 tâm (50, 122) trùng khít tâm đầu Person A; Helmet 2 tâm (80, 122) nằm trong cả A và B
        person_a = make_obj("pA", "person", [0.0, 100.0, 100.0, 300.0])
        person_b = make_obj("pB", "person", [40.0, 100.0, 140.0, 300.0])
        helmet_1 = make_obj("h1", "helmet", [38.0, 110.0, 62.0, 134.0])
        helmet_2 = make_obj("h2", "helmet", [68.0, 110.0, 92.0, 134.0])

        evals, summary = self.engine.evaluate([person_a, person_b, helmet_2, helmet_1])
        by_person_box = {tuple(ev.person_bbox): ev for ev in evals}

        self.assertEqual(
            by_person_box[(0.0, 100.0, 100.0, 300.0)].matched_helmet_bbox,
            [38.0, 110.0, 62.0, 134.0],
        )
        self.assertEqual(
            by_person_box[(40.0, 100.0, 140.0, 300.0)].matched_helmet_bbox,
            [68.0, 110.0, 92.0, 134.0],
        )
        self.assertEqual(summary.helmet_ok, 2)

    def test_detected_person_and_inferred_vest_worker_cannot_share_one_helmet(self) -> None:
        # Person A head_bbox = [15, 84, 85, 160]; Vest B độc lập -> inferred_head_B = [92, 75, 158, 145]
        # Helmet [70, 105, 110, 135] giao A 15/40 = 0.375 >= 0.30 và giao B 18/40 = 0.45 >= 0.30
        person_a = make_obj("pA", "person", [0.0, 100.0, 100.0, 300.0])
        vest_b = make_obj("vB", "vest", [95.0, 130.0, 155.0, 230.0])
        shared_helmet = make_obj("h1", "helmet", [70.0, 105.0, 110.0, 135.0])

        evals, summary = self.engine.evaluate([person_a, vest_b, shared_helmet])
        matched = [ev.matched_helmet_bbox for ev in evals if ev.matched_helmet_bbox is not None]

        self.assertEqual(len(evals), 2)
        self.assertEqual(len(matched), 1)
        self.assertEqual(evals[0].matched_helmet_bbox, [70.0, 105.0, 110.0, 135.0])
        self.assertIsNone(evals[1].matched_helmet_bbox)
        self.assertEqual(evals[1].rule_id, "R04")
        self.assertEqual(summary.helmet_ok, 1)
        self.assertEqual(summary.danger_no_helmet, 1)

    def test_two_inferred_vest_workers_near_one_helmet_order_independent(self) -> None:
        # Vest 1 -> inferred_head_1 = [97, 145, 163, 215], tâm (130, 180)
        # Vest 2 -> inferred_head_2 = [137, 145, 203, 215], tâm (170, 180)
        # Helmet [145, 165, 185, 195], tâm (165, 180): giao head_1 18/40 = 0.45 >= 0.30, dist_2=5 < dist_1=35
        vest_1 = make_obj("v1", "vest", [100.0, 200.0, 160.0, 300.0])
        vest_2 = make_obj("v2", "vest", [140.0, 200.0, 200.0, 300.0])
        helmet = make_obj("h1", "helmet", [145.0, 165.0, 185.0, 195.0])

        for order in ([vest_1, vest_2, helmet], [vest_2, vest_1, helmet]):
            evals, summary = self.engine.evaluate(order)
            by_head_x = {round(ev.head_bbox[0], 1): ev for ev in evals}

            self.assertIsNone(by_head_x[97.0].matched_helmet_bbox)
            self.assertEqual(by_head_x[97.0].rule_id, "R04")
            self.assertEqual(by_head_x[137.0].matched_helmet_bbox, [145.0, 165.0, 185.0, 195.0])
            self.assertEqual(by_head_x[137.0].rule_id, "R01")
            self.assertEqual(summary.helmet_ok, 1)
            self.assertEqual(summary.danger_no_helmet, 1)

    def test_demo_images_one_to_one_exclusivity_invariant(self) -> None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        weight_path = os.path.join(project_root, "weights", "yolov8s", "best.pt")
        demo_paths = sorted(glob.glob(os.path.join(project_root, "docs", "demo_image", "*.jpg")))
        if not os.path.exists(weight_path) or not demo_paths:
            self.skipTest("Không tìm thấy weights/yolov8s/best.pt hoặc bộ ảnh docs/demo_image/*.jpg")

        import cv2
        from main import filter_duplicate_boxes, get_yolo_model

        model, _ = get_yolo_model("yolov8s")
        names = getattr(model, "names", CLASS_NAMES)

        for img_path in demo_paths:
            image = cv2.imread(img_path)
            self.assertIsNotNone(image, f"Không đọc được ảnh demo: {img_path}")
            img_h, img_w = image.shape[:2]

            results = model.predict(source=image, conf=0.25, iou=0.45, verbose=False)
            raw_dets: List[DetectedObject] = []
            for idx, box in enumerate(results[0].boxes):
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                cls_name = names.get(cls_id, CLASS_NAMES.get(cls_id, f"class_{cls_id}")).lower()
                if (cls_name == "person" and conf < 0.35) or (cls_name != "person" and conf < 0.25):
                    continue
                raw_dets.append(
                    DetectedObject(
                        obj_id=f"obj_{idx}_{cls_name}",
                        cls_id=cls_id,
                        cls_name=cls_name,
                        conf=round(conf, 3),
                        bbox=[round(float(c), 2) for c in box.xyxy[0].tolist()],
                    )
                )

            detections = filter_duplicate_boxes(raw_dets, iou_thresh=0.45)
            evals, summary = self.engine.evaluate(detections, img_w=img_w, img_h=img_h)

            matched_boxes = [
                tuple(ev.matched_helmet_bbox)
                for ev in evals
                if ev.matched_helmet_bbox is not None
            ]
            # Mỗi chiếc mũ chỉ được gán tối đa cho 1 người
            self.assertEqual(
                len(matched_boxes),
                len(set(matched_boxes)),
                f"Phát hiện gán trùng 1 mũ cho nhiều người trên ảnh {os.path.basename(img_path)}",
            )
            self.assertLessEqual(len(matched_boxes), summary.detected_helmets)
            self.assertEqual(len(matched_boxes), summary.helmet_ok)
            self.assertEqual(
                summary.helmet_ok + summary.danger_no_helmet + summary.insufficient_evidence,
                summary.total_workers,
            )


if __name__ == "__main__":
    unittest.main()
