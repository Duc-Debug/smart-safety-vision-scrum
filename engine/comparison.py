from itertools import combinations
from typing import Dict, List, Sequence, Tuple

from .schemas import ComparisonRegion, DetectedObject, NormalizedBox, RegionDetection, WorkerEvaluation


REGION_MATCH_IOU = 0.50


def box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = width * height
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def find_disagreements(
    model_outputs: Dict[str, Tuple[List[DetectedObject], List[WorkerEvaluation]]],
    width: int,
    height: int,
) -> List[ComparisonRegion]:
    if len(model_outputs) < 2:
        return []

    def normalize(box: Sequence[float]) -> NormalizedBox:
        x1, y1, x2, y2 = box
        return (max(0.0, min(1.0, x1 / width)), max(0.0, min(1.0, y1 / height)),
                max(0.0, min(1.0, x2 / width)), max(0.0, min(1.0, y2 / height)))

    candidates = []
    for model, (detections, evaluations) in model_outputs.items():
        helmets_by_person = {
            tuple(worker.person_bbox): worker.matched_helmet_bbox
            for worker in evaluations
            if "PersonDetected" in worker.facts and worker.matched_helmet_bbox is not None
        }
        for detection in detections:
            if detection.cls_name in ("person", "helmet"):
                matched_helmet = helmets_by_person.get(tuple(detection.bbox)) if detection.cls_name == "person" else None
                candidates.append((model, detection.cls_name, RegionDetection(
                    bbox=normalize(detection.bbox),
                    confidence=detection.conf,
                    matched_helmet_bbox=normalize(matched_helmet) if matched_helmet is not None else None,
                )))

    # A group keeps one box per model, anchored to its highest-confidence detection.
    regions: List[ComparisonRegion] = []
    for model, class_name, detection in sorted(candidates, key=lambda item: item[2].confidence, reverse=True):
        eligible = (
            (box_iou(region.bbox, detection.bbox), region)
            for region in regions
            if region.class_name == class_name and model not in region.detections
        )
        overlap, region = max(eligible, key=lambda item: item[0], default=(0.0, None))
        if region is not None and overlap >= REGION_MATCH_IOU:
            region.detections[model] = detection
        else:
            regions.append(ComparisonRegion(class_name=class_name, bbox=detection.bbox, detections={model: detection}))

    disagreements = []
    for region in regions:
        if region.class_name == "person":
            matches = [detection.matched_helmet_bbox for detection in region.detections.values()]
            region.helmet_match_differs = any(
                (first is None) != (second is None)
                or (first is not None and second is not None and box_iou(first, second) < REGION_MATCH_IOU)
                for first, second in combinations(matches, 2)
            )
        if len(region.detections) < len(model_outputs) or region.helmet_match_differs:
            disagreements.append(region)

    return sorted(disagreements, key=lambda region: (region.class_name != "person", region.bbox[1], region.bbox[0]))
