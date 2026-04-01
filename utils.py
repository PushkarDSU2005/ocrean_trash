from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CONTEXT_CLASSES = {"boat", "fish", "person", "animal", "bird", "turtle", "seal", "dolphin", "whale"}
PLASTIC_TOKENS = ("plastic", "bottle", "wrapper", "bag")
TRASH_TOKENS = ("trash_pile", "trash pile", "trash", "garbage", "debris", "dump")
FISHING_NET_TOKENS = ("fishing_net", "fishing net", "net")
MARINE_LIFE_TOKENS = ("fish", "turtle", "seal", "dolphin", "whale")


@dataclass
class DatasetInfo:
    source_yaml: str
    prepared_yaml: str
    project_root: str
    train_dir: str
    val_dir: str
    test_dir: str
    class_names: list[str]
    num_classes: int
    sample_count: int
    used_existing_splits: bool
    split_counts: dict[str, int]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_yaml(yaml_path: str | Path) -> dict[str, Any]:
    yaml_path = Path(yaml_path)
    return yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}


def save_yaml(data: dict[str, Any], yaml_path: str | Path) -> Path:
    yaml_path = Path(yaml_path)
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return yaml_path


def save_json(data: dict[str, Any], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return output_path


def normalize_class_names(config: dict[str, Any]) -> list[str]:
    names = config.get("names", [])
    if isinstance(names, dict):
        names = [value for _, value in sorted(names.items(), key=lambda item: int(item[0]))]
    names = [str(name).strip() for name in names]
    nc = int(config.get("nc", len(names)))
    if not names:
        names = [f"class_{index}" for index in range(nc)]
    if len(names) != nc:
        raise ValueError(f"Class mismatch in data.yaml: nc={nc}, names={len(names)}")
    return names


def normalize_image_dir(path: Path) -> Path | None:
    if path.is_dir() and path.name.lower() == "images":
        return path
    if path.is_dir() and (path / "images").is_dir():
        return path / "images"
    return path if path.is_dir() else None


def candidate_split_dirs(project_root: Path, yaml_dir: Path, configured: str | None, split_key: str) -> list[Path]:
    aliases = {
        "train": ["train", "training"],
        "val": ["val", "valid", "validation"],
        "test": ["test", "testing"],
    }
    candidates: list[Path] = []
    if configured:
        configured_path = Path(str(configured))
        if configured_path.is_absolute():
            candidates.append(configured_path)
        else:
            candidates.append((yaml_dir / configured_path).resolve())
            candidates.append((project_root / configured_path).resolve())
        if configured_path.name.lower() == "images":
            parent_name = configured_path.parent.name
            if parent_name:
                candidates.append((project_root / parent_name / "images").resolve())
                candidates.append((yaml_dir / parent_name / "images").resolve())
    for alias in aliases[split_key]:
        candidates.append((project_root / alias / "images").resolve())
        candidates.append((yaml_dir / alias / "images").resolve())
        candidates.append((project_root / alias).resolve())
        candidates.append((yaml_dir / alias).resolve())
    return candidates


def locate_split_dir(project_root: Path, yaml_path: Path, configured: str | None, split_key: str) -> Path | None:
    yaml_dir = yaml_path.parent.resolve()
    for candidate in candidate_split_dirs(project_root, yaml_dir, configured, split_key):
        normalized = normalize_image_dir(candidate)
        if normalized and normalized.exists():
            return normalized
    aliases = {
        "train": {"train", "training"},
        "val": {"val", "valid", "validation"},
        "test": {"test", "testing"},
    }
    for found_dir in project_root.rglob("*"):
        if found_dir.is_dir() and found_dir.name.lower() in aliases[split_key]:
            normalized = normalize_image_dir(found_dir)
            if normalized and normalized.exists():
                return normalized
    return None


def label_path_for_image(image_path: Path) -> Path:
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def list_image_files(image_dir: Path) -> list[Path]:
    return sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file())


def collect_samples(image_dir: Path) -> list[dict[str, Path | None]]:
    samples: list[dict[str, Path | None]] = []
    for image_path in list_image_files(image_dir):
        label_path = label_path_for_image(image_path)
        samples.append({"image": image_path, "label": label_path if label_path.exists() else None})
    return samples


def validate_label_indices(samples: list[dict[str, Path | None]], num_classes: int) -> list[str]:
    issues: list[str] = []
    for sample in samples:
        label_path = sample["label"]
        if not label_path:
            continue
        for line_number, line in enumerate(Path(label_path).read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            try:
                class_id = int(float(parts[0]))
            except ValueError:
                issues.append(f"Invalid class id in {label_path} at line {line_number}")
                continue
            if class_id < 0 or class_id >= num_classes:
                issues.append(f"Out-of-range class id {class_id} in {label_path} at line {line_number}")
    return issues


def make_split_sizes(total: int, val_ratio: float, test_ratio: float) -> tuple[int, int, int]:
    if total < 3:
        return total, 0, 0
    val_size = max(1, int(round(total * val_ratio)))
    test_size = max(1, int(round(total * test_ratio)))
    train_size = total - val_size - test_size
    if train_size < 1:
        train_size = max(1, total - 2)
        remaining = total - train_size
        val_size = max(1, remaining // 2)
        test_size = remaining - val_size
    return train_size, val_size, test_size


def unique_destination(image_name: str, destination_dir: Path) -> str:
    candidate = image_name
    stem = Path(image_name).stem
    suffix = Path(image_name).suffix
    index = 1
    while (destination_dir / candidate).exists():
        candidate = f"{stem}_{index}{suffix}"
        index += 1
    return candidate


def copy_sample(sample: dict[str, Path | None], split_root: Path) -> None:
    image_dir = ensure_dir(split_root / "images")
    label_dir = ensure_dir(split_root / "labels")
    image_path = Path(sample["image"])
    label_path = sample["label"]
    output_name = unique_destination(image_path.name, image_dir)
    shutil.copy2(image_path, image_dir / output_name)
    output_label = label_dir / f"{Path(output_name).stem}.txt"
    if label_path and Path(label_path).exists():
        shutil.copy2(Path(label_path), output_label)
    else:
        output_label.write_text("", encoding="utf-8")


def prepare_dataset(
    data_yaml: str | Path = "data.yaml",
    output_root: str | Path = "prepared_dataset",
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    rebuild: bool = False,
) -> DatasetInfo:
    yaml_path = Path(data_yaml).resolve()
    project_root = yaml_path.parent.resolve()
    output_root = Path(output_root).resolve()
    prepared_yaml = output_root / "data_prepared.yaml"

    if prepared_yaml.exists() and not rebuild:
        cached = read_yaml(prepared_yaml)
        notes = ["Using cached prepared dataset configuration."]
        return DatasetInfo(
            source_yaml=str(yaml_path),
            prepared_yaml=str(prepared_yaml),
            project_root=str(project_root),
            train_dir=str(Path(cached["train"]).resolve()),
            val_dir=str(Path(cached["val"]).resolve()),
            test_dir=str(Path(cached["test"]).resolve()),
            class_names=normalize_class_names(cached),
            num_classes=int(cached["nc"]),
            sample_count=sum(1 for _ in list_image_files(Path(cached["train"]).resolve())),
            used_existing_splits=bool(cached.get("used_existing_splits", False)),
            split_counts=cached.get("split_counts", {}),
            notes=notes,
        )

    config = read_yaml(yaml_path)
    class_names = normalize_class_names(config)

    train_dir = locate_split_dir(project_root, yaml_path, config.get("train"), "train")
    val_dir = locate_split_dir(project_root, yaml_path, config.get("val"), "val")
    test_dir = locate_split_dir(project_root, yaml_path, config.get("test"), "test")

    if not train_dir:
        raise FileNotFoundError("Training images directory could not be resolved from data.yaml or workspace.")

    notes: list[str] = []
    used_existing_splits = all(split_dir is not None for split_dir in (train_dir, val_dir, test_dir))

    if used_existing_splits:
        split_dirs = {"train": train_dir, "val": val_dir, "test": test_dir}
        split_counts = {
            split: len(list_image_files(split_dir)) for split, split_dir in split_dirs.items() if split_dir is not None
        }
        notes.append("Resolved train/val/test paths from the existing dataset structure.")
        output_root.mkdir(parents=True, exist_ok=True)
        prepared = {
            "path": str(output_root).replace("\\", "/"),
            "train": str(train_dir.resolve()).replace("\\", "/"),
            "val": str(val_dir.resolve()).replace("\\", "/"),
            "test": str(test_dir.resolve()).replace("\\", "/"),
            "nc": len(class_names),
            "names": class_names,
            "used_existing_splits": True,
            "split_counts": split_counts,
        }
        save_yaml(prepared, prepared_yaml)
        all_samples = collect_samples(train_dir) + collect_samples(val_dir) + collect_samples(test_dir)
        issues = validate_label_indices(all_samples, len(class_names))
        notes.extend(issues[:10])
        return DatasetInfo(
            source_yaml=str(yaml_path),
            prepared_yaml=str(prepared_yaml),
            project_root=str(project_root),
            train_dir=str(train_dir.resolve()),
            val_dir=str(val_dir.resolve()),
            test_dir=str(test_dir.resolve()),
            class_names=class_names,
            num_classes=len(class_names),
            sample_count=sum(split_counts.values()),
            used_existing_splits=True,
            split_counts=split_counts,
            notes=notes,
        )

    notes.append("Validation and/or test splits were missing, so a clean prepared dataset was created.")
    combined_samples: list[dict[str, Path | None]] = []
    seen_images: set[str] = set()
    for image_dir in [train_dir, val_dir, test_dir]:
        if not image_dir:
            continue
        for sample in collect_samples(image_dir):
            image_key = str(Path(sample["image"]).resolve())
            if image_key in seen_images:
                continue
            seen_images.add(image_key)
            combined_samples.append(sample)

    if not combined_samples:
        raise FileNotFoundError("No images were found while preparing the dataset.")

    issues = validate_label_indices(combined_samples, len(class_names))
    notes.extend(issues[:10])

    if output_root.exists() and rebuild:
        shutil.rmtree(output_root)
    ensure_dir(output_root)

    rng = random.Random(seed)
    rng.shuffle(combined_samples)
    train_size, val_size, test_size = make_split_sizes(len(combined_samples), val_ratio, test_ratio)
    train_samples = combined_samples[:train_size]
    val_samples = combined_samples[train_size : train_size + val_size]
    test_samples = combined_samples[train_size + val_size : train_size + val_size + test_size]

    split_samples = {"train": train_samples, "valid": val_samples, "test": test_samples}
    for split_name, samples in split_samples.items():
        for sample in samples:
            copy_sample(sample, output_root / split_name)

    prepared = {
        "path": str(output_root).replace("\\", "/"),
        "train": str((output_root / "train" / "images").resolve()).replace("\\", "/"),
        "val": str((output_root / "valid" / "images").resolve()).replace("\\", "/"),
        "test": str((output_root / "test" / "images").resolve()).replace("\\", "/"),
        "nc": len(class_names),
        "names": class_names,
        "used_existing_splits": False,
        "split_counts": {"train": len(train_samples), "val": len(val_samples), "test": len(test_samples)},
    }
    save_yaml(prepared, prepared_yaml)

    return DatasetInfo(
        source_yaml=str(yaml_path),
        prepared_yaml=str(prepared_yaml),
        project_root=str(project_root),
        train_dir=str((output_root / "train" / "images").resolve()),
        val_dir=str((output_root / "valid" / "images").resolve()),
        test_dir=str((output_root / "test" / "images").resolve()),
        class_names=class_names,
        num_classes=len(class_names),
        sample_count=len(combined_samples),
        used_existing_splits=False,
        split_counts={"train": len(train_samples), "val": len(val_samples), "test": len(test_samples)},
        notes=notes,
    )


def get_available_device(prefer_gpu: bool = True) -> str | int:
    if prefer_gpu and torch is not None and torch.cuda.is_available():
        return 0
    return "cpu"


def load_model(model_path: str | Path) -> YOLO:
    return YOLO(str(model_path))


def read_image(image_path: str | Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    return image


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def stable_color(name: str) -> tuple[int, int, int]:
    seed = sum((index + 1) * ord(char) for index, char in enumerate(name))
    blue = 80 + (seed * 13) % 150
    green = 90 + (seed * 29) % 140
    red = 70 + (seed * 47) % 160
    return int(blue), int(green), int(red)


def is_waste_class(class_name: str) -> bool:
    lowered = class_name.strip().lower()
    if lowered in CONTEXT_CLASSES:
        return False
    waste_tokens = ("bottle", "plastic", "wrapper", "bag", "can", "glass", "net", "trash", "garbage", "debris")
    return any(token in lowered for token in waste_tokens) or lowered not in CONTEXT_CLASSES


def parse_yolo_result(result: Any) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    if result.boxes is None or len(result.boxes) == 0:
        return detections
    names = result.names if isinstance(result.names, dict) else {}
    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    for box, confidence, class_id in zip(boxes, confidences, classes, strict=False):
        x1, y1, x2, y2 = [int(value) for value in box]
        class_name = names.get(int(class_id), str(class_id))
        detections.append(
            {
                "class_id": int(class_id),
                "class_name": class_name,
                "confidence": float(confidence),
                "bbox": [x1, y1, x2, y2],
                "is_waste": is_waste_class(class_name),
            }
        )
    return detections


def count_matching_classes(class_counts: Counter[str], tokens: tuple[str, ...]) -> int:
    total = 0
    for class_name, count in class_counts.items():
        lowered = class_name.lower()
        if any(token in lowered for token in tokens):
            total += count
    return total


def pollution_level_from_count(total_objects: int) -> str:
    if total_objects < 5:
        return "Low"
    if total_objects <= 15:
        return "Medium"
    return "High"


def risk_level_from_analysis(pollution_level: str, plastic_count: int, trash_pile_count: int, net_count: int) -> str:
    severity = {"Low": 1, "Medium": 2, "High": 3}[pollution_level]
    if plastic_count >= 8:
        severity = max(severity, 3)
    if trash_pile_count >= 1:
        severity = max(severity, 3)
    if net_count >= 1:
        severity = max(severity, 3)
    levels = {1: "Low", 2: "Medium", 3: "High"}
    return levels[severity]


def build_insights(
    waste_class_counts: Counter[str],
    context_class_counts: Counter[str],
    waste_count: int,
    pollution_level: str,
) -> tuple[list[str], str]:
    insights: list[str] = []
    plastic_count = count_matching_classes(waste_class_counts, PLASTIC_TOKENS)
    trash_pile_count = count_matching_classes(waste_class_counts, TRASH_TOKENS)
    net_count = count_matching_classes(waste_class_counts, FISHING_NET_TOKENS)
    marine_life_count = count_matching_classes(context_class_counts, MARINE_LIFE_TOKENS)

    if plastic_count >= 5:
        insights.append("High plastic pollution detected across the scene.")
    elif plastic_count >= 2:
        insights.append("Plastic debris is the dominant visible waste type.")

    if trash_pile_count >= 1:
        insights.append("Severe waste accumulation detected in the monitored area.")

    if net_count >= 1:
        insights.append("Marine life risk detected due to possible fishing net entanglement.")

    if marine_life_count >= 1 and waste_count >= 3:
        insights.append("Marine life is visible near polluted water, increasing ecological exposure.")

    if pollution_level == "High":
        summary = "Area shows significant marine pollution with a high concentration of waste."
    elif pollution_level == "Medium":
        summary = "Area shows moderate marine pollution and should be prioritized for cleanup."
    else:
        summary = "Area shows limited visible waste, but continued monitoring is recommended."

    if not insights:
        insights.append(summary)
    return insights, summary


def analyze_detections(detections: list[dict[str, Any]], image_shape: tuple[int, int, int]) -> dict[str, Any]:
    height, width = image_shape[:2]
    image_area = max(1, int(height * width))
    class_counts = Counter(detection["class_name"] for detection in detections)
    waste_detections = [detection for detection in detections if detection["is_waste"]]
    context_detections = [detection for detection in detections if not detection["is_waste"]]
    waste_class_counts = Counter(detection["class_name"] for detection in waste_detections)
    context_class_counts = Counter(detection["class_name"] for detection in context_detections)
    waste_count = len(waste_detections)
    pollution_level = pollution_level_from_count(waste_count)
    plastic_count = count_matching_classes(waste_class_counts, PLASTIC_TOKENS)
    trash_pile_count = count_matching_classes(waste_class_counts, TRASH_TOKENS)
    net_count = count_matching_classes(waste_class_counts, FISHING_NET_TOKENS)
    insights, summary = build_insights(waste_class_counts, context_class_counts, waste_count, pollution_level)
    density = waste_count / image_area
    density_per_mp = waste_count / max(image_area / 1_000_000, 1e-6)
    risk_level = risk_level_from_analysis(pollution_level, plastic_count, trash_pile_count, net_count)
    dominant_waste = waste_class_counts.most_common(1)[0][0] if waste_class_counts else "None"
    average_confidence = float(np.mean([detection["confidence"] for detection in detections])) if detections else 0.0
    return {
        "total_detections": len(detections),
        "waste_count": waste_count,
        "class_counts": dict(class_counts.most_common()),
        "waste_class_counts": dict(waste_class_counts.most_common()),
        "context_class_counts": dict(context_class_counts.most_common()),
        "image_area": image_area,
        "density": round(density, 8),
        "density_per_mp": round(density_per_mp, 2),
        "pollution_level": pollution_level,
        "risk_level": risk_level,
        "dominant_waste_class": dominant_waste,
        "average_confidence": round(average_confidence, 4),
        "insights": insights,
        "summary": summary,
    }


def create_heatmap(image: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    if image is None:
        raise ValueError("A valid image array is required to build a heatmap.")
    height, width = image.shape[:2]
    heat = np.zeros((height, width), dtype=np.float32)
    for detection in detections:
        if not detection["is_waste"]:
            continue
        x1, y1, x2, y2 = detection["bbox"]
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width, x2))
        y2 = max(0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        heat[y1:y2, x1:x2] += max(detection["confidence"], 0.2)
    if float(heat.max()) <= 0.0:
        return image.copy()
    heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=31, sigmaY=31)
    heat = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.58, heat_color, 0.42, 0)


def draw_panel(image: np.ndarray, analysis: dict[str, Any], title: str = "VisionSense") -> None:
    height, width = image.shape[:2]
    panel_width = min(360, width - 20)
    overlay = image.copy()
    cv2.rectangle(overlay, (12, 12), (12 + panel_width, 210), (8, 34, 52), -1)
    cv2.addWeighted(overlay, 0.62, image, 0.38, 0, image)
    lines = [
        title,
        f"Detections: {analysis['total_detections']}",
        f"Waste Objects: {analysis['waste_count']}",
        f"Pollution: {analysis['pollution_level']}",
        f"Risk: {analysis['risk_level']}",
        f"Density: {analysis['density_per_mp']} obj/MP",
        f"Primary Waste: {analysis['dominant_waste_class']}",
    ]
    y = 42
    for index, line in enumerate(lines):
        font_scale = 0.85 if index == 0 else 0.6
        thickness = 2 if index == 0 else 1
        color = (242, 247, 250) if index == 0 else (219, 233, 240)
        cv2.putText(image, line, (26, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
        y += 28

    insight_y = 186
    top_insight = analysis["insights"][0][:48]
    cv2.putText(
        image,
        top_insight,
        (26, insight_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (124, 233, 255),
        1,
        cv2.LINE_AA,
    )


def annotate_image(image: np.ndarray, detections: list[dict[str, Any]], analysis: dict[str, Any]) -> np.ndarray:
    annotated = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        class_name = detection["class_name"]
        confidence = detection["confidence"]
        color = stable_color(class_name) if detection["is_waste"] else (84, 186, 252)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{class_name} {confidence:.2f}"
        (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(24, y1)
        cv2.rectangle(
            annotated,
            (x1, label_y - label_height - 10),
            (x1 + label_width + 10, label_y),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 5, label_y - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    draw_panel(annotated, analysis)
    return annotated


def run_inference_on_image(
    model: YOLO,
    image_bgr: np.ndarray,
    conf_threshold: float = 0.25,
    device: str | int | None = None,
) -> dict[str, Any]:
    results = model.predict(source=image_bgr, conf=conf_threshold, device=device, verbose=False)
    result = results[0]
    detections = parse_yolo_result(result)
    analysis = analyze_detections(detections, image_bgr.shape)
    annotated = annotate_image(image_bgr, detections, analysis)
    heatmap = create_heatmap(image_bgr, detections)
    return {
        "detections": detections,
        "analysis": analysis,
        "annotated_image": annotated,
        "heatmap_image": heatmap,
        "raw_result": result,
    }


def compare_cleanup(before_analysis: dict[str, Any], after_analysis: dict[str, Any]) -> dict[str, Any]:
    before_count = before_analysis["waste_count"]
    after_count = after_analysis["waste_count"]
    count_reduction = before_count - after_count
    density_reduction = before_analysis["density_per_mp"] - after_analysis["density_per_mp"]
    improvement = (count_reduction / before_count * 100.0) if before_count > 0 else 0.0
    if count_reduction > 0:
        summary = f"Cleanup impact detected: {count_reduction} fewer waste objects and a {improvement:.1f}% reduction."
    elif count_reduction == 0:
        summary = "No visible cleanup change was detected between the two images."
    else:
        summary = "The post-cleanup image shows more visible waste than the baseline image."
    return {
        "before_waste_count": before_count,
        "after_waste_count": after_count,
        "count_reduction": count_reduction,
        "density_reduction_per_mp": round(density_reduction, 2),
        "improvement_percent": round(improvement, 2),
        "summary": summary,
    }


def write_detection_bundle(output_dir: str | Path, source_name: str, bundle: dict[str, Any]) -> dict[str, str]:
    output_dir = ensure_dir(output_dir)
    annotated_path = output_dir / f"{source_name}_detected.jpg"
    heatmap_path = output_dir / f"{source_name}_heatmap.jpg"
    json_path = output_dir / f"{source_name}_analysis.json"
    cv2.imwrite(str(annotated_path), bundle["annotated_image"])
    cv2.imwrite(str(heatmap_path), bundle["heatmap_image"])
    save_json(
        {
            "analysis": bundle["analysis"],
            "detections": bundle["detections"],
            "saved_files": {
                "annotated_image": str(annotated_path),
                "heatmap_image": str(heatmap_path),
            },
        },
        json_path,
    )
    return {
        "annotated_image": str(annotated_path),
        "heatmap_image": str(heatmap_path),
        "analysis_json": str(json_path),
    }


def write_folder_summary(output_dir: str | Path, summaries: list[dict[str, Any]]) -> Path:
    output_dir = ensure_dir(output_dir)
    csv_path = output_dir / "folder_summary.csv"
    fieldnames = [
        "source",
        "total_detections",
        "waste_count",
        "pollution_level",
        "risk_level",
        "density",
        "density_per_mp",
        "dominant_waste_class",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for item in summaries:
            analysis = item["analysis"]
            writer.writerow(
                {
                    "source": item["source"],
                    "total_detections": analysis["total_detections"],
                    "waste_count": analysis["waste_count"],
                    "pollution_level": analysis["pollution_level"],
                    "risk_level": analysis["risk_level"],
                    "density": analysis["density"],
                    "density_per_mp": analysis["density_per_mp"],
                    "dominant_waste_class": analysis["dominant_waste_class"],
                }
            )
    return csv_path


def load_training_history(csv_path: str | Path) -> list[dict[str, str]]:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return []
    with csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def extract_metric(metrics: dict[str, Any], partial_key: str, default: float = 0.0) -> float:
    for key, value in metrics.items():
        if partial_key.lower() in key.lower():
            try:
                return float(value)
            except (TypeError, ValueError):
                return default
    return default


def evaluate_model(
    model_path: str | Path,
    data_yaml: str | Path,
    split: str = "val",
    imgsz: int = 640,
    batch: int = 8,
    device: str | int | None = None,
) -> dict[str, float]:
    model = load_model(model_path)
    metrics = model.val(data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, device=device, verbose=False)
    raw = getattr(metrics, "results_dict", {}) or {}
    return {
        "precision": round(extract_metric(raw, "precision"), 4),
        "recall": round(extract_metric(raw, "recall"), 4),
        "map50": round(extract_metric(raw, "mAP50"), 4),
        "map50_95": round(extract_metric(raw, "mAP50-95"), 4),
    }


def summarize_training_history(history: list[dict[str, str]]) -> dict[str, float]:
    if not history:
        return {}
    final_epoch = history[-1]
    return {
        "train_box_loss": round(extract_metric(final_epoch, "train/box_loss"), 4),
        "train_cls_loss": round(extract_metric(final_epoch, "train/cls_loss"), 4),
        "train_dfl_loss": round(extract_metric(final_epoch, "train/dfl_loss"), 4),
        "val_box_loss": round(extract_metric(final_epoch, "val/box_loss"), 4),
        "val_cls_loss": round(extract_metric(final_epoch, "val/cls_loss"), 4),
        "val_dfl_loss": round(extract_metric(final_epoch, "val/dfl_loss"), 4),
        "precision": round(extract_metric(final_epoch, "metrics/precision"), 4),
        "recall": round(extract_metric(final_epoch, "metrics/recall"), 4),
        "map50": round(extract_metric(final_epoch, "metrics/mAP50"), 4),
        "map50_95": round(extract_metric(final_epoch, "metrics/mAP50-95"), 4),
    }
