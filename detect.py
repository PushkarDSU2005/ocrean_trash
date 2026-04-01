from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from utils import (
    compare_cleanup,
    ensure_dir,
    get_available_device,
    load_model,
    read_image,
    run_inference_on_image,
    save_json,
    write_detection_bundle,
    write_folder_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VisionSense marine waste detection.")
    parser.add_argument(
        "--model",
        default="runs/train/visionsense/weights/best.pt",
        help="Path to the trained YOLOv8 weights.",
    )
    parser.add_argument(
        "--source",
        default="train/images",
        help='Image path, folder path, or webcam source like "0" or "webcam".',
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--device", default=None, help='Inference device, such as "cpu" or "0".')
    parser.add_argument("--output-dir", default="outputs", help="Directory for processed outputs.")
    parser.add_argument("--show", action="store_true", help="Preview processed images in a window.")
    parser.add_argument("--save-every", type=int, default=30, help="Frame interval for saving webcam outputs.")
    parser.add_argument("--compare-before", default=None, help="Optional before-cleanup image path.")
    parser.add_argument("--compare-after", default=None, help="Optional after-cleanup image path.")
    return parser.parse_args()


def is_webcam_source(source: str) -> bool:
    source = str(source).strip().lower()
    return source == "webcam" or source.isdigit()


def iter_image_paths(source_path: Path) -> list[Path]:
    valid_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if source_path.is_file():
        return [source_path]
    if source_path.is_dir():
        return sorted(path for path in source_path.iterdir() if path.is_file() and path.suffix.lower() in valid_suffixes)
    raise FileNotFoundError(f"Source path not found: {source_path}")


def print_analysis_header(name: str, analysis: dict[str, object]) -> None:
    print(f"\n{name}")
    print("-" * len(name))
    print(f"Total detections : {analysis['total_detections']}")
    print(f"Waste objects    : {analysis['waste_count']}")
    print(f"Pollution level  : {analysis['pollution_level']}")
    print(f"Risk level       : {analysis['risk_level']}")
    print(f"Density          : {analysis['density']} ({analysis['density_per_mp']} obj/MP)")
    print(f"Primary waste    : {analysis['dominant_waste_class']}")
    print(f"Insight          : {analysis['summary']}")


def preview_image(title: str, image) -> None:
    cv2.imshow(title, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_image_or_folder_mode(args: argparse.Namespace) -> None:
    model = load_model(args.model)
    device = args.device if args.device is not None else get_available_device()
    output_dir = ensure_dir(args.output_dir)
    source_path = Path(args.source)
    image_paths = iter_image_paths(source_path)
    summaries: list[dict[str, object]] = []

    for image_path in image_paths:
        bundle = run_inference_on_image(
            model=model,
            image_bgr=read_image(image_path),
            conf_threshold=args.conf,
            device=device,
        )
        saved = write_detection_bundle(output_dir, image_path.stem, bundle)
        print_analysis_header(image_path.name, bundle["analysis"])
        print(f"Saved annotated image to: {saved['annotated_image']}")
        print(f"Saved heatmap to        : {saved['heatmap_image']}")
        summaries.append({"source": image_path.name, "analysis": bundle["analysis"]})
        if args.show:
            preview_image(f"VisionSense - {image_path.name}", bundle["annotated_image"])

    if len(summaries) > 1:
        summary_path = write_folder_summary(output_dir, summaries)
        print(f"\nBatch summary saved to: {summary_path}")


def run_webcam_mode(args: argparse.Namespace) -> None:
    model = load_model(args.model)
    device = args.device if args.device is not None else get_available_device()
    output_dir = ensure_dir(Path(args.output_dir) / "webcam")
    webcam_index = 0 if str(args.source).strip().lower() == "webcam" else int(args.source)
    capture = cv2.VideoCapture(webcam_index)

    if not capture.isOpened():
        raise RuntimeError("Unable to open webcam. Check camera permissions or try another source index.")

    print("Starting live webcam detection. Press 'q' to quit.")
    frame_index = 0
    while True:
        success, frame = capture.read()
        if not success:
            break

        bundle = run_inference_on_image(model=model, image_bgr=frame, conf_threshold=args.conf, device=device)
        frame_to_show = bundle["annotated_image"].copy()
        if bundle["analysis"]["risk_level"] == "High":
            cv2.rectangle(frame_to_show, (0, 0), (frame_to_show.shape[1], 34), (0, 0, 180), -1)
            cv2.putText(
                frame_to_show,
                bundle["analysis"]["insights"][0][:70],
                (14, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        cv2.imshow("VisionSense Live Detection", frame_to_show)
        if frame_index % max(args.save_every, 1) == 0:
            write_detection_bundle(output_dir, f"frame_{frame_index:05d}", bundle)
        frame_index += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


def combine_side_by_side(left_image, right_image):
    target_height = min(left_image.shape[0], right_image.shape[0], 720)
    left_ratio = target_height / left_image.shape[0]
    right_ratio = target_height / right_image.shape[0]
    left_resized = cv2.resize(left_image, (int(left_image.shape[1] * left_ratio), target_height))
    right_resized = cv2.resize(right_image, (int(right_image.shape[1] * right_ratio), target_height))
    canvas = cv2.hconcat([left_resized, right_resized])
    return canvas


def run_cleanup_comparison(args: argparse.Namespace) -> None:
    if not args.compare_before or not args.compare_after:
        raise ValueError("Both --compare-before and --compare-after are required for cleanup comparison mode.")

    model = load_model(args.model)
    device = args.device if args.device is not None else get_available_device()
    output_dir = ensure_dir(Path(args.output_dir) / "comparison")

    before_bundle = run_inference_on_image(model, read_image(args.compare_before), conf_threshold=args.conf, device=device)
    after_bundle = run_inference_on_image(model, read_image(args.compare_after), conf_threshold=args.conf, device=device)
    comparison = compare_cleanup(before_bundle["analysis"], after_bundle["analysis"])

    before_saved = write_detection_bundle(output_dir, "before_cleanup", before_bundle)
    after_saved = write_detection_bundle(output_dir, "after_cleanup", after_bundle)
    side_by_side = combine_side_by_side(before_bundle["annotated_image"], after_bundle["annotated_image"])
    side_by_side_path = output_dir / "cleanup_comparison.jpg"
    cv2.imwrite(str(side_by_side_path), side_by_side)
    save_json(
        {
            "comparison": comparison,
            "before": before_bundle["analysis"],
            "after": after_bundle["analysis"],
            "saved_files": {
                "before": before_saved,
                "after": after_saved,
                "comparison_image": str(side_by_side_path),
            },
        },
        output_dir / "cleanup_comparison.json",
    )

    print("\nCleanup Comparison")
    print("-" * 48)
    print(comparison["summary"])
    print(f"Before waste count : {comparison['before_waste_count']}")
    print(f"After waste count  : {comparison['after_waste_count']}")
    print(f"Improvement        : {comparison['improvement_percent']}%")
    print(f"Saved comparison   : {side_by_side_path}")

    if args.show:
        preview_image("VisionSense Cleanup Comparison", side_by_side)


def main() -> None:
    args = parse_args()
    if args.compare_before or args.compare_after:
        run_cleanup_comparison(args)
        return
    if is_webcam_source(args.source):
        run_webcam_mode(args)
        return
    run_image_or_folder_mode(args)


if __name__ == "__main__":
    main()
