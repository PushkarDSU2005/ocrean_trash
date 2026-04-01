from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from utils import (
    DatasetInfo,
    evaluate_model,
    get_available_device,
    load_training_history,
    prepare_dataset,
    save_json,
    summarize_training_history,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VisionSense marine waste detection with YOLOv8.")
    parser.add_argument("--data", default="data.yaml", help="Path to the source YOLO data.yaml file.")
    parser.add_argument("--model", default="yolov8n.pt", help="Base YOLOv8 checkpoint, for example yolov8n.pt.")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", default="8", help='Batch size or "auto".')
    parser.add_argument("--project", default="runs/train", help="Ultralytics project directory.")
    parser.add_argument("--name", default="visionsense", help="Ultralytics run name.")
    parser.add_argument("--prepared-dir", default="prepared_dataset", help="Prepared dataset output directory.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio when missing.")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test split ratio when missing.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for prepared dataset creation.")
    parser.add_argument("--device", default=None, help='Training device, such as "cpu", "0", or omitted for auto.')
    parser.add_argument("--workers", type=int, default=4, help="Data loader workers.")
    parser.add_argument("--rebuild-dataset", action="store_true", help="Rebuild prepared dataset splits.")
    return parser.parse_args()


def print_dataset_info(dataset_info: DatasetInfo) -> None:
    print("\nVisionSense Dataset Summary")
    print("-" * 48)
    print(f"Source YAML     : {dataset_info.source_yaml}")
    print(f"Prepared YAML   : {dataset_info.prepared_yaml}")
    print(f"Classes         : {dataset_info.num_classes} -> {', '.join(dataset_info.class_names)}")
    print(f"Train images    : {dataset_info.split_counts.get('train', 0)}")
    print(f"Val images      : {dataset_info.split_counts.get('val', 0)}")
    print(f"Test images     : {dataset_info.split_counts.get('test', 0)}")
    print(f"Existing splits : {dataset_info.used_existing_splits}")
    if dataset_info.notes:
        print("Notes:")
        for note in dataset_info.notes[:5]:
            print(f"  - {note}")


def resolve_batch(batch_value: str) -> int:
    return -1 if str(batch_value).strip().lower() == "auto" else int(batch_value)


def main() -> None:
    args = parse_args()
    dataset_info = prepare_dataset(
        data_yaml=args.data,
        output_root=args.prepared_dir,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        rebuild=args.rebuild_dataset,
    )
    print_dataset_info(dataset_info)

    device = args.device if args.device is not None else get_available_device()
    batch = resolve_batch(args.batch)

    print("\nStarting YOLOv8 training...")
    print(f"Model      : {args.model}")
    print(f"Epochs     : {args.epochs}")
    print(f"Image size : {args.imgsz}")
    print(f"Batch      : {args.batch}")
    print(f"Device     : {device}")

    model = YOLO(args.model)
    model.train(
        data=dataset_info.prepared_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        project=args.project,
        name=args.name,
        device=device,
        workers=args.workers,
        pretrained=True,
        seed=args.seed,
        plots=True,
        save=True,
        cache=False,
    )

    save_dir = Path(model.trainer.save_dir)
    best_model = save_dir / "weights" / "best.pt"
    history = load_training_history(save_dir / "results.csv")
    history_summary = summarize_training_history(history)
    val_metrics = evaluate_model(best_model, dataset_info.prepared_yaml, split="val", imgsz=args.imgsz, batch=8, device=device)
    test_metrics = evaluate_model(best_model, dataset_info.prepared_yaml, split="test", imgsz=args.imgsz, batch=8, device=device)

    training_summary = {
        "project_name": "VisionSense: AI-Powered Marine Waste Detection & Pollution Analysis System",
        "dataset": dataset_info.to_dict(),
        "training": {
            "model": args.model,
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": str(device),
            "save_dir": str(save_dir),
            "best_model": str(best_model),
        },
        "metrics": {
            "final_epoch": history_summary,
            "validation": val_metrics,
            "test": test_metrics,
        },
    }
    save_json(training_summary, save_dir / "training_summary.json")

    print("\nTraining completed.")
    print(f"Best model saved to: {best_model}")
    print("\nFinal Metrics")
    print("-" * 48)
    print(
        f"Losses -> train(box={history_summary.get('train_box_loss', 0):.4f}, "
        f"cls={history_summary.get('train_cls_loss', 0):.4f}, dfl={history_summary.get('train_dfl_loss', 0):.4f})"
    )
    print(
        f"Validation -> precision={val_metrics['precision']:.4f}, recall={val_metrics['recall']:.4f}, "
        f"mAP50={val_metrics['map50']:.4f}, mAP50-95={val_metrics['map50_95']:.4f}"
    )
    print(
        f"Test -> precision={test_metrics['precision']:.4f}, recall={test_metrics['recall']:.4f}, "
        f"mAP50={test_metrics['map50']:.4f}, mAP50-95={test_metrics['map50_95']:.4f}"
    )


if __name__ == "__main__":
    main()
