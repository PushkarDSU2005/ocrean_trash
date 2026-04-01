# VisionSense: AI-Powered Marine Waste Detection & Pollution Analysis System

VisionSense is a YOLOv8-based marine waste intelligence system built for hackathon demos. It can train on a custom ocean waste dataset, detect waste in images or webcam streams, calculate pollution density, surface smart risk insights, generate heatmaps, and present everything through a Streamlit dashboard.

## Features

- YOLOv8 training with pretrained weights
- Automatic `data.yaml` repair and dataset preparation
- Single image, folder batch, and live webcam inference
- Waste counting, per-class breakdown, and pollution density analysis
- Smart alerts for plastic concentration, trash accumulation, and marine life risk
- Heatmaps and saved processed outputs
- Before vs after cleanup comparison
- Streamlit dashboard for demo-ready presentations

## Dataset Notes

The provided dataset currently exposes these classes:

- `boat`
- `bottle`
- `can`
- `fish`
- `plastic bag`
- `trash`

VisionSense treats contextual classes like `boat` and `fish` separately from waste-focused pollution metrics, while still visualizing them in detections.

## Project Structure

- `train.py` -> YOLOv8 training and validation
- `detect.py` -> image, folder, webcam, and cleanup comparison inference
- `app.py` -> Streamlit dashboard
- `utils.py` -> dataset repair, analytics, overlays, heatmaps, and helpers
- `prepared_dataset/` -> auto-generated dataset split output when missing
- `outputs/` -> saved detections, heatmaps, and summaries

## Setup

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Train The Model

Recommended fast training:

```bash
python train.py --model yolov8n.pt --epochs 40 --imgsz 640 --batch 8
```

Recommended higher-accuracy training:

```bash
python train.py --model yolov8s.pt --epochs 50 --imgsz 640 --batch 8
```

What the training script does:

- Reads and validates `data.yaml`
- Repairs bad split paths when needed
- Auto-creates clean `train` / `valid` / `test` splits if they are missing
- Trains with pretrained YOLOv8 weights
- Saves the best checkpoint as `runs/train/visionsense/weights/best.pt`
- Writes `training_summary.json` with loss, precision, recall, and mAP metrics

## Run Detection

Single image:

```bash
python detect.py --model runs/train/visionsense/weights/best.pt --source train/images/sample.jpg --show
```

Folder batch:

```bash
python detect.py --model runs/train/visionsense/weights/best.pt --source train/images
```

Live webcam:

```bash
python detect.py --model runs/train/visionsense/weights/best.pt --source 0
```

Cleanup comparison:

```bash
python detect.py --model runs/train/visionsense/weights/best.pt --compare-before before.jpg --compare-after after.jpg --show
```

Outputs are saved automatically to `outputs/`.

## Launch The Dashboard

```bash
streamlit run app.py
```

The dashboard includes:

- Image upload
- Camera snapshot capture
- Detection results
- Pollution level indicator
- Risk level indicator
- Per-class breakdown
- Heatmap visualization
- Before vs after cleanup comparison

## Example Outputs

Expected detection summary:

```text
Total detections : 11
Waste objects    : 9
Pollution level  : Medium
Risk level       : High
Density          : 0.00001406 (14.06 obj/MP)
Primary waste    : plastic bag
Insight          : Area shows moderate marine pollution and should be prioritized for cleanup.
```

Expected smart alerts:

- `High plastic pollution detected across the scene.`
- `Severe waste accumulation detected in the monitored area.`
- `Marine life is visible near polluted water, increasing ecological exposure.`

## Performance Tips

- Use `yolov8n.pt` for faster live webcam demos
- Use `yolov8s.pt` if you want better accuracy and can afford more training time
- GPU is auto-selected when available
- Lower the confidence threshold slightly for harder scenes

## Demo Flow

1. Train the model with `train.py`
2. Run `streamlit run app.py`
3. Show uploaded image detection and heatmap
4. Switch to cleanup comparison
5. Finish with `python detect.py --source 0` for live webcam inference
