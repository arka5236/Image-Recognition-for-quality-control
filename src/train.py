import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

DATA_YAML = Path("data/neu_yolo/data.yaml")
MODEL_OUT = Path("models/best.pt")

# Safe augmentations: preserve thin defects (scratches, crazing)
AUGMENT_ARGS = {
    "fliplr": 0.5,
    "flipud": 0.5,
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.2,
    "degrees": 10.0,
    "scale": 0.2,
    "perspective": 0.0,
    "shear": 0.0,
    "mosaic": 0.3,
}


def train_and_evaluate() -> None:
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. Fine-tune pretrained YOLOv8s
    model = YOLO("yolov8s.pt")
    results = model.train(
        data=str(DATA_YAML),
        epochs=80,
        imgsz=320,
        batch=16,
        device=device,
        project="runs/neu_qc",
        name="yolov8s_neu",
        patience=20,
        exist_ok=True,
        **AUGMENT_ARGS,
    )

    # 2. Export best.pt to models/
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, MODEL_OUT)
    print(f"\nSaved best weights to: {MODEL_OUT.resolve()}")

    # 3. Per-class evaluation (also saves confusion_matrix.png & PR_curve.png)
    best_model = YOLO(str(MODEL_OUT))
    val_metrics = best_model.val(data=str(DATA_YAML), imgsz=320, device=device)

    print("\n=== Overall Validation Metrics ===")
    print(f"mAP@0.5:      {val_metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {val_metrics.box.map:.4f}")
    print(f"Precision:    {val_metrics.box.mp:.4f}")
    print(f"Recall:       {val_metrics.box.mr:.4f}")

    print("\n=== Per-Class Metrics ===")
    print(f"{'Class':<18} {'Precision':>10} {'Recall':>10} {'mAP@0.5':>10} {'mAP@0.5:95':>12}")
    print("-" * 64)
    for idx, cls_name in best_model.names.items():
        p, r, ap50, ap = val_metrics.box.class_result(idx)
        print(f"{cls_name:<18} {p:>10.4f} {r:>10.4f} {ap50:>10.4f} {ap:>12.4f}")

    # 4. Threshold tuning to minimize false negatives (missed defects)
    print("\n=== Confidence / IoU Threshold Sweep ===")
    for conf in (0.25, 0.35, 0.40):
        for iou in (0.45, 0.55):
            m = best_model.val(
                data=str(DATA_YAML), imgsz=320, conf=conf, iou=iou, device=device, verbose=False
            )
            print(
                f"conf={conf:.2f}, iou={iou:.2f} -> "
                f"P={m.box.mp:.4f}, R={m.box.mr:.4f}, mAP50={m.box.map50:.4f}"
            )


if __name__ == "__main__":
    train_and_evaluate()