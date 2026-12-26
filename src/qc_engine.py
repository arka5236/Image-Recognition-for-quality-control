import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

CRITICAL_CLASSES = {"crazing", "scratches"}


class QualityControlEngine:
    def __init__(
        self,
        model_path: str | Path = "models/best.pt",
        db_path: str | Path = "reports/qc_logs.db",
        conf_threshold: float = 0.40,
        iou_threshold: float = 0.45,
    ) -> None:
        self.model = YOLO(str(model_path))
        self.db_path = Path(db_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    status TEXT NOT NULL,
                    defect_count INTEGER NOT NULL,
                    defect_types TEXT NOT NULL,
                    avg_confidence REAL NOT NULL
                )
                """
            )

    @staticmethod
    def _evaluate_status(defect_types: list[str]) -> str:
        count = len(defect_types)
        if count == 0:
            return "PASS"
        if count >= 3 or any(d in CRITICAL_CLASSES for d in defect_types):
            return "FAIL (Critical)"
        return "FAIL (Minor)"

    def inspect_image(
        self,
        image_bgr: np.ndarray,
        filename: str = "uploaded_image.jpg",
        log_result: bool = True,
    ) -> dict[str, Any]:
        """Run defect detection on a single BGR OpenCV image."""
        results = self.model.predict(
            source=image_bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=320,
            verbose=False,
        )[0]

        defect_types: list[str] = []
        confidences: list[float] = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            defect_types.append(self.model.names[cls_id])
            confidences.append(conf)

        status = self._evaluate_status(defect_types)
        avg_conf = round(float(np.mean(confidences)), 4) if confidences else 0.0
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        annotated_bgr = results.plot()

        record = {
            "timestamp": timestamp,
            "filename": filename,
            "status": status,
            "defect_count": len(defect_types),
            "defect_types": defect_types,
            "avg_confidence": avg_conf,
            "annotated_rgb": cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
        }

        if log_result:
            self._log_to_db(record)

        return record

    def inspect_folder(self, folder_path: str | Path) -> pd.DataFrame:
        """Batch-inspect all .jpg/.png images in a folder."""
        folder = Path(folder_path)
        image_paths = sorted(
            [p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )
        rows = []
        for path in image_paths:
            img = cv2.imread(str(path))
            if img is None:
                continue
            res = self.inspect_image(img, filename=path.name, log_result=True)
            rows.append({k: v for k, v in res.items() if k != "annotated_rgb"})
        return pd.DataFrame(rows)

    def _log_to_db(self, record: dict[str, Any]) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO inspections
                (timestamp, filename, status, defect_count, defect_types, avg_confidence)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record["timestamp"],
                    record["filename"],
                    record["status"],
                    record["defect_count"],
                    json.dumps(record["defect_types"]),
                    record["avg_confidence"],
                ),
            )

    def get_history_df(self) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query("SELECT * FROM inspections ORDER BY id DESC", conn)
        return df