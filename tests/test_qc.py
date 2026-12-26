from pathlib import Path
import numpy as np
from src.qc_engine import QualityControlEngine
from src.report_generator import generate_pdf_report


def test_evaluate_status_rules():
    assert QualityControlEngine._evaluate_status([]) == "PASS"
    assert QualityControlEngine._evaluate_status(["patches"]) == "FAIL (Minor)"
    assert QualityControlEngine._evaluate_status(["patches", "inclusion"]) == "FAIL (Minor)"
    assert QualityControlEngine._evaluate_status(["patches", "inclusion", "pitted_surface"]) == "FAIL (Critical)"
    assert QualityControlEngine._evaluate_status(["crazing"]) == "FAIL (Critical)"
    assert QualityControlEngine._evaluate_status(["scratches"]) == "FAIL (Critical)"


def test_pdf_report_generation(tmp_path: Path):
    dummy_img = np.zeros((200, 200, 3), dtype=np.uint8)
    sample_records = [
        {
            "timestamp": "2026-12-26 12:00:00",
            "filename": "test_1.jpg",
            "status": "FAIL (Critical)",
            "defect_count": 1,
            "defect_types": ["scratches"],
            "avg_confidence": 0.88,
            "annotated_rgb": dummy_img,
        }
    ]
    out_pdf = tmp_path / "test_report.pdf"
    result_path = generate_pdf_report(sample_records, output_path=out_pdf)
    assert result_path.exists()
    assert result_path.stat().st_size > 0
