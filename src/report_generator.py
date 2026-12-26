import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from fpdf import FPDF
from PIL import Image


def generate_pdf_report(
    records: list[dict[str, Any]],
    output_path: str | Path = "reports/quality_report.pdf",
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = len(records)
    failed = [r for r in records if r["status"] != "PASS"]
    defect_rate = (len(failed) / total * 100.0) if total else 0.0

    all_defects = [d for r in records for d in r["defect_types"]]
    defect_counts = Counter(all_defects)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Automated Quality Control Assessment Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="C"
    )
    pdf.ln(6)

    # Summary KPIs
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Batch Inspection Summary", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, f"Total Products Inspected: {total}", ln=True)
    pdf.cell(0, 7, f"Passed: {total - len(failed)}  |  Failed: {len(failed)}", ln=True)
    pdf.cell(0, 7, f"Overall Defect Rate: {defect_rate:.2f}%", ln=True)
    pdf.cell(0, 7, f"Total Defects Detected: {len(all_defects)}", ln=True)
    pdf.ln(5)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # Defect Distribution Chart
        if defect_counts:
            chart_path = tmp / "defect_chart.png"
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.bar(defect_counts.keys(), defect_counts.values(), color="#d9534f")
            ax.set_title("Defect Distribution by Class")
            ax.set_ylabel("Count")
            plt.xticks(rotation=25, ha="right")
            plt.tight_layout()
            fig.savefig(chart_path, dpi=150)
            plt.close(fig)

            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 8, "2. Defect Breakdown", ln=True)
            pdf.image(str(chart_path), w=160)
            pdf.ln(5)

        # Sample Flagged Images (up to 4)
        if failed:
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 8, "3. Sample Flagged Products", ln=True)
            for idx, rec in enumerate(failed[:4]):
                img_file = tmp / f"flagged_{idx}.jpg"
                Image.fromarray(rec["annotated_rgb"]).save(img_file)
                pdf.set_font("Helvetica", "", 10)
                pdf.cell(
                    0,
                    6,
                    f"{rec['filename']} | Status: {rec['status']} | "
                    f"Defects: {', '.join(rec['defect_types'])} | Avg Conf: {rec['avg_confidence']:.2f}",
                    ln=True,
                )
                pdf.image(str(img_file), w=75)
                pdf.ln(4)

    pdf.output(str(output_path))
    return output_path