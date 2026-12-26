from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.qc_engine import QualityControlEngine
from src.report_generator import generate_pdf_report

st.set_page_config(page_title="Automated QC Defect Inspection", layout="wide")
st.title("Steel Surface Quality Control & Defect Reporting")

# Sidebar Controls
st.sidebar.header("Model Settings")
model_path = st.sidebar.text_input("Model Weights Path", value="models/best.pt")
conf_thresh = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.40, 0.05)
iou_thresh = st.sidebar.slider("IoU Threshold", 0.10, 0.90, 0.45, 0.05)

if not Path(model_path).exists():
    st.warning(f"Model weights not found at `{model_path}`. Run `python src/train.py` first.")
    st.stop()


@st.cache_resource
def load_engine(path: str, conf: float, iou: float) -> QualityControlEngine:
    return QualityControlEngine(model_path=path, conf_threshold=conf, iou_threshold=iou)


engine = load_engine(model_path, conf_thresh, iou_thresh)

tab_inspect, tab_analytics = st.tabs(["Inspection View", "Analytics & Reports"])

# --- TAB 1: INSPECTION VIEW ---
with tab_inspect:
    uploaded_files = st.file_uploader(
        "Upload one or more steel-surface images (.jpg, .png)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        batch_records = []
        for up_file in uploaded_files:
            file_bytes = np.frombuffer(up_file.read(), np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            record = engine.inspect_image(img_bgr, filename=up_file.name, log_result=True)
            batch_records.append(record)

            # Badge & Side-by-Side Comparison
            status = record["status"]
            if status == "PASS":
                st.success(f"**{up_file.name}** — {status}")
            elif "Minor" in status:
                st.warning(
                    f"**{up_file.name}** — {status} | Defects: {', '.join(record['defect_types'])}"
                )
            else:
                st.error(
                    f"**{up_file.name}** — {status} | Defects: {', '.join(record['defect_types'])}"
                )

            col1, col2 = st.columns(2)
            col1.image(img_rgb, caption="Original", use_container_width=True)
            col2.image(record["annotated_rgb"], caption="Detected Defects", use_container_width=True)
            st.divider()

        st.session_state["last_batch"] = batch_records

# --- TAB 2: ANALYTICS & REPORT EXPORT ---
with tab_analytics:
    batch = st.session_state.get("last_batch", [])
    if not batch:
        st.info("Upload and inspect images in the **Inspection View** tab to generate analytics.")
    else:
        total = len(batch)
        failed = sum(1 for r in batch if r["status"] != "PASS")
        defect_rate = (failed / total) * 100.0
        avg_conf = np.mean([r["avg_confidence"] for r in batch if r["defect_count"] > 0] or [0.0])

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Inspected", total)
        k2.metric("Failed Units", failed)
        k3.metric("Defect Rate", f"{defect_rate:.1f}%")
        k4.metric("Avg Confidence", f"{avg_conf:.2f}")

        # Defect Distribution Bar Chart
        all_defects = [d for r in batch for d in r["defect_types"]]
        if all_defects:
            st.subheader("Defect Distribution")
            dist_df = pd.DataFrame.from_dict(
                Counter(all_defects), orient="index", columns=["Count"]
            )
            st.bar_chart(dist_df)

        # Confidence Trend
        log_df = pd.DataFrame(
            [{k: v for k, v in r.items() if k != "annotated_rgb"} for r in batch]
        )
        st.subheader("Confidence Score Trend")
        st.line_chart(log_df.set_index("filename")["avg_confidence"])

        st.subheader("Inspection Log")
        st.dataframe(log_df, use_container_width=True)

        # Downloads: CSV & PDF
        col_csv, col_pdf = st.columns(2)
        col_csv.download_button(
            label="Download CSV Inspection Log",
            data=log_df.to_csv(index=False).encode("utf-8"),
            file_name="qc_inspection_log.csv",
            mime="text/csv",
        )

        pdf_path = generate_pdf_report(batch, output_path="reports/quality_report.pdf")
        col_pdf.download_button(
            label="Download PDF Quality Report",
            data=pdf_path.read_bytes(),
            file_name="quality_assessment_report.pdf",
            mime="application/pdf",
        )