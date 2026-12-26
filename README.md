# App link 
https://image-recognition-for-quality-control-pvpnsba9n598vmm2ycbhgv.streamlit.app/

# Image-Recognition-for-quality-control
An AI-powered quality control system using a fine-tuned YOLOv8s model on the NEU Surface Defect Database to detect and localize 6 types of steel surface defects in real time. Built with Python, SQLite, and Streamlit, it automates PASS/FAIL decisions, logs inspections, and generates downloadable CSV and PDF quality reports.
# Automated Image Recognition for Quality Control (NEU Surface Defects)

## Overview
An end-to-end AI quality control system that detects and localizes 6 types of hot-rolled steel surface defects (*crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches*) using **YOLOv8s**, paired with a **Streamlit** inspection dashboard, SQLite logging, and automated **PDF/CSV** quality reporting.

## Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare dataset (Pascal VOC XML -> YOLO format)
python src/prepare_data.py

# 3. Train & evaluate YOLOv8s
python src/train.py

# 4. Launch the QC Dashboard
streamlit run app.py
```



# Dataset link 
https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database?resource=download
After download place it in the data folder

