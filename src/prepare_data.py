import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

# 1. Configuration
RAW_DIR = Path("data/NEU-DET")
OUT_DIR = Path("data/neu_yolo")

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}

SPLITS = {
    "train": "train",
    "validation": "val",  # YOLO convention
}


def convert_bbox(size: tuple[int, int], box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Convert Pascal VOC (xmin, ymin, xmax, ymax) to normalized YOLO (x_c, y_c, w, h)."""
    img_w, img_h = size
    xmin, ymin, xmax, ymax = box

    x_center = ((xmin + xmax) / 2.0) / img_w
    y_center = ((ymin + ymax) / 2.0) / img_h
    width = (xmax - xmin) / img_w
    height = (ymax - ymin) / img_h

    # Clamp to [0, 1] to guard against minor annotation rounding issues
    return (
        max(0.0, min(1.0, x_center)),
        max(0.0, min(1.0, y_center)),
        max(0.0, min(1.0, width)),
        max(0.0, min(1.0, height)),
    )


def parse_xml(xml_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parse a Pascal VOC XML file and return YOLO-formatted label tuples."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size_node = root.find("size")
    img_w = int(size_node.find("width").text)
    img_h = int(size_node.find("height").text)

    labels = []
    for obj in root.findall("object"):
        cls_name = obj.find("name").text.strip()
        if cls_name not in CLASS_TO_ID:
            continue

        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        xc, yc, w, h = convert_bbox((img_w, img_h), (xmin, ymin, xmax, ymax))
        labels.append((CLASS_TO_ID[cls_name], xc, yc, w, h))

    return labels


def prepare_dataset() -> None:
    image_counts = Counter()
    box_counts = Counter()

    for raw_split, yolo_split in SPLITS.items():
        img_out = OUT_DIR / "images" / yolo_split
        lbl_out = OUT_DIR / "labels" / yolo_split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        raw_img_dir = RAW_DIR / raw_split / "images"
        raw_ann_dir = RAW_DIR / raw_split / "annotations"

        # rglob handles both flat folders and class-nested subfolders
        image_files = sorted(raw_img_dir.rglob("*.jpg"))
        if not image_files:
            raise FileNotFoundError(f"No .jpg images found in {raw_img_dir.resolve()}")

        for img_path in image_files:
            xml_path = raw_ann_dir / f"{img_path.stem}.xml"
            if not xml_path.exists():
                print(f"[WARN] Missing XML for {img_path.name}, skipping.")
                continue

            labels = parse_xml(xml_path)
            if not labels:
                print(f"[WARN] No valid objects in {xml_path.name}, skipping.")
                continue

            # Copy image to YOLO directory
            shutil.copy2(img_path, img_out / img_path.name)

            # Write YOLO .txt label file
            txt_path = lbl_out / f"{img_path.stem}.txt"
            with txt_path.open("w", encoding="utf-8") as f:
                for cls_id, xc, yc, w, h in labels:
                    f.write(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
                    box_counts[CLASSES[cls_id]] += 1

            # Track per-class image count using the primary class in the image
            primary_class = CLASSES[labels[0][0]]
            image_counts[(yolo_split, primary_class)] += 1

    # 2. Print Class Balance Report
    print("\n=== Class Balance Report ===")
    print(f"{'Class':<18} {'Train Imgs':>10} {'Val Imgs':>10} {'Total Imgs':>12} {'Total Boxes':>12}")
    print("-" * 66)
    for cls in CLASSES:
        tr = image_counts[("train", cls)]
        va = image_counts[("val", cls)]
        print(f"{cls:<18} {tr:>10} {va:>10} {tr + va:>12} {box_counts[cls]:>12}")

    # 3. Generate data.yaml
    yaml_path = OUT_DIR / "data.yaml"
    yaml_content = (
        f"path: {OUT_DIR.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(CLASSES)}\n"
        f"names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES))
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"\nSaved YOLO config to: {yaml_path.resolve()}")


if __name__ == "__main__":
    prepare_dataset()