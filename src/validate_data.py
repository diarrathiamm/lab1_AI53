from __future__ import annotations

import json
from pathlib import Path
from PIL import Image

EXPECTED_SPLITS = {"train": 1034, "validation": 133, "test": 128}
EXPECTED_CLASSES = {"angular_leaf_spot", "bean_rust", "healthy"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def validate_dataset(raw_root: Path) -> dict:
    """Validate the raw dataset and return a deterministic quality report.

    Required Core checks:
      1. required splits exist;
      2. exactly the expected classes exist in every split;
      3. expected image counts are present;
      4. every image can be fully decoded by Pillow (`Image.load()` or equivalent);
      5. no split or class is empty.

    _TODO: implement the checks and return a JSON-serializable report.
    The report must not contain timestamps because it is a DVC output.
    """
    report = {
        "status": "PASS",
        "classes": sorted(EXPECTED_CLASSES),
        "splits": {},
        "total_images": 0,
    }

    for split, expected_count in EXPECTED_SPLITS.items():
        split_dir = raw_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Ensemble absent : {split_dir}")

        classes = {p.name for p in split_dir.iterdir() if p.is_dir()}
        if classes != EXPECTED_CLASSES:
            raise RuntimeError(f"Classes incorrectes dans {split} : {sorted(classes)}")

        class_counts = {}
        for class_name in sorted(EXPECTED_CLASSES):
            class_dir = split_dir / class_name
            images = sorted(
                p for p in class_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )

            if not images:
                raise RuntimeError(f"Classe vide : {class_dir}")

            for image_path in images:
                with Image.open(image_path) as image:
                    image.load()

            class_counts[class_name] = len(images)

        count = sum(class_counts.values())
        if count != expected_count:
            raise RuntimeError(
                f"Nombre incorrect dans {split} : {count} au lieu de {expected_count}"
            )

        report["splits"][split] = {
            "images": count,
            "class_counts": class_counts,
        }
        report["total_images"] += count

    return report

# The quality report depends only on the checked dataset content.
def main() -> None:
    report = validate_dataset(Path("data/raw"))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/data_quality.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
