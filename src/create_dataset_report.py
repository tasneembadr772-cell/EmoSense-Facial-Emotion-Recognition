
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt

from data_pipeline import CLASS_NAMES, collect_image_paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

paths, labels = collect_image_paths()
counts = Counter(labels.tolist())

class_counts = {
    name: counts[index]
    for index, name in enumerate(CLASS_NAMES)
}
total = len(paths)

plt.figure(figsize=(10, 6))
bars = plt.bar(class_counts.keys(), class_counts.values())
plt.title("FaceSense-AI: Dataset Class Distribution")
plt.xlabel("Emotion Class")
plt.ylabel("Number of Images")
plt.xticks(rotation=25, ha="right")

for bar, count in zip(bars, class_counts.values()):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        str(count),
        ha="center",
        va="bottom",
    )

plt.tight_layout()
chart_path = REPORTS_DIR / "class_distribution.png"
plt.savefig(chart_path, dpi=200, bbox_inches="tight")
plt.close()

lines = [
    "# FaceSense-AI Dataset Report",
    "",
    "## Dataset Overview",
    "",
    f"- Total images: {total}",
    f"- Number of classes: {len(CLASS_NAMES)}",
    "- Image format: PNG",
    "- Previously detected corrupted images: 0",
    "- Split: 70% training, 15% validation, 15% testing",
    "- Split method: stratified, random_state=42",
    "",
    "## Class Distribution",
    "",
    "| Class | Images | Percentage |",
    "|---|---:|---:|",
]

for name, count in class_counts.items():
    lines.append(
        f"| {name} | {count} | {count / total * 100:.2f}% |"
    )

lines += [
    "",
    "## Notes",
    "",
    "- The selected dataset contains seven classes.",
    "- Contempt is excluded because its folder is not present.",
    "- The dataset is imbalanced: happiness has the most images "
    "and disgust has the fewest.",
    "- Splitting paths does not move or copy image files.",
    "",
    "## Class Distribution Chart",
    "",
    "![Class distribution](class_distribution.png)",
]

report_path = REPORTS_DIR / "dataset_report.md"
report_path.write_text("\n".join(lines), encoding="utf-8")

print("Dataset report created:", report_path)
print("Chart created:", chart_path)
print("Total images:", total)

for name, count in class_counts.items():
    print(f"{name}: {count} ({count / total * 100:.2f}%)")
