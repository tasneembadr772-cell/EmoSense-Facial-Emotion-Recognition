import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from src.data_pipeline import CLASS_NAMES, collect_image_paths

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "reports" / "excluded_images.csv"


def file_hash(path):
    with open(path, "rb") as file:
        return hashlib.md5(file.read()).hexdigest()


def main():
    paths, labels = collect_image_paths()

    groups = defaultdict(list)
    for path, label in zip(paths, labels):
        groups[file_hash(path)].append((path, int(label)))

    excluded = []
    kept_labels = []

    for items in groups.values():
        items.sort(key=lambda item: str(item[0]))

        if len({label for _, label in items}) > 1:
            # Same image under different labels: drop every copy.
            excluded.extend((p, "conflicting_labels") for p, _ in items)
        else:
            # Keep the first copy only.
            kept_labels.append(items[0][1])
            excluded.extend((p, "duplicate_copy") for p, _ in items[1:])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    lines = ["path,reason"]
    for path, reason in sorted(excluded, key=lambda item: str(item[0])):
        lines.append(f"{path.relative_to(ROOT).as_posix()},{reason}")
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    reasons = Counter(reason for _, reason in excluded)
    counts = Counter(kept_labels)

    print("Total files:", len(paths))
    print("Kept images:", len(kept_labels))
    print("Excluded files:", len(excluded))
    for reason, count in reasons.items():
        print(f"  {reason}: {count}")
    print("\nClass counts after cleaning:")
    for index, name in enumerate(CLASS_NAMES):
        print(f"  {name}: {counts.get(index, 0)}")
    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()