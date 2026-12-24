import hashlib
from collections import defaultdict

from src.data_pipeline import CLASS_NAMES, split_dataset


def file_hash(path):
    with open(path, "rb") as file:
        return hashlib.md5(file.read()).hexdigest()


splits = split_dataset()

groups = defaultdict(list)  # hash -> [(split, label, path)]
for split_name, (paths, labels) in splits.items():
    for path, label in zip(paths, labels):
        groups[file_hash(path)].append((split_name, int(label), path))

total_files = sum(len(v) for v in groups.values())
dup_groups = {h: v for h, v in groups.items() if len(v) > 1}
extra_copies = sum(len(v) - 1 for v in dup_groups.values())
conflicts = {
    h: v for h, v in dup_groups.items()
    if len({item[1] for item in v}) > 1
}


def count_leaks(target, source):
    return sum(
        1
        for v in groups.values()
        if any(i[0] == source for i in v)
        for i in v
        if i[0] == target
    )


print("Total files:", total_files)
print("Unique images:", len(groups))
print("Duplicate groups:", len(dup_groups))
print("Extra copies (removable):", extra_copies)
print("Groups with CONFLICTING labels:", len(conflicts))
print("Test images that also exist in train:", count_leaks("test", "train"))
print("Validation images that also exist in train:", count_leaks("validation", "train"))

print("\nExamples of conflicting labels:")
for items in list(conflicts.values())[:5]:
    print({CLASS_NAMES[item[1]] for item in items})