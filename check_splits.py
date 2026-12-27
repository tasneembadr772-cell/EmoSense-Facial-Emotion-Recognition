import hashlib
from collections import defaultdict

from src.data_pipeline import split_dataset

import sys

splits = split_dataset(clean="--clean" in sys.argv)

train_paths, _ = splits["train"]
val_paths, _ = splits["validation"]
test_paths, _ = splits["test"]

# 1. Path-level check
train_set = {str(path.resolve()) for path in train_paths}
val_set = {str(path.resolve()) for path in val_paths}
test_set = {str(path.resolve()) for path in test_paths}

print("Train images:", len(train_set))
print("Validation images:", len(val_set))
print("Test images:", len(test_set))

print("Train/Validation overlap:", len(train_set & val_set))
print("Train/Test overlap:", len(train_set & test_set))
print("Validation/Test overlap:", len(val_set & test_set))

assert train_set.isdisjoint(val_set)
assert train_set.isdisjoint(test_set)
assert val_set.isdisjoint(test_set)

print("SUCCESS: No overlapping image paths between splits.")


# 2. Content-level check (exact duplicate images)
def file_hash(path):
    with open(path, "rb") as file:
        return hashlib.md5(file.read()).hexdigest()


hash_to_splits = defaultdict(set)
hash_to_paths = defaultdict(list)

for split_name, (paths, _) in splits.items():
    for path in paths:
        digest = file_hash(path)
        hash_to_splits[digest].add(split_name)
        hash_to_paths[digest].append(path)

cross_split = {
    digest: names
    for digest, names in hash_to_splits.items()
    if len(names) > 1
}
within_split = sum(
    1 for paths in hash_to_paths.values() if len(paths) > 1
)

print("\nExact duplicate images across splits:", len(cross_split))
print("Duplicate groups (any split):", within_split)

for digest in list(cross_split)[:10]:
    print(sorted(cross_split[digest]))
    for path in hash_to_paths[digest]:
        print("   ", path)

if cross_split:
    print("WARNING: identical images appear in different splits.")
else:
    print("SUCCESS: No identical images across splits.")