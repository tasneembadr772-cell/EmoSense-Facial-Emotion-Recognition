
from src.data_pipeline import split_dataset

splits = split_dataset()

train_paths, _ = splits["train"]
val_paths, _ = splits["validation"]
test_paths, _ = splits["test"]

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
