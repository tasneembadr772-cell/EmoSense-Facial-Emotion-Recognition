from src.data_pipeline import split_dataset
from src.batches_data_pipeline import create_tf_dataset

splits = split_dataset()

for name in ["train", "validation", "test"]:
    paths, labels = splits[name]

    dataset = create_tf_dataset(
        paths,
        labels,
        batch_size=32,
        shuffle=(name == "train"),
        augment=(name == "train"),
    )

    images, targets = next(iter(dataset))

    print(
        f"{name} | images: {images.shape} "
        f"| labels: {targets.shape}"
    )