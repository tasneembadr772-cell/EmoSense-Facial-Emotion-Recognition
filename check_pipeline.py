
from src.data_pipeline import split_dataset, CLASS_NAMES
from src.batches_data_pipeline import create_tf_dataset

splits = split_dataset()

for split_name in ["train", "validation", "test"]:
    paths, labels = splits[split_name]

    print(f"\n{split_name.upper()}")
    print("Number of images:", len(paths))
    print("Number of labels:", len(labels))
    print("Labels valid:", set(labels).issubset(set(range(len(CLASS_NAMES)))))

    dataset = create_tf_dataset(
        paths,
        labels,
        batch_size=32,
        shuffle=(split_name == "train"),
    )

    images, batch_labels = next(iter(dataset))

    print("Image batch shape:", images.shape)
    print("Label batch shape:", batch_labels.shape)
    print("Pixel range:", float(images.numpy().min()),
          float(images.numpy().max()))

print("\nPipeline test completed.")
