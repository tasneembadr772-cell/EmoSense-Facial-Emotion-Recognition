
import numpy as np

from src.data_pipeline import split_dataset
from src.batches_data_pipeline import create_tf_dataset

splits = split_dataset()

train_paths, train_labels = splits["train"]

train_dataset = create_tf_dataset(
    train_paths,
    train_labels,
    batch_size=4,
    shuffle=True,
    augment=True,
)

images, labels = next(iter(train_dataset))

print("Augmentation test passed!")
print("Images shape:", images.shape)
print("Labels shape:", labels.shape)
print("Pixel range:", float(np.min(images)), float(np.max(images)))
print("Labels:", labels.numpy())
