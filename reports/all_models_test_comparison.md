# Four-Model Test Set Comparison

- Test images: 803
- Classes: anger, disgust, fear, happiness, sadness, surprise, neutrality
- All models evaluated on the same deterministic test split.

| Model | Loss | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Baseline CNN | 1.7216 | 0.3400 | 0.2103 | 0.2605 |
| Class-Weighted CNN | 1.6800 | 0.3288 | 0.2868 | 0.3075 |
| CNN Learning Rate 0.0003 | 1.7598 | 0.3474 | 0.2104 | 0.2671 |
| MobileNetV2 | 1.4803 | 0.4471 | 0.3724 | 0.4118 |
