# Clean Test Set Comparison

- Original test images: 803
- Clean test images: 717
- Removed from test:
  - also in train/validation: 75
  - conflicting labels: 6
  - duplicate inside test: 5
- Clean = no identical image in train/validation, no conflicting labels, no duplicate inside the test set (exact MD5 match only).

| Model | Acc (full) | Acc (clean) | Macro F1 (full) | Macro F1 (clean) | Weighted F1 (clean) | Loss (clean) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 0.3400 | 0.3236 | 0.2103 | 0.2028 | 0.2421 | 1.6823 |
| Class-Weighted CNN | 0.3288 | 0.3278 | 0.2868 | 0.2911 | 0.3050 | 1.6413 |
| CNN Learning Rate 0.0003 | 0.3474 | 0.3403 | 0.2104 | 0.2123 | 0.2580 | 1.7313 |
| MobileNetV2 | 0.4471 | 0.4393 | 0.3724 | 0.3715 | 0.4054 | 1.4989 |
| ResNet50V2 Class-Weighted | 0.7123 | 0.7001 | 0.6873 | 0.6790 | 0.7002 | 0.8648 |
