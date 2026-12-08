# FaceSense-AI Dataset Report

## Dataset Overview

- Total images: 5350
- Number of classes: 7
- Image format: PNG
- Previously detected corrupted images: 0
- Split: 70% training, 15% validation, 15% testing
- Split method: stratified, random_state=42

## Class Distribution

| Class | Images | Percentage |
|---|---:|---:|
| anger | 890 | 16.64% |
| disgust | 439 | 8.21% |
| fear | 570 | 10.65% |
| happiness | 1406 | 26.28% |
| sadness | 746 | 13.94% |
| surprise | 775 | 14.49% |
| neutrality | 524 | 9.79% |

## Notes

- The selected dataset contains seven classes.
- Contempt is excluded because its folder is not present.
- The dataset is imbalanced: happiness has the most images and disgust has the fewest.
- Splitting paths does not move or copy image files.

## Class Distribution Chart

![Class distribution](class_distribution.png)