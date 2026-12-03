# DINOv2 CNN spatial skip: CASIA results

Architecture: skip; skip stages: 1; last blocks: 4.

Checkpoint epoch: 31. Validation-selected threshold: 0.15.

| Condition | Type | Images | Pixel F1 | IoU | AUROC |
| --- | --- | ---: | ---: | ---: | ---: |
| clean | all | 583 | 0.3984 | 0.3313 | 0.8154 |
| clean | Copy-Move | 481 | 0.3589 | 0.2933 | 0.8089 |
| clean | Splicing | 102 | 0.5844 | 0.5103 | 0.8461 |

All metrics are per-image means over valid pixels. AUROC excludes single-class GT images.
Report type-level results alongside the overall mean; actual counts are shown above.
JPEG conditions re-encode already resized/padded RGB at 280x280; they do not test original-resolution compression.
No authentic images or object removal cases are present. No U-Net comparison was performed.
