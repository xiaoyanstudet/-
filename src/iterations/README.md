# Iteration Code

The original Chinese filenames were normalized for publication:

| Version | File | Original idea |
|---|---|---|
| v01 | `v01_resolution_normalization.py` | Normalize model coordinates to address resolution mismatch |
| v02 | `v02_remove_low_level_control.py` | Simplify prompt and remove low-level control wording |
| v03 | `v03_cot_specialized_model.py` | Try chain-of-thought style prompt and specialized visual model |
| v04 | `v04_point_metric.py` | Switch evaluation from IoU to center click point |
| v05 | `v05_visual_marker_ocr.py` | Try OCR and visual marker assistance |
| v06 | `v06_center_point_regression.py` | Use center-point coordinate regression |
| v07 | `v07_visual_grid_guidance.py` | Try visual grid guidance |

The final maintained evaluator is `../screen_spot_eval.py`.
