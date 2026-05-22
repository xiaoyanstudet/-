# ScreenSpot GUI Grounding Evaluation

本项目是“视频处理与分析”课程大作业，研究多模态大模型在 ScreenSpot-v2 GUI 元素定位任务中的表现。输入为屏幕截图和自然语言指令，输出为目标 UI 元素点击点。最终方案将任务从边界框回归改为中心点击点预测，并使用 Point-in-BBox 作为主指标。

## Final Result

在 `screenspot_mobile_v2.json` 全量 501 条样本上：

| Metric | Value |
|---|---:|
| Total samples | 501 |
| Hits | 461 |
| Misses | 40 |
| Point-in-BBox accuracy | 92.02% |
| Text target accuracy | 95.86% |
| Icon target accuracy | 86.73% |

核心改进包括：

- 使用 `{"point": [x, y]}` 作为模型输出，避免 bbox 格式混用。
- 使用 Point-in-BBox 评价点击是否成功，更符合 GUI 自动化实际动作。
- 加入自适应坐标校准，将模型内部缩放坐标映射回原图像素坐标。
- API 调用前自动压缩超大 PNG，避免多模态接口因文件体积过大拒绝请求。

## Repository Layout

```text
src/
  screen_spot_eval.py              # final evaluator
  visualize_results.py             # result visualization
  main_eval_baseline.py            # early bbox baseline
  api_client_config.py             # API client helper
  iterations/                      # normalized historical versions
tests/
  test_screen_spot_eval.py         # local tests
data/
  annotations/                     # lightweight ScreenSpot-v2 annotations
  train.jsonl                      # generated center-point training data
results/
  jsonl/                           # raw experiment outputs
  figures/                         # final charts and failure overlays
docs/
  final_report.md / final_report.pdf
  code_guide.md
  project_diagnosis.md
presentation/
  video_processing_report.pptx
  assets/
models/
  README.md                        # notes about weights
```

Large dataset screenshots, caches, `.pyc` files, database files, API keys, and courseware PDFs are intentionally excluded.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export DASHSCOPE_API_KEY="your-api-key"
```

Place ScreenSpot-v2 images at `data/screenspotv2_image/`, or pass the image folder explicitly with `--images-dir`.

## Run Evaluation

```bash
python -m src.screen_spot_eval \
  --annotation data/annotations/screenspot_mobile_v2.json \
  --images-dir data/screenspotv2_image \
  --limit 501 \
  --results results/jsonl/screenspot_eval_results_full501.jsonl
```

Generate figures:

```bash
python -m src.visualize_results \
  --results results/jsonl/screenspot_eval_results_full501.jsonl \
  --images-dir data/screenspotv2_image \
  --out-dir results/figures
```

Run tests:

```bash
pytest -q
```

## Notes

No local model weights were found in the original coursework folder. The project depends on API-based multimodal model calls, while cached JSONL outputs and final figures are included for review and reproduction.
