# ScreenSpot GUI 定位代码说明文档

## 1. 项目目标

本项目解决的是 ScreenSpot-v2 数据集中的 GUI 元素定位问题。输入为一张屏幕截图和一条自然语言指令，例如 `open the camera`，输出为目标 UI 元素的点击位置。

由于真实 GUI 自动化任务最终执行的是点击操作，因此最终方案不再强制模型回归完整边界框，而是要求模型输出目标元素中心点击点：

```json
{"point": [x, y]}
```

评测主指标为 `Point-in-BBox`：预测点落入真实标注框即判定为成功。

## 2. 文件结构

| 文件 | 作用 |
|---|---|
| `src/screen_spot_eval.py` | 最终评测主程序，负责模型调用、坐标解析、自适应缩放、指标计算和结果保存 |
| `src/visualize_results.py` | 可视化模块，读取 JSONL 结果并生成图表和失败样例叠加图 |
| `tests/test_screen_spot_eval.py` | 单元测试，验证坐标转换、解析逻辑和自适应缩放 |
| `data/convert_annotations.py` | 将原始标注转换为微调用 JSONL 格式 |
| `data/train.jsonl` | 重新生成后的训练数据，标签统一为中心点 JSON |
| `项目诊断与改进说明.md` | 项目诊断和改进路线说明 |
| `最终实验报告.md` | 最终课程设计实验报告 |

## 3. `screen_spot_eval.py` 核心流程

整体流程如下：

```mermaid
flowchart LR
  A["读取 ScreenSpot 标注"] --> B["筛选样本"]
  B --> C["读取图片尺寸"]
  C --> D["调用多模态模型或读取缓存"]
  D --> E["解析 point/bbox 输出"]
  E --> F["自适应坐标缩放"]
  F --> G["Point-in-BBox 判定"]
  G --> H["分组统计与 JSONL 结果输出"]
```

### 3.1 数据读取与格式转换

`load_dataset(path)` 用于读取 ScreenSpot 的 JSON 标注文件。

ScreenSpot 标注框格式为：

```text
[x, y, width, height]
```

而评测时更适合使用：

```text
[x1, y1, x2, y2]
```

因此 `xywh_to_xyxy(box)` 会执行：

```text
x2 = x + width
y2 = y + height
```

`center_of_box(box_xyxy)` 用于计算真实框中心点，主要用于误差距离统计。

### 3.2 模型调用

`build_prompt(instruction, width, height)` 构造提示词，要求模型输出：

```json
{"point": [x, y]}
```

这里明确给出图片原始尺寸，并要求输出原图像素坐标。但是实验发现，多模态模型仍可能返回内部缩放画布坐标，因此后续需要自适应校准。

`call_model(image_path, instruction, model, base_url)` 负责调用 OpenAI 兼容接口。API Key 从环境变量读取：

```bash
export DASHSCOPE_API_KEY="你的 API Key"
```

`encode_image_for_api(image_path, max_bytes)` 负责在发送图片前处理文件体积。数据集中存在少量超大 PNG，直接上传会触发接口错误：

```text
Multimodal file size is too large
```

因此该函数会先检查图片大小：

1. 如果图片体积小于阈值，保持原格式编码上传。
2. 如果图片体积超过阈值，将图片在内存中重编码为 JPEG。
3. 重编码只压缩文件体积，不改变图片宽高，因此不影响坐标映射。

这一模块保证全量 501 条样本评测不会被个别超大图片中断。

### 3.3 缓存机制

`load_cache(cache_path)` 和 `append_cache(cache_path, key, response)` 用于缓存模型原始响应。

缓存的作用：

1. 避免重复消耗 API 额度。
2. 便于在不重新调用模型的情况下测试不同坐标校准策略。
3. 保留原始输出，方便报告中做失败案例分析。

缓存键由 `cache_key(model, image_path, instruction)` 生成，包含模型名、图片路径、任务指令和 prompt 版本。

### 3.4 模型输出解析

`parse_prediction(text, width, height, coord_mode, bbox_format)` 是核心解析函数。

解析优先级：

1. 尝试解析合法 JSON。
2. 优先读取 `point` 字段。
3. 如果没有 `point`，尝试读取 `bbox` 或 `box`。
4. 如果 JSON 不规范，使用正则表达式抽取数字。

这样可以兼容以下输出：

```json
{"point": [524, 374]}
```

```json
{"bbox": [223, 78, 824, 671]}
```

```text
目标坐标为 [524, 374]
```

### 3.5 自适应坐标缩放

`estimate_auto_scale(values, width, height)` 用于估计模型输出坐标到原图像素坐标的缩放因子。

实验发现，模型虽然被要求输出原图像素坐标，但实际常返回内部视觉画布坐标：

| 图像类型 | 原图尺寸示例 | 模型内部坐标特点 |
|---|---:|---|
| 横屏 Retina 截图 | `2360x1640` | 短边约 `820`，缩放因子约 `2.0` |
| 竖屏手机截图 | `1170x2532` | 长边约 `1490`，缩放因子约 `1.7` |
| 其他竖屏截图 | `1080x2400`、`1280x2774` | 按长边比例自适应估计 |

该函数不是按某一种分辨率写死规则，而是根据原图尺寸和模型输出范围估计比例：

```text
竖屏：scale = 原图高度 / 1490
横屏：scale = 原图高度 / 820
```

如果模型输出范围不符合内部画布假设，则保持 `scale = 1.0`，避免误缩放已经正确的像素坐标。

### 3.6 评测指标

`point_in_box(point, box_xyxy)` 是主指标：

```text
x1 <= point_x <= x2 且 y1 <= point_y <= y2
```

命中即认为 GUI 点击成功。

`iou(box_a, box_b)` 是辅助指标，仅当模型输出 bbox 时有意义。当前最终方案输出的是 point，因此 IoU@0.5 在结果中通常为 0，不作为最终性能指标。

### 3.7 结果输出

每个样本会写入一行 JSONL，字段包括：

| 字段 | 含义 |
|---|---|
| `img_filename` | 图片文件名 |
| `instruction` | 任务指令 |
| `data_type` | 目标类型，`text` 或 `icon` |
| `image_size` | 原图分辨率 |
| `gt_bbox_xyxy` | 真实框 |
| `raw_response` | 模型原始输出 |
| `pred_point` | 校准后的预测点击点 |
| `point_hit` | 是否命中 |
| `distance_to_gt_center` | 预测点到真实中心的距离 |

## 4. `visualize_results.py` 可视化模块

该脚本读取评测结果，不调用模型 API。

运行命令：

```bash
python -m src.visualize_results \
  --results results/jsonl/screenspot_eval_results_full501.jsonl \
  --out-dir results/figures
```

生成内容：

| 输出文件 | 用途 |
|---|---|
| `results/figures/accuracy_by_type.png` | text/icon 两类目标准确率对比 |
| `results/figures/accuracy_by_resolution.png` | 不同分辨率下准确率对比 |
| `results/figures/cumulative_accuracy.png` | 随样本数量增加的累计准确率变化 |
| `results/figures/distance_histogram.png` | 预测点到真实中心的误差距离分布 |
| `results/figures/scale_correction_scatter.png` | 原始坐标与校正坐标关系 |
| `results/figures/case_overlays/*.png` | 失败样例可视化，绿色为真实框，红点为预测点 |
| `results/summary.json` | 汇总统计数据 |

## 5. `json改写.py` 训练数据转换

旧版本的问题是：system prompt 要求输出中心点，但 assistant 标签输出的是 bbox，导致训练目标不一致。

修正后，assistant 内容统一为：

```json
{"point": [center_x, center_y]}
```

这使得微调目标与最终评测目标一致。

## 6. 复现实验

快速抽样调试：

```bash
python -m src.screen_spot_eval --limit 100
```

运行全量 501 条样本：

```bash
python -m src.screen_spot_eval --limit 501 \
  --results results/jsonl/screenspot_eval_results_full501.jsonl
```

评测过程中默认会显示进度条，包含当前样本序号、实时命中率和最近一条样本状态。如果只希望打印普通日志，可以增加：

```bash
--no-progress
```

生成可视化图：

```bash
python -m src.visualize_results
```

运行测试：

```bash
pytest -q
```
