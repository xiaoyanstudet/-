# ScreenSpot GUI 定位项目诊断与改进说明

## 结论

当前准确率长期停在 30% 左右，不是单一 prompt 写得不够好，而是方法、评测和训练数据格式同时存在问题。

最主要的问题有三个：

1. `ScreenSpot-v2` 的标注框是 `[x, y, width, height]`，旧代码经常把模型输出当成 `[x1, y1, x2, y2]` 使用，容易造成坐标含义错位。
2. 这个任务本质是 GUI 点击定位，主指标应该是 `Point-in-BBox`，即预测点击点是否落入真实框。IoU 适合目标检测框回归，但对 GUI 点击任务过于苛刻。
3. `ScreenSpot-v2/json改写.py` 旧版本要求模型输出中心点，但 assistant 训练答案实际写的是 bbox，训练目标和监督标签不一致，会直接拉低微调效果。

## 对旧路线的判断

纯 prompt 路线可以作为 baseline，但很难稳定突破。原因是多模态大模型对 UI 元素的语义判断通常可以做对，但精确坐标回归不稳定，尤其在高分辨率手机截图上更明显。

网格叠加路线不建议作为主路线。密集网格会遮挡图标、文字和小控件，模型可能读到网格数字而不是 UI 内容，实际会增加误判。

OCR/Set-of-Mark 路线只能作为辅助路线。OCR 对文字目标有效，但 `screenspot_mobile_v2.json` 中有 211 个 icon 样本，OCR 无法可靠覆盖图标目标，所以它天然不能解决全量任务。

## 建议最终路线

采用“中心点点击定位 + 稳定评测”的路线：

1. 模型只输出目标元素中心点：`{"point":[x,y]}`。
2. 坐标默认使用原图绝对像素坐标，避免 0-1000 归一化和物理像素之间反复转换。
3. 主指标使用 `Point-in-BBox accuracy`。
4. API 调用前自动压缩超大 PNG，避免多模态接口因文件体积过大拒绝请求。
5. 辅助保留 `IoU@0.5`，但只在模型返回 bbox 时参考。
6. 按 `data_type=text/icon` 和 `data_source=ios/android/shop` 分组统计，报告里能说明模型在哪类任务上更弱。

## 全量评测新增问题：超大图片上传失败

当评测从 100 条扩展到 501 条时，部分 PNG 图片超过 10MB，导致百炼接口报错：

```text
Multimodal file size is too large
```

这个问题不是模型定位错误，而是接口输入约束。已在 `screen_spot_eval.py` 中加入 `encode_image_for_api`：当图片超过阈值时，在内存中转为 JPEG 后再上传。该操作不改变图片宽高，因此预测点仍然映射到原始像素坐标。

## 已新增文件

- `screen_spot_eval.py`：稳定评测入口，支持 API 调用、缓存、结果 JSONL 输出、分组统计、坐标解析。
- `test_screen_spot_eval.py`：本地解析与指标测试，不调用云端 API。
- `results/mock_eval_results.jsonl`：本地 mock 验证输出，用真实中心点模拟模型输出，用于确认评测逻辑正确。

## 已修正文件

- `data/convert_annotations.py`：训练数据从错误的 bbox 输出改为中心点 JSON 输出。
- `data/train.jsonl`：已重新生成，assistant 输出形如 `{"point": [524, 374]}`。

## 运行方式

先设置 API Key：

```bash
export DASHSCOPE_API_KEY="你的阿里云百炼API Key"
```

推荐先跑 20 条确认流程：

```bash
python -m src.screen_spot_eval --limit 20
```

脚本默认使用 `--coord-mode auto`。它不是按某一个固定分辨率写死规则，而是估计多模态模型的内部视觉画布：竖屏手机截图通常会被模型缩放到长边约 1490 像素，横屏截图通常会被缩放到短边约 820 像素。脚本根据原图尺寸和模型输出范围估计缩放因子，再映射回原图物理像素。

随机抽样 100 条用于报告：

```bash
python -m src.screen_spot_eval --sample 100 --seed 2026
```

分别测试文字和图标：

```bash
python -m src.screen_spot_eval --sample 100 --data-type text
python -m src.screen_spot_eval --sample 100 --data-type icon
```

如果模型输出的是 0-1000 归一化坐标，增加：

```bash
--coord-mode norm1000
```

如果模型输出的是手机逻辑坐标，而截图是 2x Retina 物理像素，增加：

```bash
--coord-mode logical2
```

如果模型输出的是 bbox 且格式为 `[x, y, width, height]`，增加：

```bash
--bbox-format xywh
```

## 报告建议写法

报告中不要把 30% 简单归因于 prompt。更准确的表述是：

本项目早期直接使用多模态大模型生成目标边界框，并用 IoU 作为评价指标，但实验发现模型在 GUI 场景中更擅长判断目标语义位置，不擅长精确回归完整边界框。因此后续将任务重新建模为 GUI 点击点预测，使用 Point-in-BBox 作为主指标。同时修正了 ScreenSpot 标注格式 `[x,y,w,h]` 与预测格式 `[x1,y1,x2,y2]` 混用的问题，并将训练数据统一为中心点 JSON 格式，提高了评测流程的一致性和可解释性。
