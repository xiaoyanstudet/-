#!/usr/bin/env python3
"""ScreenSpot GUI 定位任务评测脚本。

本脚本用于评测多模态大模型在 ScreenSpot 数据集上的 GUI 元素定位能力。
由于真实应用场景是“点击目标控件”，因此主指标采用 Point-in-BBox：
只要预测点击点落入真实标注框，就认为本次 GUI 操作成功。
当模型返回 bbox 时，脚本也会额外计算 IoU@0.5 作为辅助指标。
"""

from __future__ import annotations
import argparse
import base64
import hashlib
import json
import math
import os
import random
import re
import sys
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

# 默认路径配置：数据集、图片目录、API 响应缓存、评测结果输出。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "annotations" / "screenspot_mobile_v2.json"
DEFAULT_IMAGES = PROJECT_ROOT / "data" / "screenspotv2_image"
DEFAULT_CACHE = PROJECT_ROOT / ".cache" / "screenspot_responses.jsonl"
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "jsonl" / "screenspot_eval_results.jsonl"

PROMPT_VERSION = "point_pixel_v1"


@dataclass
class Prediction:
    """统一后的模型预测结果。

    point: 预测点击点，格式为 [x, y]。
    box: 预测框，格式为 [x1, y1, x2, y2]；若模型只返回点，则为 None。
    raw_numbers: 从模型输出中解析并缩放后的数值。
    raw_text: 模型原始输出文本，用于排错和报告分析。
    parse_error: 解析失败原因。
    """

    point: list[float] | None
    box: list[float] | None
    raw_numbers: list[float]
    raw_text: str
    parse_error: str | None = None


def encode_image(image_path: Path) -> str:
    """把本地图片编码为 base64，供 OpenAI 兼容接口上传。"""
    with image_path.open("rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def encode_image_for_api(image_path: Path, max_bytes: int = 4_000_000) -> tuple[str, str]:
    """为多模态 API 准备图片，并在必要时压缩超大 PNG。

    部分 ScreenSpot 截图虽然分辨率不高，但 PNG 文件体积超过接口限制。
    这里只做 JPEG 重编码压缩，不改变图片宽高，因此后续坐标仍对应原图像素。
    """
    raw = image_path.read_bytes()
    suffix = image_path.suffix.lower()
    if len(raw) <= max_bytes and suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }[suffix]
        return base64.b64encode(raw).decode("utf-8"), mime

    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        for quality in (90, 85, 80, 70, 60):
            buffer = BytesIO()
            rgb.save(buffer, format="JPEG", quality=quality, optimize=True)
            data = buffer.getvalue()
            if len(data) <= max_bytes:
                return base64.b64encode(data).decode("utf-8"), "image/jpeg"

        # 极端情况下继续返回最低质量 JPEG，避免原始超大 PNG 直接被接口拒绝。
        return base64.b64encode(data).decode("utf-8"), "image/jpeg"


def xywh_to_xyxy(box: Iterable[float]) -> list[float]:
    """将 ScreenSpot 标注框 [x, y, w, h] 转成 [x1, y1, x2, y2]。"""
    x, y, w, h = [float(v) for v in box]
    return [x, y, x + w, y + h]


def center_of_box(box_xyxy: Iterable[float]) -> list[float]:
    """计算边界框中心点，作为理想点击点。"""
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    return [(x1 + x2) / 2.0, (y1 + y2) / 2.0]


def point_in_box(point: Iterable[float] | None, box_xyxy: Iterable[float]) -> bool:
    """判断预测点击点是否落入真实框，这是本项目的核心评价指标。"""
    if point is None:
        return False
    px, py = [float(v) for v in point]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    return x1 <= px <= x2 and y1 <= py <= y2


def iou(box_a: Iterable[float] | None, box_b: Iterable[float]) -> float:
    """计算两个 bbox 的 IoU；仅在模型返回 bbox 时有实际意义。"""
    if box_a is None:
        return 0.0
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def clamp_point(point: Iterable[float], width: int, height: int) -> list[float]:
    """将预测点裁剪到图像范围内，防止越界坐标影响评测。"""
    x, y = [float(v) for v in point]
    return [min(max(x, 0.0), float(width - 1)), min(max(y, 0.0), float(height - 1))]


def clamp_box(box: Iterable[float], width: int, height: int) -> list[float]:
    """将预测框裁剪到图像范围内。"""
    x1, y1, x2, y2 = [float(v) for v in box]
    return [
        min(max(x1, 0.0), float(width - 1)),
        min(max(y1, 0.0), float(height - 1)),
        min(max(x2, 0.0), float(width - 1)),
        min(max(y2, 0.0), float(height - 1)),
    ]


def load_cache(cache_path: Path) -> dict[str, str]:
    """读取 API 响应缓存，避免重复评测时反复消耗模型调用额度。"""
    cache: dict[str, str] = {}
    if not cache_path.exists():
        return cache
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            cache[item["key"]] = item["response"]
    return cache


def append_cache(cache_path: Path, key: str, response: str) -> None:
    """把新的 API 响应追加写入缓存文件。"""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "response": response}, ensure_ascii=False) + "\n")


def cache_key(model: str, image_path: Path, instruction: str) -> str:
    """根据模型名、图片路径和指令生成稳定缓存键。"""
    digest = hashlib.sha256()
    digest.update(PROMPT_VERSION.encode("utf-8"))
    digest.update(model.encode("utf-8"))
    digest.update(str(image_path.resolve()).encode("utf-8"))
    digest.update(instruction.encode("utf-8"))
    return digest.hexdigest()


def extract_json_object(text: str) -> Any | None:
    """从模型输出中提取 JSON 对象，兼容 Markdown 代码块等不规范输出。"""
    cleaned = text.strip().replace("```json", "").replace("```", "").strip()
    if not cleaned:
        return None
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for match in re.finditer(r"\{.*?\}", cleaned, flags=re.DOTALL):
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
    return None


def extract_numbers(text: str) -> list[float]:
    """兜底解析：当 JSON 解析失败时，直接抽取文本中的数字。"""
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", text)]


def estimate_auto_scale(values: list[float], width: int, height: int) -> float:
    """估计“模型内部坐标”到“原图像素坐标”的缩放因子。

    多模态模型会在内部缩放截图，并可能返回内部画布坐标，而不是原图物理像素。
    本函数不针对某个固定分辨率写死规则，而是根据常见模型视觉画布估计比例：

    - 竖屏手机截图：模型内部长边常接近 1490 像素。
    - 横屏手机截图：模型内部短边常接近 820 像素。

    如果模型输出范围不符合估计出的内部画布，就返回 1.0，表示坐标已经是原图像素。
    """
    if not values:
        return 1.0

    xs = values[0::2]
    ys = values[1::2]
    if not xs or not ys:
        return 1.0

    if height >= width and height > 1700:
        scale = height / 1490.0
    elif width > height and height > 820:
        scale = height / 820.0
    else:
        return 1.0

    if scale <= 1.05:
        return 1.0

    model_width = width / scale
    model_height = height / scale
    tolerance = 40.0
    if max(xs) <= model_width + tolerance and max(ys) <= model_height + tolerance:
        return scale
    return 1.0


def scale_values(values: list[float], width: int, height: int, coord_mode: str, raw_text: str) -> list[float]:
    """根据坐标模式把模型输出统一转换为原图像素坐标。"""
    if coord_mode == "pixel":
        return values
    if coord_mode == "logical2":
        return [v * 2.0 for v in values]
    if coord_mode == "norm01":
        return [values[i] * (width if i % 2 == 0 else height) for i in range(len(values))]
    if coord_mode == "norm1000":
        return [values[i] * (width if i % 2 == 0 else height) / 1000.0 for i in range(len(values))]

    lowered = raw_text.lower()
    if "0-1000" in lowered or "1000" in lowered or "normalized" in lowered or "归一化" in lowered:
        if values and max(abs(v) for v in values) <= 1000:
            return [values[i] * (width if i % 2 == 0 else height) / 1000.0 for i in range(len(values))]
    if values and max(abs(v) for v in values) <= 1.0:
        return [values[i] * (width if i % 2 == 0 else height) for i in range(len(values))]

    scale = estimate_auto_scale(values, width, height)
    return [v * scale for v in values]


def box_from_values(values: list[float], bbox_format: str, raw_text: str) -> list[float]:
    """将四个数字解释成 bbox，兼容 xyxy 和 xywh 两种常见格式。"""
    if len(values) < 4:
        raise ValueError("box needs four numbers")
    x1, y1, a, b = values[:4]
    if bbox_format == "xywh":
        return [x1, y1, x1 + a, y1 + b]
    if bbox_format == "xyxy":
        return [x1, y1, a, b]

    lowered = raw_text.lower()
    if "width" in lowered or "height" in lowered or "xywh" in lowered or "[x, y, w, h]" in lowered:
        return [x1, y1, x1 + a, y1 + b]
    if a < x1 or b < y1:
        return [x1, y1, x1 + a, y1 + b]
    return [x1, y1, a, b]


def parse_prediction(text: str, width: int, height: int, coord_mode: str, bbox_format: str) -> Prediction:
    """解析模型输出，并返回统一的 Prediction 对象。

    优先解析 JSON 中的 point；如果没有 point，则尝试解析 bbox/box；
    如果 JSON 不规范，则兜底抽取文本数字。
    """
    obj = extract_json_object(text)
    try:
        if isinstance(obj, dict):
            if isinstance(obj.get("point"), list) and len(obj["point"]) >= 2:
                values = scale_values([float(obj["point"][0]), float(obj["point"][1])], width, height, coord_mode, text)
                return Prediction(point=clamp_point(values[:2], width, height), box=None, raw_numbers=values[:2], raw_text=text)
            if isinstance(obj.get("bbox"), list) and len(obj["bbox"]) >= 4:
                values = scale_values([float(v) for v in obj["bbox"][:4]], width, height, coord_mode, text)
                box = clamp_box(box_from_values(values, bbox_format, text), width, height)
                return Prediction(point=center_of_box(box), box=box, raw_numbers=values[:4], raw_text=text)
            if isinstance(obj.get("box"), list) and len(obj["box"]) >= 4:
                values = scale_values([float(v) for v in obj["box"][:4]], width, height, coord_mode, text)
                box = clamp_box(box_from_values(values, bbox_format, text), width, height)
                return Prediction(point=center_of_box(box), box=box, raw_numbers=values[:4], raw_text=text)

        numbers = extract_numbers(text)
        if len(numbers) >= 4:
            values = scale_values(numbers[:4], width, height, coord_mode, text)
            box = clamp_box(box_from_values(values, bbox_format, text), width, height)
            return Prediction(point=center_of_box(box), box=box, raw_numbers=values[:4], raw_text=text)
        if len(numbers) >= 2:
            values = scale_values(numbers[:2], width, height, coord_mode, text)
            return Prediction(point=clamp_point(values[:2], width, height), box=None, raw_numbers=values[:2], raw_text=text)
    except Exception as exc:
        return Prediction(point=None, box=None, raw_numbers=[], raw_text=text, parse_error=str(exc))

    return Prediction(point=None, box=None, raw_numbers=[], raw_text=text, parse_error="no point or box found")


def build_prompt(instruction: str, width: int, height: int) -> list[dict[str, Any]]:
    """构造模型提示词，要求只输出目标元素中心点击点 JSON。"""
    system_prompt = (
        "You are a GUI grounding evaluator. Locate the UI element requested by the user. "
        "Return only valid JSON, without markdown. Use absolute pixel coordinates in the "
        f"original image. The image size is width={width}, height={height}. "
        "The click point must be the center of the target element. "
        'Output format: {"point":[x,y]}.'
    )
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Task instruction: {instruction}"},
                {"type": "image_url", "image_url": None},
            ],
        },
    ]


def call_model(image_path: Path, instruction: str, model: str, base_url: str | None) -> str:
    """调用 OpenAI 兼容接口获取模型预测结果。"""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("The openai package is required for API evaluation. Install it first.") from exc

    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set DASHSCOPE_API_KEY or OPENAI_API_KEY before running API evaluation.")

    with Image.open(image_path) as img:
        width, height = img.size

    image_base64, mime_type = encode_image_for_api(image_path)
    messages = build_prompt(instruction, width, height)
    messages[1]["content"][1]["image_url"] = {"url": f"data:{mime_type};base64,{image_base64}"}

    client_kwargs: dict[str, str] = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)
    response = client.chat.completions.create(model=model, messages=messages)
    return response.choices[0].message.content or ""


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """读取 ScreenSpot JSON 标注文件。"""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return data


def filter_dataset(
    data: list[dict[str, Any]],
    data_type: str | None,
    data_source: str | None,
    offset: int,
    limit: int | None,
    sample: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    """按数据类型、来源、抽样数量等条件筛选评测样本。"""
    items = [
        item
        for item in data
        if (data_type is None or item.get("data_type") == data_type)
        and (data_source is None or item.get("data_source") == data_source)
    ]
    if sample is not None:
        rng = random.Random(seed)
        items = rng.sample(items, min(sample, len(items)))
    else:
        items = items[offset:]
        if limit is not None:
            items = items[:limit]
    return items


def update_group(groups: dict[str, dict[str, int]], key: str, hit: bool, iou_ok: bool) -> None:
    """更新分组统计结果，例如按 icon/text 或 ios/android 统计。"""
    group = groups.setdefault(key, {"total": 0, "click": 0, "iou": 0})
    group["total"] += 1
    group["click"] += int(hit)
    group["iou"] += int(iou_ok)


def print_summary(total: int, click_correct: int, iou_correct: int, groups: dict[str, dict[str, int]]) -> None:
    """在终端打印总体准确率和分组准确率。"""
    click_acc = click_correct / total if total else 0.0
    iou_acc = iou_correct / total if total else 0.0
    print("\nEvaluation summary")
    print(f"Total: {total}")
    print(f"Point-in-BBox accuracy: {click_correct}/{total} = {click_acc:.2%}")
    print(f"IoU@0.5 accuracy:       {iou_correct}/{total} = {iou_acc:.2%}")
    if groups:
        print("\nBreakdown")
        for key in sorted(groups):
            group = groups[key]
            n = group["total"]
            print(
                f"{key}: point={group['click']}/{n} ({group['click'] / n:.2%}), "
                f"iou={group['iou']}/{n} ({group['iou'] / n:.2%})"
            )


def build_progress_logger(total_items: int, disabled: bool):
    """构建进度条和日志输出函数。

    优先使用 tqdm 显示实时进度条；如果当前环境没有 tqdm，则退回到普通
    print，并强制 flush，避免长时间评测时终端没有反馈。
    """
    if disabled:
        return None, lambda message: print(message, flush=True)

    try:
        from tqdm import tqdm
    except Exception:
        return None, lambda message: print(message, flush=True)

    bar = tqdm(total=total_items, desc="Evaluating", unit="sample", dynamic_ncols=True)
    return bar, tqdm.write


def run(args: argparse.Namespace) -> int:
    """评测主流程：读取数据、调用模型、解析坐标、计算指标、写入结果。"""
    data = load_dataset(args.annotation)
    items = filter_dataset(data, args.data_type, args.data_source, args.offset, args.limit, args.sample, args.seed)
    cache = load_cache(args.cache)
    args.results.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    click_correct = 0
    iou_correct = 0
    groups: dict[str, dict[str, int]] = {}
    progress_bar, log_status = build_progress_logger(len(items), args.no_progress)

    try:
        with args.results.open("w", encoding="utf-8") as out:
            for idx, item in enumerate(items, start=1):
                image_path = args.images_dir / item["img_filename"]
                if not image_path.exists():
                    log_status(f"[{idx}/{len(items)}] missing image: {image_path}")
                    if progress_bar is not None:
                        progress_bar.update(1)
                    continue

                with Image.open(image_path) as img:
                    width, height = img.size

                gt_box = xywh_to_xyxy(item["bbox"])
                gt_center = center_of_box(gt_box)

                if args.mock_gt_center:
                    raw_response = json.dumps({"point": gt_center})
                else:
                    key = cache_key(args.model, image_path, item["instruction"])
                    if key in cache and not args.no_cache:
                        raw_response = cache[key]
                    else:
                        raw_response = call_model(image_path, item["instruction"], args.model, args.base_url)
                        if not args.no_cache:
                            append_cache(args.cache, key, raw_response)
                            cache[key] = raw_response

                parse_coord_mode = "pixel" if args.mock_gt_center else args.coord_mode
                pred = parse_prediction(raw_response, width, height, parse_coord_mode, args.bbox_format)
                hit = point_in_box(pred.point, gt_box)
                item_iou = iou(pred.box, gt_box)
                iou_ok = item_iou >= args.iou_threshold

                total += 1
                click_correct += int(hit)
                iou_correct += int(iou_ok)
                update_group(groups, f"type={item.get('data_type', 'unknown')}", hit, iou_ok)
                update_group(groups, f"source={item.get('data_source', 'unknown')}", hit, iou_ok)

                distance = None
                if pred.point is not None:
                    distance = math.dist(pred.point, gt_center)

                row = {
                    "index": idx,
                    "img_filename": item["img_filename"],
                    "instruction": item["instruction"],
                    "data_type": item.get("data_type"),
                    "data_source": item.get("data_source"),
                    "image_size": [width, height],
                    "gt_bbox_xywh": item["bbox"],
                    "gt_bbox_xyxy": gt_box,
                    "gt_center": gt_center,
                    "raw_response": raw_response,
                    "pred_point": pred.point,
                    "pred_box": pred.box,
                    "parse_error": pred.parse_error,
                    "point_hit": hit,
                    "iou": item_iou,
                    "distance_to_gt_center": distance,
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")

                status = "hit" if hit else "miss"
                current_acc = click_correct / total if total else 0.0
                if progress_bar is not None:
                    progress_bar.set_postfix(acc=f"{current_acc:.2%}", last=status)
                    progress_bar.update(1)
                log_status(f"[{idx}/{len(items)}] {status} | {item['img_filename']} | {item['instruction']}")
    finally:
        if progress_bar is not None:
            progress_bar.close()

    print_summary(total, click_correct, iou_correct, groups)
    print(f"\nResults written to: {args.results}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """定义命令行参数，便于切换数据集、模型、坐标模式和输出路径。"""
    parser = argparse.ArgumentParser(description="Evaluate GUI grounding on ScreenSpot-v2.")
    parser.add_argument("--annotation", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--model", default="qwen2.5-vl-72b-instruct")
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--limit", type=int, default=501)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--sample", type=int)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--data-type", choices=["text", "icon"])
    parser.add_argument("--data-source")
    parser.add_argument(
        "--coord-mode",
        choices=["auto", "pixel", "logical2", "norm1000", "norm01"],
        default="auto",
        help=(
            "Coordinate system used by model outputs. Use logical2 when mobile "
            "screenshots are 2x Retina images but the model returns logical points."
        ),
    )
    parser.add_argument("--bbox-format", choices=["auto", "xyxy", "xywh"], default="auto")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar and only print status lines.")
    parser.add_argument("--mock-gt-center", action="store_true", help="Local sanity check: use ground-truth centers as predictions.")
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_arg_parser().parse_args()))
