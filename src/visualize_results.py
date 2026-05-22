#!/usr/bin/env python3
"""ScreenSpot 评测结果可视化工具。

该脚本只读取 `screen_spot_eval.py` 生成的 JSONL 结果文件，不调用模型 API。
输出图片可直接用于课程设计报告中的实验结果分析。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import textwrap
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".cache" / "matplotlib"))

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "jsonl" / "screenspot_eval_results_full501.jsonl"
DEFAULT_IMAGES = PROJECT_ROOT / "data" / "screenspotv2_image"
DEFAULT_OUT = PROJECT_ROOT / "results" / "figures"


@dataclass(frozen=True)
class PlotConfig:
    """可视化全局配置，集中控制图片清晰度、尺寸和覆盖策略。"""

    dpi: int
    fig_scale: float
    image_format: str
    overwrite: bool
    case_max_side: int
    case_label_height: int


def setup_matplotlib() -> None:
    """设置 Matplotlib 全局样式，使图表更适合直接放入课程报告。"""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#344054",
            "axes.labelcolor": "#1D2939",
            "xtick.color": "#344054",
            "ytick.color": "#344054",
            "grid.color": "#D0D5DD",
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "legend.fontsize": 11,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def output_path(out_dir: Path, stem: str, cfg: PlotConfig) -> Path:
    """生成输出路径；默认覆盖，关闭覆盖时自动追加时间戳。"""
    path = out_dir / f"{stem}.{cfg.image_format}"
    if cfg.overwrite or not path.exists():
        return path
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return out_dir / f"{stem}_{stamp}.{cfg.image_format}"


def save_figure(fig: plt.Figure, path: Path, cfg: PlotConfig) -> None:
    """保存图表并打印路径，让运行过程更直观。"""
    fig.savefig(path, dpi=cfg.dpi)
    plt.close(fig)
    print(f"[saved] {path}")


def wrap_label(value: str, width: int = 12) -> str:
    """换行较长的坐标轴标签，避免横轴文字互相重叠。"""
    value = str(value)
    if "x" in value and value.replace("x", "").replace(".", "").isdigit():
        return value.replace("x", "\nx")
    return "\n".join(textwrap.wrap(value, width=width)) or value


def load_rows(path: Path) -> list[dict[str, Any]]:
    """读取 JSONL 评测结果，每一行对应一个样本。"""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def rows_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """将结果列表转换为 DataFrame，并补充分辨率、序号等分析字段。"""
    df = pd.DataFrame(rows)
    df["hit"] = df["point_hit"].astype(bool)
    df["sample_index"] = range(1, len(df) + 1)
    df["resolution"] = df["image_size"].apply(lambda s: f"{s[0]}x{s[1]}")
    df["distance_to_gt_center"] = pd.to_numeric(df["distance_to_gt_center"], errors="coerce")
    df["cumulative_accuracy"] = df["hit"].expanding().mean()
    return df


def save_bar_chart(series: pd.Series, title: str, ylabel: str, output: Path, cfg: PlotConfig) -> None:
    """绘制单组柱状图，用于展示不同类别下的准确率或样本数量。"""
    fig_width = max(8.5, 1.25 * len(series) + 3.5) * cfg.fig_scale
    fig, ax = plt.subplots(figsize=(fig_width, 5.2 * cfg.fig_scale), constrained_layout=True)
    colors = ["#2F80ED" if v >= 0.8 else "#F2994A" if v >= 0.6 else "#EB5757" for v in series.values]
    series.plot(kind="bar", ax=ax, color=colors, edgecolor="#333333", linewidth=0.6)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1 if "Accuracy" in ylabel else max(series.max() * 1.15, 1))
    ax.grid(axis="y", alpha=0.25)
    ax.set_xticklabels([wrap_label(v, width=14) for v in series.index], rotation=0, ha="center")
    ax.tick_params(axis="x", labelsize=10)
    if "Accuracy" in ylabel:
        for idx, value in enumerate(series.values):
            ax.text(idx, min(value + 0.025, 1.02), f"{value:.2%}", ha="center", va="bottom", fontsize=10)
    save_figure(fig, output, cfg)


def plot_accuracy_by_type(df: pd.DataFrame, out_dir: Path, cfg: PlotConfig) -> None:
    """按 text/icon 统计点击命中率。"""
    acc = df.groupby("data_type")["hit"].mean().sort_index()
    save_bar_chart(
        acc,
        "Point-in-BBox Accuracy by Target Type",
        "Accuracy",
        output_path(out_dir, "accuracy_by_type", cfg),
        cfg,
    )


def plot_accuracy_by_resolution(df: pd.DataFrame, out_dir: Path, cfg: PlotConfig) -> None:
    """按图像分辨率统计点击命中率，用于说明自适应坐标校准的必要性。"""
    resolution_order = df["resolution"].value_counts().index.tolist()
    acc = df.groupby("resolution")["hit"].mean().reindex(resolution_order)
    counts = df["resolution"].value_counts().reindex(resolution_order)
    path = output_path(out_dir, "accuracy_by_resolution", cfg)
    fig_width = max(9.5, 1.35 * len(acc) + 4) * cfg.fig_scale
    fig, ax = plt.subplots(figsize=(fig_width, 5.4 * cfg.fig_scale), constrained_layout=True)
    colors = ["#2F80ED" if v >= 0.9 else "#56CCF2" if v >= 0.8 else "#F2994A" for v in acc.values]
    acc.plot(kind="bar", ax=ax, color=colors, edgecolor="#333333", linewidth=0.6)
    ax.set_title("Point-in-BBox Accuracy by Resolution")
    ax.set_xlabel("Resolution")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.set_xticklabels([wrap_label(v, width=10) for v in acc.index], rotation=0, ha="center")
    for idx, value in enumerate(acc.values):
        ax.text(idx, min(value + 0.025, 1.02), f"{value:.2%}\nn={int(counts.iloc[idx])}", ha="center", va="bottom", fontsize=9)
    save_figure(fig, path, cfg)


def plot_cumulative_accuracy(df: pd.DataFrame, out_dir: Path, cfg: PlotConfig) -> None:
    """绘制随着样本数量增加的累计准确率曲线。"""
    fig, ax = plt.subplots(figsize=(9.2 * cfg.fig_scale, 5.2 * cfg.fig_scale), constrained_layout=True)
    ax.plot(df["sample_index"], df["cumulative_accuracy"], color="#2F80ED", linewidth=2)
    if len(df) <= 150:
        ax.scatter(df["sample_index"], df["cumulative_accuracy"], s=16, color="#2F80ED")
    ax.set_title("Cumulative Point-in-BBox Accuracy")
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Cumulative Accuracy")
    min_acc = max(0, df["cumulative_accuracy"].min() - 0.08)
    ax.set_ylim(min_acc, 1.03)
    ax.grid(alpha=0.25)
    ax.text(
        0.99,
        0.05,
        f"Final: {df['hit'].sum()}/{len(df)} = {df['hit'].mean():.2%}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=11,
        bbox={"facecolor": "white", "edgecolor": "#D0D5DD", "alpha": 0.9},
    )
    save_figure(fig, output_path(out_dir, "cumulative_accuracy", cfg), cfg)


def plot_distance_histogram(df: pd.DataFrame, out_dir: Path, cfg: PlotConfig) -> None:
    """绘制预测点击点到真实中心点的距离分布。"""
    fig, ax = plt.subplots(figsize=(9.2 * cfg.fig_scale, 5.2 * cfg.fig_scale), constrained_layout=True)
    hit_dist = df.loc[df["hit"], "distance_to_gt_center"].dropna()
    miss_dist = df.loc[~df["hit"], "distance_to_gt_center"].dropna()
    bins = min(35, max(12, int(len(df) ** 0.5)))
    ax.hist(hit_dist, bins=bins, alpha=0.75, label=f"hit (n={len(hit_dist)})", color="#27AE60")
    ax.hist(miss_dist, bins=bins, alpha=0.75, label=f"miss (n={len(miss_dist)})", color="#EB5757")
    ax.set_title("Distance from Prediction to Ground-truth Center")
    ax.set_xlabel("Pixel Distance")
    ax.set_ylabel("Sample Count")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, output_path(out_dir, "distance_histogram", cfg), cfg)


def extract_raw_point(raw_response: str) -> list[float] | None:
    """从模型原始 JSON 文本中提取未缩放的 point，用于分析坐标校正效果。"""
    try:
        obj = json.loads(raw_response)
        point = obj.get("point")
        if isinstance(point, list) and len(point) >= 2:
            return [float(point[0]), float(point[1])]
    except Exception:
        pass
    nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", raw_response)]
    if len(nums) >= 2:
        return nums[:2]
    return None


def plot_scale_effect(df: pd.DataFrame, out_dir: Path, cfg: PlotConfig) -> None:
    """展示原始模型坐标与校正后坐标的长边尺度变化。"""
    raw_long = []
    corrected_long = []
    colors = []
    for _, row in df.iterrows():
        raw = extract_raw_point(row["raw_response"])
        pred = row["pred_point"]
        if raw is None or not isinstance(pred, list):
            continue
        raw_long.append(max(raw))
        corrected_long.append(max(pred))
        colors.append("#27AE60" if row["hit"] else "#EB5757")

    fig, ax = plt.subplots(figsize=(7.2 * cfg.fig_scale, 6.0 * cfg.fig_scale), constrained_layout=True)
    ax.scatter(raw_long, corrected_long, c=colors, alpha=0.75, edgecolors="#333333", linewidths=0.25, s=22)
    ax.set_title("Raw Coordinates vs Corrected Coordinates")
    ax.set_xlabel("Raw Model Coordinate (max axis)")
    ax.set_ylabel("Corrected Pixel Coordinate (max axis)")
    ax.grid(alpha=0.25)
    if raw_long and corrected_long:
        x_max = max(raw_long) * 1.08
        y_max = max(corrected_long) * 1.08
        common_limit = min(x_max, y_max)
        ax.set_xlim(0, x_max)
        ax.set_ylim(0, y_max)
        ax.plot([0, common_limit], [0, common_limit], linestyle="--", color="#667085", linewidth=1, label="y=x reference")
        ax.legend()
    save_figure(fig, output_path(out_dir, "scale_correction_scatter", cfg), cfg)


def load_case_font(size: int) -> ImageFont.ImageFont:
    """加载适合案例图标注的字体；失败时退回 PIL 默认字体。"""
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def make_case_gallery(df: pd.DataFrame, images_dir: Path, out_dir: Path, max_cases: int, cfg: PlotConfig) -> None:
    """生成若干失败样例图，在原图上叠加真实框和预测点击点。"""
    cases = df.loc[~df["hit"]].head(max_cases)
    if cases.empty:
        cases = df.head(max_cases)

    gallery_dir = out_dir / "case_overlays"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    font = load_case_font(max(16, int(18 * cfg.fig_scale)))

    for _, row in cases.iterrows():
        image_path = images_dir / row["img_filename"]
        if not image_path.exists():
            continue
        image = Image.open(image_path).convert("RGB")
        scale = min(cfg.case_max_side / image.width, cfg.case_max_side / image.height, 1.0)
        resized = image.resize((int(image.width * scale), int(image.height * scale)))
        canvas = Image.new("RGB", (resized.width, resized.height + cfg.case_label_height), "white")
        canvas.paste(resized, (0, cfg.case_label_height))
        draw = ImageDraw.Draw(canvas)

        gt = [row["gt_bbox_xyxy"][0] * scale, row["gt_bbox_xyxy"][1] * scale + cfg.case_label_height,
              row["gt_bbox_xyxy"][2] * scale, row["gt_bbox_xyxy"][3] * scale + cfg.case_label_height]
        draw.rectangle(gt, outline="#27AE60", width=max(3, int(4 * scale)))

        pred = row["pred_point"]
        if isinstance(pred, list) and len(pred) >= 2:
            x, y = pred[0] * scale, pred[1] * scale + cfg.case_label_height
            r = max(8, int(11 * scale))
            draw.ellipse([x - r, y - r, x + r, y + r], fill="#EB5757", outline="white", width=2)

        label = f"{row['sample_index']} | {'hit' if row['hit'] else 'miss'} | {row['instruction']}"
        draw.rectangle([0, 0, canvas.width, cfg.case_label_height], fill="white")
        draw.text((10, 8), label[:160], fill="black", font=font)
        draw.text((10, cfg.case_label_height - 24), "green box = GT bbox, red dot = predicted point", fill="#344054", font=font)

        safe_name = f"case_{int(row['sample_index']):03d}_{'hit' if row['hit'] else 'miss'}.png"
        case_path = gallery_dir / safe_name
        if not cfg.overwrite and case_path.exists():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            case_path = gallery_dir / f"{case_path.stem}_{stamp}{case_path.suffix}"
        canvas.save(case_path)
        print(f"[saved] {case_path}")


def save_summary(df: pd.DataFrame, out_dir: Path) -> None:
    """保存汇总统计 JSON，便于报告引用。"""
    summary = {
        "total": int(len(df)),
        "point_accuracy": float(df["hit"].mean()) if len(df) else 0.0,
        "hit": int(df["hit"].sum()),
        "miss": int((~df["hit"]).sum()),
        "accuracy_by_type": df.groupby("data_type")["hit"].mean().to_dict(),
        "accuracy_by_resolution": df.groupby("resolution")["hit"].mean().to_dict(),
        "sample_count_by_resolution": Counter(df["resolution"]).most_common(),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[saved] {out_dir / 'summary.json'}")


def run(args: argparse.Namespace) -> int:
    setup_matplotlib()
    rows = load_rows(args.results)
    df = rows_to_frame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = PlotConfig(
        dpi=args.dpi,
        fig_scale=args.fig_scale,
        image_format=args.format,
        overwrite=not args.no_overwrite,
        case_max_side=args.case_max_side,
        case_label_height=args.case_label_height,
    )

    print(f"Loaded {len(df)} rows from {args.results}")
    print(f"Output directory: {args.out_dir}")
    print(f"Overwrite existing files: {'yes' if cfg.overwrite else 'no'}")

    plot_accuracy_by_type(df, args.out_dir, cfg)
    plot_accuracy_by_resolution(df, args.out_dir, cfg)
    plot_cumulative_accuracy(df, args.out_dir, cfg)
    plot_distance_histogram(df, args.out_dir, cfg)
    plot_scale_effect(df, args.out_dir, cfg)
    make_case_gallery(df, args.images_dir, args.out_dir, args.max_cases, cfg)
    save_summary(df, args.out_dir)

    print(f"Point-in-BBox accuracy: {df['hit'].sum()}/{len(df)} = {df['hit'].mean():.2%}")
    print("Done.")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize ScreenSpot evaluation results.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-cases", type=int, default=8)
    parser.add_argument("--dpi", type=int, default=300, help="Output image DPI. Increase to 400/500 for reports.")
    parser.add_argument("--fig-scale", type=float, default=1.15, help="Global figure size multiplier.")
    parser.add_argument("--format", choices=["png", "pdf", "svg"], default="png", help="Chart output format.")
    parser.add_argument("--no-overwrite", action="store_true", help="Do not overwrite existing charts; append a timestamp.")
    parser.add_argument("--case-max-side", type=int, default=1400, help="Max side length for case overlay images.")
    parser.add_argument("--case-label-height", type=int, default=72, help="Top label area height for case overlay images.")
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_arg_parser().parse_args()))
