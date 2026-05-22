from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.screen_spot_eval import (
    center_of_box,
    encode_image_for_api,
    iou,
    parse_prediction,
    point_in_box,
    xywh_to_xyxy,
)


def test_xywh_to_xyxy_and_point_hit():
    box = xywh_to_xyxy([879, 75, 599, 269])
    assert box == [879.0, 75.0, 1478.0, 344.0]
    assert center_of_box(box) == [1178.5, 209.5]
    assert point_in_box([1178, 209], box)
    assert not point_in_box([800, 209], box)


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 5, 5], [5, 5, 10, 10]) == 0.0


def test_parse_json_point_pixel():
    pred = parse_prediction('{"point":[1178,209]}', 2360, 1640, "pixel", "auto")
    assert pred.point == [1178.0, 209.0]
    assert pred.box is None


def test_parse_json_point_norm1000():
    pred = parse_prediction('{"point":[500,500]}', 2360, 1640, "norm1000", "auto")
    assert pred.point == [1180.0, 820.0]


def test_parse_json_point_logical2():
    pred = parse_prediction('{"point":[584,92]}', 2360, 1640, "logical2", "auto")
    assert pred.point == [1168.0, 184.0]


def test_parse_json_point_auto_detects_mobile_logical2():
    pred = parse_prediction('{"point":[584,92]}', 2360, 1640, "auto", "auto")
    assert pred.point == [1168.0, 184.0]


def test_parse_json_point_auto_detects_portrait_mobile_scale():
    pred = parse_prediction('{"point":[409,876]}', 1170, 2532, "auto", "auto")
    assert abs(pred.point[0] - 695.0) < 0.1
    assert abs(pred.point[1] - 1488.6) < 0.1


def test_parse_json_point_auto_detects_other_portrait_resolution():
    pred = parse_prediction('{"point":[335,745]}', 1080, 2400, "auto", "auto")
    assert abs(pred.point[0] - 539.6) < 0.1
    assert abs(pred.point[1] - 1200.0) < 0.1


def test_encode_image_for_api_compresses_large_png(tmp_path):
    image_path = Path(tmp_path) / "large.png"
    Image.new("RGB", (800, 800), color=(255, 255, 255)).save(image_path, format="PNG")

    encoded, mime = encode_image_for_api(image_path, max_bytes=1)

    assert mime == "image/jpeg"
    assert encoded


def test_parse_bbox_xywh_when_x2_less_than_x1():
    pred = parse_prediction("[879,75,599,269]", 2360, 1640, "pixel", "auto")
    assert pred.box == [879.0, 75.0, 1478.0, 344.0]
    assert pred.point == [1178.5, 209.5]


def test_parse_markdown_json_bbox_norm1000():
    text = '```json\n{"bbox":[100,100,200,200]}\n```'
    pred = parse_prediction(text, 1000, 500, "norm1000", "xyxy")
    assert pred.box == [100.0, 50.0, 200.0, 100.0]
