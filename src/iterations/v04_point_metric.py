import os
import json
import base64
import re
from openai import OpenAI
from PIL import Image

# ==========================================
# 1. 核心配置区
# ==========================================
API_KEY = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")

client = OpenAI(
    api_key=API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def convert_to_x1y1x2y2(bbox_wh):
    x, y, w, h = bbox_wh
    return [x, y, x + w, y + h]

def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)

# 【新增】计算中心点
def get_center_point(box):
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]

# 【新增】判断中心点是否在真实框内 (GUI 点击成功判定)
def is_point_in_box(point, box):
    px, py = point
    x1, y1, x2, y2 = box
    return x1 <= px <= x2 and y1 <= py <= y2

# ==========================================
# 3. 高阶解析引擎
# ==========================================
def get_gui_bbox(image_path, instruction):
    base64_image = encode_image(image_path)
    
    system_prompt = (
        "你是一个专业的GUI自动化智能体(GUI-Agent)。你的任务是精确定位屏幕上的UI元素。\n"
        "请严格按以下步骤思考和执行：\n"
        "1. 分析指令意图和目标元素在屏幕上的大概区域。\n"
        "2. 输出该元素的紧凑边界框，格式为 [x_min, y_min, x_max, y_max]。\n"
        "3. 强制要求：必须且只能输出如下合法的 JSON 格式：\n"
        '{"reasoning": "分析过程", "bbox": [x_min, y_min, x_max, y_max]}'
    )
    
    response = client.chat.completions.create(
        model="qwen2.5-vl-72b-instruct",
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"任务指令：{instruction}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
                ]
            }
        ]
    )
    
    result_text = response.choices[0].message.content
    try:
        clean_text = result_text.replace("```json", "").replace("```", "").strip()
        result_json = json.loads(clean_text)
        print(f"      [思维链推理] {result_json.get('reasoning', '')}") 
        return result_json.get("bbox", [0,0,0,0])
    except Exception as e:
        return [0, 0, 0, 0]

# ==========================================
# 4. 自动化评测流水线
# ==========================================
def run_evaluation(annotation_file, images_dir):
    iou_correct_count = 0
    click_correct_count = 0 # 新增：中心点点击成功计数
    total_count = 0
    iou_threshold = 0.5 

    print(f"🚀 开始加载数据集: {annotation_file}...\n")
    
    with open(annotation_file, 'r', encoding='utf-8') as f:
        data_list = json.load(f)
        
    for data in data_list:
        img_filename = data.get('img_filename')
        instruction = data.get('instruction')
        ground_truth_wh = data.get('bbox') 
        
        img_path = os.path.join(images_dir, img_filename)
        if not os.path.exists(img_path): continue
            
        print(f"\n[{total_count+1}] 测试: {img_filename} | 指令: {instruction}")
        
        try:
            gt_box = convert_to_x1y1x2y2(ground_truth_wh)
            
            with Image.open(img_path) as img:
                img_width, img_height = img.size
            
            raw_box = get_gui_bbox(img_path, instruction)
            
            # 【核心修复】：智能判断是绝对坐标还是归一化坐标
            if max(raw_box) > 1000:
                # 模型输出了绝对像素坐标，无需转换
                pred_box = raw_box
            else:
                # 模型输出了千分位归一化坐标，进行映射
                pred_box = [
                    int(raw_box[0] * img_width / 1000),
                    int(raw_box[1] * img_height / 1000),
                    int(raw_box[2] * img_width / 1000),
                    int(raw_box[3] * img_height / 1000)
                ]
            
            # 指标1：IoU 计算
            iou = calculate_iou(pred_box, gt_box)
            if iou >= iou_threshold: iou_correct_count += 1
                
            # 指标2：中心点点击判定 (GUI 核心指标)
            pred_center = get_center_point(pred_box)
            is_click_success = is_point_in_box(pred_center, gt_box)
            if is_click_success: click_correct_count += 1

            # 打印双指标结果
            status_click = "🎯 点击成功" if is_click_success else "❌ 点击失败"
            status_iou = "✅ IoU达标" if iou >= iou_threshold else "⚠️ IoU偏低"
            
            print(f"   => {status_click} | {status_iou} | IoU: {iou:.2f}")
            print(f"      预测框: {pred_box} | 真实框: {gt_box}")
            
        except Exception as e:
            print(f"   => ⚠️ 处理出错: {e}")
        
        total_count += 1
        
        # 调试前 10 条
        if total_count >= 10: break 
                
    iou_acc = iou_correct_count / total_count if total_count > 0 else 0
    click_acc = click_correct_count / total_count if total_count > 0 else 0
    
    print(f"\n====================================")
    print(f"    🏆 终极版评测报告 (双指标)")
    print(f"====================================")
    print(f"总样本数: {total_count}")
    print(f"1. 传统边界框精度 (IoU >= 0.5): {iou_acc * 100:.2f}% (体现边缘回归能力)")
    print(f"2. GUI 动作成功率 (Point-in-BBox): {click_acc * 100:.2f}% (体现真实可用性)")
    print(f"====================================")

if __name__ == "__main__":
    ANNOTATION_FILE = "data/annotations/screenspot_mobile_v2.json" 
    IMAGES_DIRECTORY = "data/screenspotv2_image"       
    run_evaluation(ANNOTATION_FILE, IMAGES_DIRECTORY)
