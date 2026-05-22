import os
import json
import base64
import re
import cv2
import easyocr
import numpy as np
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

# 初始化专用小模型：
#  (首次运行会自动下载轻量级预训练模型)
print("正在加载 OCR 小模型，请稍候...")
reader = easyocr.Reader(['en'], gpu=False) # 如果你的Mac/服务器支持GPU，可以设为True
print("OCR 加载完成！")

# ==========================================
# 2. 辅助函数
# ==========================================
def calculate_iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0.0
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)

def get_center_point(box):
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]

def is_point_in_box(point, box):
    px, py = point
    return box[0] <= px <= box[2] and box[1] <= py <= box[3]

def convert_to_x1y1x2y2(bbox_wh):
    return [bbox_wh[0], bbox_wh[1], bbox_wh[0] + bbox_wh[2], bbox_wh[1] + bbox_wh[3]]

# ==========================================
# 3. Set-of-Mark (SoM) 核心逻辑
# ==========================================
def apply_set_of_mark(image_path):
    """
    第一阶段：小模型出马！
    读取图片，用 OCR 提取所有元素，并在图上画框和数字编号。
    返回：带有标记的临时图片路径，以及 {数字ID: 坐标框} 的映射字典
    """
    image = cv2.imread(image_path)
    results = reader.readtext(image_path)
    
    id_to_bbox = {}
    marked_image = image.copy()
    
    for idx, result in enumerate(results):
        box = result[0] # easyocr 返回的是四个角的坐标 [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
        text = result[1]
        
        # 转换为 [x_min, y_min, x_max, y_max]
        x_min = int(min([pt[0] for pt in box]))
        y_min = int(min([pt[1] for pt in box]))
        x_max = int(max([pt[0] for pt in box]))
        y_max = int(max([pt[1] for pt in box]))
        
        element_id = idx + 1
        id_to_bbox[element_id] = [x_min, y_min, x_max, y_max]
        
        # 在图上画出红色的边界框
        cv2.rectangle(marked_image, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
        
        # 在左上角画一个黄色的背景块用来写数字，增强大模型的视觉对比度
        label = str(element_id)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(marked_image, (x_min, y_min - th - 5), (x_min + tw + 4, y_min), (0, 255, 255), -1)
        # 写上黑色的数字编号
        cv2.putText(marked_image, label, (x_min + 2, y_min - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
    temp_marked_path = f"temp_marked_{os.path.basename(image_path)}"
    cv2.imwrite(temp_marked_path, marked_image)
    
    return temp_marked_path, id_to_bbox

def get_target_id_from_llm(marked_image_path, instruction, max_id):
    """
    第二阶段：大模型出马！
    看着带有数字编号的图片，做单选题。
    """
    with open(marked_image_path, "rb") as image_file:
        base64_image = base64.b64encode(image_file.read()).decode('utf-8')
    
    system_prompt = (
        "你是一个GUI自动化智能体。我给你的图片上已经被标记了多个红色的边界框，每个框左上角都有一个黄底黑字的【数字编号】。\n"
        "请根据任务指令，观察图片，找出目标元素对应的【数字编号】。\n"
        "强制要求：只能输出如下 JSON 格式，target_id 必须是整数。如果找不到对应元素，target_id 输出 0。\n"
        '{"reasoning": "分析指令与图片，解释为什么选这个编号", "target_id": 编号}'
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
        print(f"      [SoM 思维链] {result_json.get('reasoning', '')}")
        print(f"      [大模型决策] 选择了候选框 ID: {result_json.get('target_id')}")
        return result_json.get("target_id", 0)
    except Exception as e:
        print(f"      [解析异常] {result_text}")
        return 0

# ==========================================
# 4. 自动化评测流水线
# ==========================================
def run_evaluation(annotation_file, images_dir):
    iou_correct_count = 0
    click_correct_count = 0
    total_count = 0
    iou_threshold = 0.5 

    print(f"🚀 开始加载 SoM 级联架构测试...\n")
    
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
            
            # 步骤 A：小模型预处理 (Set-of-Mark)
            temp_marked_path, id_to_bbox = apply_set_of_mark(img_path)
            
            # 如果没提取到任何框，直接算失败
            if not id_to_bbox:
                print("      [小模型警告] OCR 未能提取到任何元素框。")
                pred_box = [0, 0, 0, 0]
            else:
                # 步骤 B：大模型做选择题
                target_id = get_target_id_from_llm(temp_marked_path, instruction, len(id_to_bbox))
                
                # 步骤 C：映射回精确坐标
                if target_id in id_to_bbox:
                    pred_box = id_to_bbox[target_id]
                else:
                    # 如果大模型选了0，或者选了不存在的ID
                    pred_box = [0, 0, 0, 0]
                    
            # 删掉临时生成的标记图片以节省空间
            if os.path.exists(temp_marked_path):
                os.remove(temp_marked_path)
            
            # 计算指标
            iou = calculate_iou(pred_box, gt_box)
            if iou >= iou_threshold: iou_correct_count += 1
                
            pred_center = get_center_point(pred_box)
            is_click_success = is_point_in_box(pred_center, gt_box)
            if is_click_success: click_correct_count += 1

            status_click = "🎯 点击成功" if is_click_success else "❌ 点击失败"
            status_iou = "✅ IoU达标" if iou >= iou_threshold else "⚠️ IoU偏低"
            
            print(f"   => {status_click} | {status_iou} | IoU: {iou:.2f}")
            print(f"      预测框: {pred_box} | 真实框: {gt_box}")
            
        except Exception as e:
            print(f"   => ⚠️ 处理出错: {e}")
        
        total_count += 1
        
        if total_count >= 10: break # 先跑 10 条测试
                
    iou_acc = iou_correct_count / total_count if total_count > 0 else 0
    click_acc = click_correct_count / total_count if total_count > 0 else 0
    
    print(f"\n====================================")
    print(f"   🏆 SoM 级联架构评测报告 (OCR + Qwen2.5)")
    print(f"====================================")
    print(f"总样本数: {total_count}")
    print(f"1. 传统边界框精度 (IoU >= 0.5): {iou_acc * 100:.2f}%")
    print(f"2. GUI 动作成功率 (Point-in-BBox): {click_acc * 100:.2f}%")
    print(f"====================================")

if __name__ == "__main__":
    ANNOTATION_FILE = "data/annotations/screenspot_mobile_v2.json" 
    IMAGES_DIRECTORY = "data/screenspotv2_image"       
    run_evaluation(ANNOTATION_FILE, IMAGES_DIRECTORY)
