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
    if interArea == 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    return interArea / float(boxAArea + boxBArea - interArea)

# ==========================================
# 3. 高阶解析引擎 (CoT Prompt + Qwen2.5)
# ==========================================
def get_gui_bbox(image_path, instruction):
    base64_image = encode_image(image_path)
    
    # 【高阶 Prompt 工程】：引入思维链 (CoT) 和 JSON 格式强制约束
    system_prompt = (
        "你是一个专业的GUI自动化智能体(GUI-Agent)。你的任务是精确定位屏幕上的UI元素。\n"
        "请严格按以下步骤思考和执行：\n"
        "1. 分析指令意图和目标元素在屏幕上的大概区域。\n"
        "2. 输出该元素的紧凑边界框，使用千分比（0-1000）的归一化坐标。\n"
        "3. 强制要求：必须且只能输出如下合法的 JSON 格式，不要包含任何 Markdown 符号或其他废话：\n"
        '{"reasoning": "你的分析过程", "bbox": [x_min, y_min, x_max, y_max]}'
    )
    
    response = client.chat.completions.create(
        model="qwen2.5-vl-72b-instruct", # 切换至专门强化了 GUI 能力的 Qwen2.5 模型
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
        # 清理可能出现的 markdown json 符号
        clean_text = result_text.replace("```json", "").replace("```", "").strip()
        result_json = json.loads(clean_text)
        
        # 打印模型的“内心OS”，帮助我们在报告中做错误分析
        print(f"      [思维链推理] {result_json.get('reasoning', '')}") 
        return result_json.get("bbox", [0,0,0,0])
        
    except Exception as e:
        print(f"      [解析异常] 模型输出: {result_text}")
        return [0, 0, 0, 0]

# ==========================================
# 4. 自动化评测流水线
# ==========================================
def run_evaluation(annotation_file, images_dir):
    correct_count = 0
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
        if not os.path.exists(img_path):
            continue
            
        print(f"\n[{total_count+1}] 测试: {img_filename} | 指令: {instruction}")
        
        try:
            gt_box = convert_to_x1y1x2y2(ground_truth_wh)
            
            with Image.open(img_path) as img:
                img_width, img_height = img.size
            
            norm_box = get_gui_bbox(img_path, instruction)
            
            pred_box = [
                int(norm_box[0] * img_width / 1000),
                int(norm_box[1] * img_height / 1000),
                int(norm_box[2] * img_width / 1000),
                int(norm_box[3] * img_height / 1000)
            ]
            
            iou = calculate_iou(pred_box, gt_box)
            
            if iou >= iou_threshold:
                correct_count += 1
                status = "✅ 成功"
            else:
                status = "❌ 失败"
            
            print(f"   => {status} | 预测: {pred_box} | 真实: {gt_box} | IoU: {iou:.2f}")
            
        except Exception as e:
            print(f"   => ⚠️ 处理出错: {e}")
        
        total_count += 1
        
        if total_count >= 10: # 先测试 10 条看看 Qwen2.5 的效果
            break 
                
    accuracy = correct_count / total_count if total_count > 0 else 0
    print(f"\n====================================")
    print(f"          🏆 Qwen2.5-VL 评测报告")
    print(f"====================================")
    print(f"总样本数: {total_count} | 成功命中数: {correct_count}")
    print(f"整体准确率 (Accuracy): {accuracy * 100:.2f}%")
    print(f"====================================")

if __name__ == "__main__":
    ANNOTATION_FILE = "data/annotations/screenspot_mobile_v2.json" 
    IMAGES_DIRECTORY = "data/screenspotv2_image"       
    run_evaluation(ANNOTATION_FILE, IMAGES_DIRECTORY)
