import os
import json
import base64
import ast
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
# 3. 稳定解析引擎
# ==========================================
def get_gui_bbox(image_path, instruction):
    base64_image = encode_image(image_path)
    
    # 稳定版 Prompt：使用标准的 JSON 数组，避开底层拦截
    system_prompt = (
        "你是一个GUI自动化专家。请根据图像和指令找到对应元素的边界框。\n"
        "【强制要求】：必须输出千分比（0-1000）的归一化坐标，"
        "严格按照 JSON 数组格式输出：[x_min, y_min, x_max, y_max]。\n"
        "例如：[100, 200, 150, 250]。绝不要输出任何其他解释性文字。"
    )
    
    response = client.chat.completions.create(
        model="qwen-vl-max", 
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
    
    # 强大的正则解析，只抓取长得像 [1, 2, 3, 4] 的数组
    match = re.search(r"\[\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\]", result_text)
    if match:
        return ast.literal_eval(match.group(0))
    else:
        # 如果模型偶尔发神经输出了别的，返回一个无效框以计为失败，而不是中断程序
        print(f"      [警告] 模型输出格式异常，计为失败: {result_text}")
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
            
        print(f"[{total_count+1}] 测试: {img_filename} | 指令: {instruction}")
        
        try:
            gt_box = convert_to_x1y1x2y2(ground_truth_wh)
            
            with Image.open(img_path) as img:
                img_width, img_height = img.size
            
            # 获取模型 0-1000 归一化输出
            norm_box = get_gui_bbox(img_path, instruction)
            
            # 映射回绝对像素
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
            
            print(f"   => {status} | 预测: {pred_box} | 真实: {gt_box} | IoU: {iou:.2f}\n")
            
        except Exception as e:
            print(f"   => ⚠️ 处理出错: {e}\n")
        
        total_count += 1
        
        # ==============================================
        # 🛑 注意：我把这里的限制调到了 20 条。
        # 当你确认它能跑完前 20 条且不报错时，把下面两行注释掉！
        # ==============================================
        if total_count >= 20: 
            break 
                
    accuracy = correct_count / total_count if total_count > 0 else 0
    print(f"\n====================================")
    print(f"          🏆 最终评测报告")
    print(f"====================================")
    print(f"总样本数: {total_count} | 成功命中数: {correct_count}")
    print(f"整体准确率 (Accuracy): {accuracy * 100:.2f}%")
    print(f"====================================")

if __name__ == "__main__":
    # 记得填入你的文件路径
    ANNOTATION_FILE = "data/annotations/screenspot_mobile_v2.json" 
    IMAGES_DIRECTORY = "data/screenspotv2_image"       
    
    run_evaluation(ANNOTATION_FILE, IMAGES_DIRECTORY)
