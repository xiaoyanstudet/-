import os
import json
import base64
from openai import OpenAI
from PIL import Image
import cv2
import numpy as np

def draw_grid_on_image(image_path, output_path, grid_size=20):
    """
    在图片上绘制半透明网格和坐标轴，辅助模型定位
    """
    img = cv2.imread(image_path)
    h, w, _ = img.shape
    overlay = img.copy()
    
    # 绘制垂直线
    for i in range(0, w, w // grid_size):
        cv2.line(overlay, (i, 0), (i, h), (200, 200, 200), 1)
        cv2.putText(overlay, str(int(i * 1000 / w)), (i, 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
    # 绘制水平线
    for j in range(0, h, h // grid_size):
        cv2.line(overlay, (0, j), (w, j), (200, 200, 200), 1)
        cv2.putText(overlay, str(int(j * 1000 / h)), (5, j + 15), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
    # 合成半透明网格
    alpha = 0.3 
    img_with_grid = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    cv2.imwrite(output_path, img_with_grid)
    return output_path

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

# 转换真实框为 [x1, y1, x2, y2]
def convert_to_x1y1x2y2(bbox_wh):
    return [bbox_wh[0], bbox_wh[1], bbox_wh[0] + bbox_wh[2], bbox_wh[1] + bbox_wh[3]]

# 判断点是否在真实框内
def is_point_in_box(point, box):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]

# ==========================================
# 2. Point-based 视觉定位引擎
# ==========================================
def get_gui_click_point(image_path, instruction):
    base64_image = encode_image(image_path)
    
    # 终极 Prompt：彻底放弃 BBox，直接请求中心点坐标
    system_prompt = (
        "你是一个精通屏幕定位的 GUI 专家。图片上已经为你覆盖了一层 0-1000 的归一化坐标网格线。\n"
        "请执行以下操作：\n"
        "1. 视觉对齐：找到目标元素，观察它在网格线中对应的横轴(X)和纵轴(Y)数值。\n"
        "2. 局部校准：参考目标周围最近的红字坐标刻度，推算出中心点的精确位置。\n"
        "3. 输出 [x, y] 格式的坐标（恢复标准 [x, y] 顺序以匹配模型微调习惯）。\n"
        "强制要求：仅输出 JSON 格式，不要有 Markdown 符号。\n"
        '{"reasoning": "目标位于X轴xx, Y轴xx的交汇处...", "point": [x, y]}'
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
        return result_json.get("point", [0, 0])
    except Exception as e:
        print(f"      [解析异常] 模型输出: {result_text}")
        return [0, 0]

# ==========================================
# 3. 自动化评测流水线
# ==========================================
def run_evaluation(annotation_file, images_dir):
    click_correct_count = 0
    total_count = 0

    print(f"🚀 开始加载纯视觉 Point-based 评测...\n")
    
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
            # 获取真实边界框
            gt_box = convert_to_x1y1x2y2(ground_truth_wh)
            
            with Image.open(img_path) as img:
                img_width, img_height = img.size
            
            # 让大模型输出 0-1000 归一化的中心点 [x, y]
            norm_point = get_gui_click_point(img_path, instruction)
            
            # 将归一化点映射回原图绝对像素坐标
            pred_point = [
                int(norm_point[0] * img_width / 1000),
                int(norm_point[1] * img_height / 1000)
            ]
            
            # 评测：点是否在真实框内？
            is_click_success = is_point_in_box(pred_point, gt_box)
            if is_click_success: click_correct_count += 1

            status_click = "🎯 点击成功" if is_click_success else "❌ 点击失败"
            
            print(f"   => {status_click}")
            print(f"      预测点击点: X={pred_point[0]}, Y={pred_point[1]}")
            print(f"      真实边界框: {gt_box}")
            
        except Exception as e:
            print(f"   => ⚠️ 处理出错: {e}")
        
        total_count += 1
        
        if total_count >= 30: break # 测试前 30 条
                
    click_acc = click_correct_count / total_count if total_count > 0 else 0
    
    print(f"\n====================================")
    print(f"   🏆 Point-based 纯视觉架构评测报告")
    print(f"====================================")
    print(f"总样本数: {total_count}")
    print(f"🎯 GUI 动作成功率 (Point-in-BBox): {click_acc * 100:.2f}%")
    print(f"====================================")

if __name__ == "__main__":
    ANNOTATION_FILE = "data/annotations/screenspot_mobile_v2.json" 
    IMAGES_DIRECTORY = "data/screenspotv2_image"       
    run_evaluation(ANNOTATION_FILE, IMAGES_DIRECTORY)
