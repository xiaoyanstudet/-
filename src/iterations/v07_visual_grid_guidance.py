import os
import json
import base64
import re
import cv2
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

# ==========================================
# 2. 图像预处理引擎：视觉网格生成器 (Visual Grid Overlay)
# ==========================================
def draw_grid_on_image(image_path, output_path, grid_size=60):
    """
    在原图上绘制 20x20 的半透明参考网格，并标注 0-1000 的归一化刻度。
    这是突破大模型空间回归瓶颈的核心技术。
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图片: {image_path}")
        
    h, w, _ = img.shape
    overlay = img.copy()
    
    x_step = w / grid_size
    y_step = h / grid_size
    
    # 绘制垂直线并标注 X 轴刻度 (0-1000)
    for i in range(grid_size + 1):
        x = int(min(i * x_step, w - 1))
        cv2.line(overlay, (x, 0), (x, h), (200, 200, 200), 1)
        label = str(int(i * 1000 / grid_size))
        cv2.putText(overlay, label, (x + 2, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
    # 绘制水平线并标注 Y 轴刻度 (0-1000)
    for j in range(grid_size + 1):
        y = int(min(j * y_step, h - 1))
        cv2.line(overlay, (0, y), (w, y), (200, 200, 200), 1)
        label = str(int(j * 1000 / grid_size))
        cv2.putText(overlay, label, (5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
    # 混合原图与网格（设置透明度 alpha=0.35）
    alpha = 0.35
    img_with_grid = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    cv2.imwrite(output_path, img_with_grid)
    
    return output_path

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

# ==========================================
# 3. 辅助计算与评测函数
# ==========================================
def convert_to_x1y1x2y2(bbox_wh):
    """转换真实框 [x, y, w, h] 为 [x_min, y_min, x_max, y_max]"""
    return [bbox_wh[0], bbox_wh[1], bbox_wh[0] + bbox_wh[2], bbox_wh[1] + bbox_wh[3]]

def is_point_in_box(point, box):
    """判断预测的中心点是否落入真实框内（点击成功判定）"""
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]

# ==========================================
# 4. 大模型调用引擎：基于网格的视觉定位
# ==========================================
def get_gui_click_point_with_grid(gridded_image_path, instruction):
    base64_image = encode_image(gridded_image_path)
    
    # 终极版 Prompt：引导模型读取图片上的物理网格
    system_prompt = (
        "你是一个精通 GUI 定位的智能体。我提供给你的图片上已经覆盖了 [0-1000] 的归一化红色参考网格尺。\n"
        "请执行以下步骤：\n"
        "1. 视觉定位：找到指令对应的目标元素（图标或文字）。\n"
        "2. 读取刻度：观察目标元素中心点在网格线上对应的 X轴（顶部红色数字） 和 Y轴（左侧红色数字） 刻度。\n"
        "3. 坐标校准：根据网格刻度，推算出一个精确到个位数的 [x, y] 坐标。\n"
        "强制要求：仅输出纯净的 JSON 格式，绝不能有 Markdown 代码块符号(```)。\n"
        '{"reasoning": "目标在X轴xx和Y轴xx的网格交汇处...", "point": [x, y]}'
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
        # 使用正则表达式暴力提取 JSON
        json_match = re.search(r'\{.*\}', result_text.replace("\n", ""), re.DOTALL)
        if json_match:
            result_json = json.loads(json_match.group(0))
        else:
            clean_text = result_text.replace("```json", "").replace("```", "").strip()
            result_json = json.loads(clean_text)
            
        print(f"      [带尺推理] {result_json.get('reasoning', '')}") 
        return result_json.get("point", [0, 0])
    except Exception as e:
        print(f"      [解析异常] 模型输出格式错误: {result_text}")
        return [0, 0]

# ==========================================
# 5. 自动化评测流水线
# ==========================================
def run_evaluation(annotation_file, images_dir):
    click_correct_count = 0
    total_count = 0

    print(f"🚀 开始加载【视觉网格增强 (Visual Grid Overlay)】评测...\n")
    
    with open(annotation_file, 'r', encoding='utf-8') as f:
        data_list = json.load(f)
        
    for data in data_list:
        img_filename = data.get('img_filename')
        instruction = data.get('instruction')
        ground_truth_wh = data.get('bbox') 
        
        original_img_path = os.path.join(images_dir, img_filename)
        if not os.path.exists(original_img_path):
            continue
            
        print(f"\n[{total_count+1}] 测试: {img_filename} | 指令: {instruction}")
        
        try:
            gt_box = convert_to_x1y1x2y2(ground_truth_wh)
            
            with Image.open(original_img_path) as img:
                img_width, img_height = img.size
            
            # 第一步：给图片打上“网格尺子”
            gridded_img_path = f"temp_grid_{img_filename}"
            draw_grid_on_image(original_img_path, gridded_img_path)
            
            # 第二步：让大模型看着带尺子的图输出 0-1000 的坐标
            norm_point = get_gui_click_point_with_grid(gridded_img_path, instruction)
            
            # 第三步：映射回原图物理像素
            pred_point = [
                int(norm_point[0] * img_width / 1000),
                int(norm_point[1] * img_height / 1000)
            ]
            
            # 删除临时生成的网格图片
            if os.path.exists(gridded_img_path):
                os.remove(gridded_img_path)
            
            # 第四步：评测指标计算 (Point-in-BBox)
            is_click_success = is_point_in_box(pred_point, gt_box)
            if is_click_success: 
                click_correct_count += 1
                status_click = "🎯 点击成功"
            else:
                status_click = "❌ 点击失败"
            
            print(f"   => {status_click}")
            print(f"      预测点击点: X={pred_point[0]}, Y={pred_point[1]}")
            print(f"      真实边界框: {gt_box}")
            
        except Exception as e:
            print(f"   => ⚠️ 处理出错: {e}")
            # 防止出错时遗留临时文件
            if 'gridded_img_path' in locals() and os.path.exists(gridded_img_path):
                os.remove(gridded_img_path)
        
        total_count += 1
        
        # 为了调试，先跑前 20 条数据。确认准确率回升后，可注释此行跑完全集。
        if total_count >= 20: 
            break 
                
    click_acc = click_correct_count / total_count if total_count > 0 else 0
    
    print(f"\n====================================")
    print(f"  🏆 视觉网格增强架构 (Grid Overlay) 评测")
    print(f"====================================")
    print(f"总样本数: {total_count}")
    print(f"🎯 GUI 动作成功率 (Point-in-BBox): {click_acc * 100:.2f}%")
    print(f"====================================")

if __name__ == "__main__":
    # ⚠️ 请确保这里的路径与你电脑上的实际路径完全一致
    ANNOTATION_FILE = "data/annotations/screenspot_mobile_v2.json" 
    IMAGES_DIRECTORY = "data/screenspotv2_image"       
    
    run_evaluation(ANNOTATION_FILE, IMAGES_DIRECTORY)
