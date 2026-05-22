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
# 从环境变量读取 API Key，避免把密钥写进代码
API_KEY = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")

client = OpenAI(
    api_key=API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# ==========================================
# 2. 图像与坐标系辅助函数
# ==========================================
def encode_image(image_path):
    """将本地图片转换为 Base64 编码"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def convert_to_x1y1x2y2(bbox_wh):
    """
    将 ScreenSpot 的 [x, y, width, height] 
    转换为标准比对的 [x1, y1, x2, y2]
    """
    x, y, w, h = bbox_wh
    return [x, y, x + w, y + h]

def calculate_iou(boxA, boxB):
    """计算两个边界框的交并比 (IoU)"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

# ==========================================
# 3. 大模型调用与解析引擎 (归一化 Prompt)
# ==========================================
def get_gui_bbox(image_path, instruction):
    """调用大模型，强制要求输出 0-1000 的归一化坐标"""
    base64_image = encode_image(image_path)
    
    # 核心 Prompt 优化：强制归一化坐标系输出
    system_prompt = (
        "你是一个GUI自动化专家。请根据图像和指令找到对应元素的边界框。"
        "【强制要求】：必须使用千分比（0-1000）的归一化坐标系输出，"
        "格式严格为 [x1, y1, x2, y2]（左上角x, 左上角y, 右下角x, 右下角y）。"
        "例如，图片最右下角绝对边界为 [1000, 1000]。绝不要输出任何多余的解释性文字或Markdown符号。"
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
    
    # 使用正则表达式提取数组
    match = re.search(r"\[\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\]", result_text)
    if match:
        clean_str = match.group(0)
        return ast.literal_eval(clean_str)
    else:
        raise ValueError(f"模型输出了无法解析的格式: {result_text}")

# ==========================================
# 4. 自动化评测流水线 (包含分辨率还原)
# ==========================================
def run_evaluation(annotation_file, images_dir):
    correct_count = 0
    total_count = 0
    iou_threshold = 0.5 # IoU及格线
    failed_cases = [] 

    print(f"🚀 开始加载数据集: {annotation_file}...\n")
    
    # 使用 json.load() 读取整个 JSON 数组
    with open(annotation_file, 'r', encoding='utf-8') as f:
        data_list = json.load(f)
        
    for data in data_list:
        img_filename = data.get('img_filename')
        instruction = data.get('instruction')
        ground_truth_wh = data.get('bbox') 
        
        img_path = os.path.join(images_dir, img_filename)
        
        if not os.path.exists(img_path):
            print(f"⚠️ 找不到图片文件跳过: {img_path}")
            continue
            
        print(f"[{total_count+1}] 正在测试图片: {img_filename} | 指令: {instruction}")
        
        try:
            # 1. 转换真实坐标 (Ground Truth)
            gt_box = convert_to_x1y1x2y2(ground_truth_wh)
            
            # 2. 获取图片的真实物理分辨率
            with Image.open(img_path) as img:
                img_width, img_height = img.size
            
            # 3. 调用 API 获取 0-1000 的归一化预测框
            norm_pred_box = get_gui_bbox(img_path, instruction)
            
            # 4. 【核心映射】将 0-1000 的坐标还原为屏幕真实像素坐标
            pred_box = [
                int(norm_pred_box[0] * img_width / 1000),
                int(norm_pred_box[1] * img_height / 1000),
                int(norm_pred_box[2] * img_width / 1000),
                int(norm_pred_box[3] * img_height / 1000)
            ]
            
            # 5. 计算 IoU
            iou = calculate_iou(pred_box, gt_box)
            
            if iou >= iou_threshold:
                correct_count += 1
                status = "✅ 成功"
            else:
                status = "❌ 失败"
                failed_cases.append({"img": img_filename, "pred": pred_box, "gt": gt_box, "iou": iou})
            
            print(f"   => {status} | 预测: {pred_box} | 真实: {gt_box} | IoU: {iou:.2f}\n")
            
        except Exception as e:
            print(f"   => ⚠️ 处理出错: {e}\n")
        
        total_count += 1
        
        # 【调试开关】测试前 20 条确认没问题后，可以把这三行注释掉，跑完全集
        if total_count >= 20: 
            print("🛑 调试模式触发，已达到 20 条测试上限。请注释掉代码对应的限制条件以测试全量数据。")
            break 
                
    # 打印最终实验报告数据
    accuracy = correct_count / total_count if total_count > 0 else 0
    print(f"\n====================================")
    print(f"          🏆 最终评测报告")
    print(f"====================================")
    print(f"总测试样本数: {total_count}")
    print(f"成功命中数 (IoU >= {iou_threshold}): {correct_count}")
    print(f"整体准确率 (Accuracy): {accuracy * 100:.2f}%")
    print(f"====================================")

# ==========================================
# 5. 启动入口
# ==========================================
if __name__ == "__main__":
    # 请确认这里的路径与你本地实际路径一致
    ANNOTATION_FILE = "data/annotations/screenspot_mobile_v2.json" 
    IMAGES_DIRECTORY = "data/screenspotv2_image"       
    
    run_evaluation(ANNOTATION_FILE, IMAGES_DIRECTORY)
