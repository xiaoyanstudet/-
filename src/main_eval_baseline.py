import os
import json
import base64
import ast
import re
from PIL import Image
from openai import OpenAI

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
    转换为大模型常用的 [x1, y1, x2, y2]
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
# 3. 大模型调用与解析引擎
# ==========================================
def get_gui_bbox(image_path, instruction):
    """调用大模型并强制解析出坐标数组"""
    base64_image = encode_image(image_path)
    
    # 核心 Prompt，后续可以在报告里写你在这里做过的优化
    system_prompt = "你是一个GUI自动化专家。请根据图像和指令找到对应元素的边界框。强制要求：仅输出 [x1, y1, x2, y2] 格式的坐标数组，绝不要输出任何多余的解释性文字或Markdown符号。"
    
    response = client.chat.completions.create(
        model="qwen-vl-max", # 也可以用免费额度更多的 qwen2.5-vl-72b-instruct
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
    
    # 【鲁棒性优化】使用正则表达式硬抠出长得像 [1, 2, 3, 4] 的数组
    # 防止大模型输出类似 "```json [1, 2, 3, 4] ```" 导致解析失败
    match = re.search(r"\[\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\]", result_text)
    if match:
        clean_str = match.group(0)
        return ast.literal_eval(clean_str)
    else:
        raise ValueError(f"模型输出了无法解析的格式: {result_text}")

# ==========================================
# 4. 自动化评测流水线
# ==========================================
def run_evaluation(annotation_file, images_dir):
    correct_count = 0
    total_count = 0
    iou_threshold = 0.5 # IoU及格线
    
    # 记录错误样例，方便写报告时进行“失败案例分析”
    failed_cases = [] 

    print(f"🚀 开始加载数据集: {annotation_file}...\n")
    
    # 【改动点】：使用 json.load() 一次性读取整个 JSON 数组文件
    with open(annotation_file, 'r', encoding='utf-8') as f:
        data_list = json.load(f)
        
    for data in data_list:
        # 提取数据，字段名已确认完全匹配
        img_filename = data.get('img_filename')
        instruction = data.get('instruction')
        ground_truth_wh = data.get('bbox') 
        
        # 拼接图片的真实本地路径
        img_path = os.path.join(images_dir, img_filename)
        
        if not os.path.exists(img_path):
            print(f"⚠️ 找不到图片文件跳过: {img_path}")
            continue
            
        print(f"[{total_count+1}] 正在测试图片: {img_filename} | 指令: {instruction}")
        
        try:
            # 1. 将数据集的 [x, y, w, h] 转换为模型输出的 [x1, y1, x2, y2]
            gt_box = convert_to_x1y1x2y2(ground_truth_wh)
            
            # 2. 调用 API 获取预测框
            pred_box = get_gui_bbox(img_path, instruction)
            
            # 3. 计算 IoU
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
        
        # 【调试开关】为了防止一开始消耗太多 API 额度，先限制只跑 5 张图
        # 测试确认无误后，请删除或注释掉下面两行，即可跑完全量数据
        if total_count >= 5: 
            print("🛑 调试模式触发，已达到 5 条测试上限（注释掉对应代码可跑全量）。")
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
    # 请根据你本地解压的实际情况，修改这两个路径：
    # 1. 标注文件的路径 (比如 test_data.jsonl)
    # 2. 存放所有截图的文件夹路径
    ANNOTATION_FILE = "data/annotations/screenspot_mobile_v2.json" 
    IMAGES_DIRECTORY = "data/screenspotv2_image"       
    
    run_evaluation(ANNOTATION_FILE, IMAGES_DIRECTORY)
