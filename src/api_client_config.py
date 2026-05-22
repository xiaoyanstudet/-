import os
import base64
from openai import OpenAI

# ==========================================
# 第一部分：配置信息
# ==========================================
# 从环境变量读取 API Key，避免把密钥写进代码
API_KEY = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")

# 初始化客户端：指定 base_url 为阿里云的兼容地址
client = OpenAI(
    api_key=API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1" 
)

# ==========================================
# 第二部分：核心逻辑
# ==========================================
def encode_image(image_path):
    """将本地图片转换为 Base64 编码"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def get_gui_bbox(image_path, instruction):
    """调用 API 获取边界框"""
    base64_image = encode_image(image_path)
    
    # 【核心 Prompt 炼丹区】你可以修改这里的系统提示词，让模型更听话
    system_prompt = "你是一个GUI自动化专家。请根据图像和指令找到对应元素的边界框。强制要求：仅输出 [x1, y1, x2, y2] 格式的坐标数组，绝不要输出任何多余的解释性文字。"
    
    print("正在向云端发送请求，请稍候...")
    response = client.chat.completions.create(
        model="qwen-vl-max", # 也可以替换为 qwen2.5-vl-72b-instruct
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"任务指令：{instruction}"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_image}"
                        }
                    }
                ]
            }
        ]
    )
    return response.choices[0].message.content


# ==========================================
# 第三部分：本地测试运行
# ==========================================
if __name__ == "__main__":
    # 找一张 ScreenSpot 的图片放在同目录下
    test_image = "test_screen.png" 
    # 填入那张图片对应的 JSON 测试指令
    test_instruction = "Click the 'login' button" 
    
    try:
        result = get_gui_bbox(test_image, test_instruction)
        print(f"\n✅ 模型输出结果: {result}")
    except Exception as e:
        print(f"\n❌ 调用失败: {e}")
        print("请检查 API_KEY 是否填写正确，或者图片路径是否存在。")
