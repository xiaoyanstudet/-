import json

# 1. 设置文件路径
input_json = "data/annotations/screenspot_mobile_v2.json"
output_jsonl = "data/train.jsonl"

def convert():
    # 读取原始 JSON 数组
    with open(input_json, 'r', encoding='utf-8') as f:
        original_data = json.load(f)

    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for item in original_data:
            # 获取基本信息
            img_name = item['img_filename']
            instruction = item['instruction']
            # bbox 是 [x, y, w, h] 格式；训练目标统一为中心点击点 [x, y]
            x, y, w, h = item['bbox']
            center_point = [round(x + w / 2), round(y + h / 2)]
            
            # 构造百炼要求的对话结构
            line = {
                "messages": [
                    {
                        "role": "system",
                        "content": "你是一个GUI自动化专家，请根据指令输出目标元素的中心点坐标 [x, y]。"
                    },
                    {
                        "role": "user",
                        "content": [
                            # ⚠️ 这里使用相对路径，匹配你 zip 包里的文件夹名称
                            {"image": f"images/{img_name}"}, 
                            {"text": f"任务指令：{instruction}"}
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": json.dumps({"point": center_point}, ensure_ascii=False)
                    }
                ]
            }
            # 写入一行 JSONL
            f.write(json.dumps(line, ensure_ascii=False) + '\n')

if __name__ == "__main__":
    convert()
    print(f"✅ 转换完成！已生成 {output_jsonl}")
