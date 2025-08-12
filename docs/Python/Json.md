## Json 的分类
 - Json
 - Jsonl


### json文件

#### 定义
```python
[
  {
    "a": 23,
    "b": 67,
    "c": 90
  },
  {
    "a": 12,
    "b": 88,
    "c": 100
  },
  {
    "a": 45,
    "b": 34,
    "c": 79
  }
]

```
#### json文件读取方式

```python
import json

def get_data(data_path):
    with open(data_path, 'r', encoding='utf-8') as f:
        data_list = json.load(f)
    return data_list
```

#### json文件生成

功能：直接把 Python 对象以 JSON 格式写入文件。

```python
with open("data.json", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
```


### json字符串 (jsonl)

#### 定义

```python
{"a": 23, "b": 67, "c": 90}
{"a": 12, "b": 88, "c": 100}
{"a": 45, "b": 34, "c": 79}


```

####  json字符串读取方式

```python
import json

def get_data_from_jsonl(path):
    data_list = []
    with open(path, 'r', encoding='utf-8') as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                data_list.append(obj)
            except json.JSONDecodeError as e:
                print(f"第 {lineno} 行 JSON 解析失败：{e}")
    return data_list
```

```python
json_str = '{"name": "小明", "age": 18}'
data = json.loads(json_str)
print(data, type(data))  # {'name': '小明', 'age': 18} <class 'dict'>
```


#### json字符串 (jsonl)生成

功能：把 Python 对象 转换成 JSON 格式的字符串（JSON text）

```python
import json

data = {"name": "小明", "age": 18}
json_str = json.dumps(data, ensure_ascii=False, indent=2)
print(json_str)
```

--

### json与jsonl的相互转换

```python
import json

def convert_json_array_to_jsonl(input_path, output_path):
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)  # 读取整个数组

    with open(output_path, 'w', encoding='utf-8') as f:
        for item in data:
            json_line = json.dumps(item, ensure_ascii=False)
            f.write(json_line + '\n')

# 用法示例
convert_json_array_to_jsonl('input.json', 'output.jsonl')
```

```python
import json

def convert_jsonl_to_json_array(input_path, output_path):
    data = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():  # 跳过空行
                data.append(json.loads(line))

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# 用法示例
convert_jsonl_to_json_array('input.jsonl', 'output.json')
```


```python
import json
import os

def convert_json_and_jsonl(input_path, output_path):
    # 根据扩展名判断输入类型
    input_ext = os.path.splitext(input_path)[1].lower()
    output_ext = os.path.splitext(output_path)[1].lower()

    if input_ext == '.json' and output_ext == '.jsonl':
        # JSON 数组 → JSONL
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("输入 JSON 文件必须是数组格式")

        with open(output_path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

    elif input_ext == '.jsonl' and output_ext == '.json':
        # JSONL → JSON 数组
        data = []
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    else:
        raise ValueError("不支持的转换类型，请确保输入/输出扩展名正确（.json ↔ .jsonl）")

# 用法示例
# JSON → JSONL
# convert_json_and_jsonl('input.json', 'output.jsonl')

# JSONL → JSON
# convert_json_and_jsonl('input.jsonl', 'output.json')
```

