import os

# 要寻找的目标字符串
TARGET_CLASS = "LoadMultiMaskFromFiles"
SEARCH_DIR = "."  # 当前目录

print(f"🔍 正在搜索 '{TARGET_CLASS}' ...")
print("-" * 60)

found = False
for root, dirs, files in os.walk(SEARCH_DIR):
    # 忽略隐藏目录和构建目录
    if ".git" in root or "build" in root or "egg-info" in root:
        continue
        
    for file in files:
        if file.endswith(".py"):
            full_path = os.path.join(root, file)
            try:
                with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:
                    lines = f.readlines()
                    for idx, line in enumerate(lines):
                        if TARGET_CLASS in line:
                            print(f"✅ 找到了！")
                            print(f"📂 文件路径: {os.path.abspath(full_path)}")
                            print(f"🔢 行号: {idx + 1}")
                            print("-" * 60)
                            found = True
            except Exception as e:
                pass

if not found:
    print("❌ 在当前项目目录中未找到该类的定义。")
    print("👉 这意味着代码正在使用安装在 python 环境里的 'mmdet3d' 库中的原生类。")