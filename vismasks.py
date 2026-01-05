import os
import numpy as np
import glob
import cv2
from tqdm import tqdm

# ================= 配置区域 =================
# 刚刚生成的 .bin 文件根目录
MASK_ROOT = "/workspace/w4d/data/nuscenes_semantic/samples"
# 结果保存目录
OUTPUT_DIR = "./vis_w4d_check"
# 抽样检查数量
SAMPLE_NUM = 50

# 图片尺寸
H, W = 900, 1600

# ===========================================
# W4D 专属调色板 (ID -> BGR 颜色)
# 格式: {ID: (Blue, Green, Red)}
# ===========================================
COLOR_MAP = {
    0:  (0, 0, 0),       # Background (Black)
    
    # === 动态物体 (偏红/黄/蓝暖色系) ===
    4:  (255, 0, 0),     # Car (Blue)
    10: (0, 0, 255),     # Truck (Red)
    3:  (0, 255, 255),   # Bus (Yellow)
    9:  (0, 165, 255),   # Trailer (Orange)
    5:  (0, 255, 0),     # Construction (Green)
    7:  (255, 0, 255),   # Pedestrian (Magenta)
    6:  (255, 128, 0),   # Motorcycle (Cyan-ish)
    2:  (255, 255, 0),   # Bicycle (Cyan)
    8:  (128, 0, 128),   # Cone (Purple)
    1:  (128, 128, 128), # Barrier (Gray)

    # === 背景物体 (偏灰/绿/冷色系) ===
    11: (64, 64, 64),    # Road (Dark Gray) - 最重要的背景
    12: (128, 64, 64),   # Sidewalk (Brownish)
    13: (0, 100, 0),     # Terrain (Dark Green)
    14: (128, 128, 0),   # Building (Teal)
    15: (0, 128, 0)      # Vegetation (Green)
}

def apply_color_map(mask):
    """将单通道 ID mask 转换为 3 通道 BGR 图片"""
    vis = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    
    # 快速着色
    for uid, color in COLOR_MAP.items():
        vis[mask == uid] = color
        
    # 处理未定义 ID (异常值显示为白色，方便报错)
    defined_ids = list(COLOR_MAP.keys())
    mask_defined = np.isin(mask, defined_ids)
    vis[~mask_defined] = (255, 255, 255) 
    
    return vis

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    print(f"Scanning .bin files in {MASK_ROOT}...")
    files = glob.glob(os.path.join(MASK_ROOT, "**", "*.bin"), recursive=True)
    
    if len(files) == 0:
        print("❌ No .bin files found!")
        return
        
    # 随机抽样
    import random
    if len(files) > SAMPLE_NUM:
        files = random.sample(files, SAMPLE_NUM)
    
    print(f"Visualizing {len(files)} samples to {OUTPUT_DIR} ...")
    
    for fpath in tqdm(files):
        try:
            # 读取
            mask = np.fromfile(fpath, dtype=np.uint8)
            if mask.size != H * W:
                print(f"⚠️ Skip size mismatch: {mask.size}")
                continue
            mask = mask.reshape(H, W)
            
            # 着色
            vis_img = apply_color_map(mask)
            
            # 加文字说明 (左上角显示 ID 统计)
            unique_ids = np.unique(mask)
            text = f"IDs: {unique_ids}"
            cv2.putText(vis_img, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # 保存
            name = os.path.basename(fpath).replace(".bin", ".png")
            cv2.imwrite(os.path.join(OUTPUT_DIR, name), vis_img)
            
        except Exception as e:
            print(f"Error: {e}")

    print(f"\n✅ Done! Please check folder: {OUTPUT_DIR}")
    print("重点检查：")
    print("1. 路上应该是深灰色 (Road=11)")
    print("2. 车应该是蓝色 (Car=4)")
    print("3. 树应该是绿色 (Veg=15)")
    print("4. 如果看到大片白色，说明有非法 ID！")

if __name__ == "__main__":
    main()