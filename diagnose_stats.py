import os
import numpy as np
import glob
from tqdm import tqdm
from collections import Counter

MASK_ROOT = "/workspace/w4d/data/nuscenes_semantic/samples"
SAMPLE_NUM = 200 # 检查200张够了
H, W = 900, 1600

# 你的映射表 (假设)
# 请检查这里是否缺了关键的大面积类别
ID_MAP = {
    0: "Background",
    1: "Car", 2: "Truck", 3: "Bus", 4: "Trailer", 5: "Construction_vehicle",
    6: "Pedestrian", 7: "Motorcycle", 8: "Bicycle",
    9: "Traffic_cone", 10: "Barrier",
    11: "Driveable_surface (Road)", 12: "Sidewalk", 
    13: "Terrain", 14: "Manmade (Building)", 15: "Vegetation"
}

def analyze_stats():
    files = glob.glob(os.path.join(MASK_ROOT, "**", "*.bin"), recursive=True)
    if len(files) > SAMPLE_NUM:
        files = files[:SAMPLE_NUM]
    
    total_counts = Counter()
    files_with_road = 0
    files_with_vegetation = 0

    print(f"Analyzing {len(files)} files...")

    for fpath in tqdm(files):
        try:
            mask = np.fromfile(fpath, dtype=np.uint8)
            unique_ids = np.unique(mask)
            
            # 统计出现的ID
            for uid in unique_ids:
                total_counts[uid] += 1
            
            # 检查是否有大面积背景类
            # 假设 11 是路，15 是树 (请根据你的实际映射修改)
            if 11 in unique_ids: files_with_road += 1
            if 15 in unique_ids: files_with_vegetation += 1
            
        except:
            pass

    print("\n" + "="*40)
    print("类别出现频率统计 (在多少张图中出现了该类别)")
    print("="*40)
    for uid, count in sorted(total_counts.items()):
        name = ID_MAP.get(uid, "Unknown")
        ratio = (count / len(files)) * 100
        print(f"ID {uid:2d} [{name}]: {ratio:.1f}%")
    
    print("-" * 40)
    print(f"Files containing Road (ID 11): {files_with_road}/{len(files)}")
    print(f"Files containing Veg  (ID 15): {files_with_vegetation}/{len(files)}")