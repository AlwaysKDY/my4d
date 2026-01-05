import os
import numpy as np
import glob
import random
from tqdm import tqdm
import matplotlib.pyplot as plt

# ================= 配置 =================
# Mask 数据根目录 (已修改为你指定的路径)
MASK_ROOT = "/workspace/w4d/data/nuscenes_semantic/samples"

# 可视化结果保存目录 (会在当前路径下自动创建)
OUTPUT_DIR = "./vis_samples"

# 抽样数量
SAMPLE_NUM = 500

# 图片尺寸 (nuScenes 标准)
H, W = 900, 1600

# 类别 ID 范围 (0-16)，用于设置固定的颜色映射范围，保证颜色一致
VMIN = 0
VMAX = 16
# =======================================

def visualize_samples():
    # 1. 准备输出目录
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")
    else:
        print(f"Output directory exists: {OUTPUT_DIR}")

    # 2. 搜集 .bin 文件
    print(f"Scanning files in {MASK_ROOT}...")
    files = glob.glob(os.path.join(MASK_ROOT, "**", "*.bin"), recursive=True)
    total_files = len(files)
    print(f"Total masks found: {total_files}")

    if total_files == 0:
        print("❌ No .bin files found! Check your path.")
        return

    # 3. 随机抽样
    if SAMPLE_NUM > total_files:
        sample_files = files
        print(f"Sample number ({SAMPLE_NUM}) > total files. Visualizing ALL {total_files} files.")
    else:
        sample_files = random.sample(files, SAMPLE_NUM)
        print(f"Randomly sampled {len(sample_files)} files for visualization.")

    print(f"Generating images in '{OUTPUT_DIR}' ...")

    # 4. 循环生成并保存
    success_count = 0
    for fpath in tqdm(sample_files):
        try:
            # 获取文件名 (不带后缀)，用于命名 PNG
            # 例如: xxx/CAM_FRONT.bin -> CAM_FRONT
            base_name = os.path.splitext(os.path.basename(fpath))[0]
            
            # 为了防止不同子目录下有重名文件 (如都有 CAM_FRONT)，
            # 我们可以加上其父目录的名字来区分
            parent_dir = os.path.basename(os.path.dirname(fpath))
            save_name = f"{parent_dir}_{base_name}.png"
            save_path = os.path.join(OUTPUT_DIR, save_name)

            # 读取 bin 文件 (注意类型，这里用 uint8 兼容 0-255)
            mask = np.fromfile(fpath, dtype=np.uint8)
            
            # 检查尺寸
            if mask.size != H * W:
                # 尝试自适应 (万一有些图不是这个尺寸)
                # print(f"Skipping {base_name}: size mismatch {mask.size} != {H*W}")
                continue
            
            mask = mask.reshape(H, W)

            # --- 保存图片 ---
            # 使用 plt.imsave 直接保存，速度快且自动应用伪彩色
            # cmap='jet': 典型的彩虹色，0是深蓝背景，其他值颜色不同
            # vmin/vmax: 锁定颜色范围，确保 class 1 在所有图里颜色一样
            plt.imsave(save_path, mask, cmap='jet', vmin=VMIN, vmax=VMAX)
            
            success_count += 1

        except Exception as e:
            print(f"Error processing {fpath}: {e}")

    print("\n" + "="*40)
    print(f"Done! Saved {success_count} images to: {os.path.abspath(OUTPUT_DIR)}")
    print("="*40)
    print("Please check the images to ensure no 'all-black' or 'noisy' results.")

if __name__ == "__main__":
    visualize_samples()