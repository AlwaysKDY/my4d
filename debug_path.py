import os
import numpy as np

# 你的目标路径
MASK_ROOT = "/workspace/w4d/data/nuscenes_semantic/samples"

def debug_basic():
    print(f"1. Checking Root Path: {MASK_ROOT}")
    if not os.path.exists(MASK_ROOT):
        print("❌ Error: Path does not exist! Check your mount or spelling.")
        return
    else:
        print("✅ Root path exists.")

    print("\n2. Listing first 5 subdirectories...")
    try:
        # 只列出第一层，不递归，防止卡死
        subdirs = os.listdir(MASK_ROOT)
        print(f"   Found {len(subdirs)} items in root.")
        print(f"   Examples: {subdirs[:5]}")
        
        if len(subdirs) == 0:
            print("❌ Error: Directory is empty!")
            return
            
        # 深入一层找一个 bin 文件
        first_scene = os.path.join(MASK_ROOT, subdirs[0])
        if os.path.isdir(first_scene):
            print(f"\n3. Checking inside first scene: {subdirs[0]}")
            files = os.listdir(first_scene)
            bin_files = [f for f in files if f.endswith('.bin')]
            print(f"   Found {len(bin_files)} .bin files.")
            
            if bin_files:
                target_file = os.path.join(first_scene, bin_files[0])
                print(f"\n4. Trying to read file: {target_file}")
                
                # 检查文件大小
                size = os.path.getsize(target_file)
                print(f"   File size: {size} bytes")
                
                if size == 0:
                    print("❌ CRITICAL: File is empty (0 bytes)! Generation failed.")
                else:
                    # 尝试读取内容
                    data = np.fromfile(target_file, dtype=np.uint8)
                    print(f"   Read success! Shape: {data.shape}")
                    print(f"   Unique values (Classes): {np.unique(data)}")
                    if len(np.unique(data)) <= 1:
                        print("⚠️ Warning: Only background detected (All values are same).")
            else:
                print("❌ No .bin files found in this scene.")
        
    except Exception as e:
        print(f"❌ System Error: {e}")

if __name__ == "__main__":
    debug_basic()