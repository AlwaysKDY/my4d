import os
import argparse
from collections import defaultdict

# 定义常见的图片格式，防止统计到 .json 或 .txt 等杂文件
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

def parse_args():
    parser = argparse.ArgumentParser(description="Recursively count files in directories")
    parser.add_argument("--root_dir", type=str, required=True, 
                        help="The root directory to scan")
    parser.add_argument("--only_images", action="store_true", 
                        help="If set, only count image files (.jpg, .png, etc.)")
    return parser.parse_args()

def main():
    args = parse_args()
    
    if not os.path.exists(args.root_dir):
        print(f"Error: Directory '{args.root_dir}' does not exist.")
        return

    print(f"Scanning directory: {args.root_dir} ...")
    if args.only_images:
        print(f"Filter: Only counting images {IMAGE_EXTENSIONS}")
    else:
        print("Filter: Counting ALL files")

    print("\n" + "="*80)
    print(f"{'Directory Path':<60} | {'Count'}")
    print("="*80)

    total_count = 0
    folder_counts = []

    # 1. 递归遍历
    for dirpath, dirnames, filenames in os.walk(args.root_dir):
        # 过滤文件
        if args.only_images:
            valid_files = [f for f in filenames if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS]
            count = len(valid_files)
        else:
            count = len(filenames)

        if count > 0:
            folder_counts.append((dirpath, count))
            total_count += count

    # 2. 排序输出 (按路径字母顺序，方便对比不同摄像头)
    folder_counts.sort(key=lambda x: x[0])

    for path, count in folder_counts:
        # 为了显示美观，如果路径太长可以截断，或者显示相对路径
        rel_path = os.path.relpath(path, args.root_dir)
        if rel_path == ".":
            display_path = os.path.basename(args.root_dir) + " (Root)"
        else:
            display_path = rel_path
            
        print(f"{display_path:<60} | {count}")

    print("="*80)
    print(f"Total Files Found: {total_count}")
    print("="*80)

if __name__ == "__main__":
    main()