import os
import numpy as np
import cv2
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import view_points
from pyquaternion import Quaternion
from tqdm import tqdm

# ================= 配置区域 =================
# NuScenes 数据集根目录 (请确认容器内路径是否正确)
DATAROOT = '/workspace/w4d/data/nuscenes'
# 版本 (通常是 v1.0-trainval 或 v1.0-mini)
VERSION = 'v1.0-trainval' 
# 输出目录
OUT_DIR = '/workspace/w4d/data/depth'
# 目标尺寸 (Height, Width) - 必须匹配模型报错要求的尺寸
TARGET_H = 384
TARGET_W = 640
# ===========================================

def generate_depth_map(nusc, sample_data_token):
    # 1. 获取相机数据
    cam_sd = nusc.get('sample_data', sample_data_token)
    cam_calib = nusc.get('calibrated_sensor', cam_sd['calibrated_sensor_token'])
    cam_ego = nusc.get('ego_pose', cam_sd['ego_pose_token'])
    
    # 2. 获取对应的 Lidar 数据
    sample = nusc.get('sample', cam_sd['sample_token'])
    lidar_sd = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    lidar_calib = nusc.get('calibrated_sensor', lidar_sd['calibrated_sensor_token'])
    lidar_ego = nusc.get('ego_pose', lidar_sd['ego_pose_token'])
    
    # 3. 加载点云
    pcl_path = os.path.join(nusc.dataroot, lidar_sd['filename'])
    pc = LidarPointCloud.from_file(pcl_path)

    # 4. 坐标变换: Lidar -> Ego -> Global -> Ego(Cam) -> Cam
    # Lidar -> Ego
    pc.rotate(Quaternion(lidar_calib['rotation']).rotation_matrix)
    pc.translate(np.array(lidar_calib['translation']))
    
    # Ego -> Global
    pc.rotate(Quaternion(lidar_ego['rotation']).rotation_matrix)
    pc.translate(np.array(lidar_ego['translation']))
    
    # Global -> Ego(Cam)
    pc.translate(-np.array(cam_ego['translation']))
    pc.rotate(Quaternion(cam_ego['rotation']).rotation_matrix.T)
    
    # Ego(Cam) -> Cam
    pc.translate(-np.array(cam_calib['translation']))
    pc.rotate(Quaternion(cam_calib['rotation']).rotation_matrix.T)

    # 5. 投影到图像平面
    depths = pc.points[2, :]
    
    # 过滤掉相机后方的点
    mask = depths > 0.1
    pc.points = pc.points[:, mask]
    depths = depths[mask]
    
    # 获取相机内参
    intrinsic = np.array(cam_calib['camera_intrinsic'])
    points = view_points(pc.points[:3, :], intrinsic, normalize=True)
    
    # 6. 创建深度图 (原始尺寸 900x1600)
    # NuScenes 图片原始尺寸通常是 1600(W) x 900(H)
    orig_H, orig_W = 900, 1600
    depth_map = np.zeros((orig_H, orig_W), dtype=np.float32)
    
    # 将点填入深度图
    points_x = np.round(points[0, :]).astype(np.int32)
    points_y = np.round(points[1, :]).astype(np.int32)
    
    # 过滤掉落在图像外的点
    valid_mask = (points_x >= 0) & (points_x < orig_W) & (points_y >= 0) & (points_y < orig_H)
    points_x = points_x[valid_mask]
    points_y = points_y[valid_mask]
    depths = depths[valid_mask]
    
    # 填充深度 (如果有重复点落在同一像素，取最近的或覆盖，这里简单覆盖)
    # 注意：稀疏投影会有很多空洞，这是正常的
    depth_map[points_y, points_x] = depths

    # 7. 关键步骤：缩放到目标尺寸 (384, 640)
    # 使用最近邻插值 (INTER_NEAREST) 以保持深度值的物理意义，不要用双线性插值导致模糊
    resized_depth = cv2.resize(depth_map, (TARGET_W, TARGET_H), interpolation=cv2.INTER_NEAREST)
    
    return resized_depth

def main():
    if not os.path.exists(OUT_DIR):
        os.makedirs(OUT_DIR)
        
    print("Initializing NuScenes...")
    try:
        nusc = NuScenes(version=VERSION, dataroot=DATAROOT, verbose=True)
    except Exception as e:
        print(f"Error: 无法加载 NuScenes. 请检查路径 {DATAROOT} 是否正确挂载。")
        raise e

    print("Starting Depth Generation...")
    cameras = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 
               'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']

    # 遍历所有样本
    for sample in tqdm(nusc.sample):
        for cam_name in cameras:
            cam_token = sample['data'][cam_name]
            cam_data = nusc.get('sample_data', cam_token)
            
            # 获取文件名作为保存 ID
            # filename example: samples/CAM_FRONT/n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151603512404.jpg
            # 我们需要提取: n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151603512404
            file_name_full = cam_data['filename']
            file_name_base = os.path.splitext(os.path.basename(file_name_full))[0]
            
            save_path = os.path.join(OUT_DIR, file_name_base + '.npy')
            
            # 如果文件已存在，跳过 (支持断点续传)
            if os.path.exists(save_path):
                continue
                
            try:
                depth_map = generate_depth_map(nusc, cam_token)
                np.save(save_path, depth_map)
            except Exception as e:
                print(f"Failed to process {file_name_base}: {e}")

if __name__ == '__main__':
    main()