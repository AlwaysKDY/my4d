# 1. 基础镜像 (保持不变)
FROM pytorch/pytorch:1.9.1-cuda11.1-cudnn8-devel

# 2. 系统依赖 (保持不变 -> 使用缓存)
RUN rm -f /etc/apt/sources.list.d/cuda.list /etc/apt/sources.list.d/nvidia-ml.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends git wget vim libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# 3. 工作目录 (保持不变 -> 使用缓存)
WORKDIR /workspace

# 4. MMCV 编译 (保持不变 -> 使用缓存 -> 瞬间完成)
RUN git clone https://github.com/open-mmlab/mmcv.git /tmp/mmcv && \
    cd /tmp/mmcv && \
    git checkout -b v1.4.0 v1.4.0 && \
    MMCV_WITH_OPS=1 pip install . && \
    cd /workspace && \
    rm -rf /tmp/mmcv
# ... (前面 1-4 步保持不变，Docker 会自动使用缓存) ...

# 5. [修改] 安装基础库
# 注意：不要升级 pip，直接使用 --use-deprecated=legacy-resolver
# timm==0.4.12 兼容性最好
RUN pip install mmdet==2.14.0 mmsegmentation==0.14.1 timm==0.4.12 --no-cache-dir --use-deprecated=legacy-resolver

# 6. [新增] 预先锁死“捣乱”的依赖包
# 直接指定版本，配合 legacy-resolver 使用
RUN pip install --no-cache-dir --use-deprecated=legacy-resolver \
    "attrs==19.3.0" \
    "jsonschema==3.2.0" \
    "importlib-metadata==4.13.0" \
    "zipp==3.15.0" \
    "pyrsistent==0.16.0"

# 7. [关键修复] 设置强制 CUDA 编译的环境变量
ENV FORCE_CUDA="1"
ENV TORCH_CUDA_ARCH_LIST="6.0 6.1 7.0 7.5 8.0 8.6+PTX"
ENV TORCH_NVCC_FLAGS="-Xfatbin -compress-all"

# 8. [重试] 安装 mmdetection3d
RUN git clone https://github.com/open-mmlab/mmdetection3d.git /workspace/mmdetection3d && \
    cd /workspace/mmdetection3d && \
    git checkout -f v0.17.1 && \
    pip install -e . --use-deprecated=legacy-resolver

# 9. 安装 World4Drive 的特定依赖
RUN pip install --no-cache-dir "shapely<2.0.0" "nuscenes-devkit==1.1.9" yapf==0.40.1 --use-deprecated=legacy-resolver

# 10. 环境变量设置
ENV PATH="/opt/conda/bin:$PATH"
WORKDIR /workspace/w4d