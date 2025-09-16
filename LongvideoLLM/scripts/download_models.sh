#!/bin/bash
# scripts/download_models.sh

# 创建模型存储目录 (使用 model_zoo)
mkdir -p ../model_zoo

# 下载 SmolVLM2 (我们仅使用其视觉部分)
echo "Downloading SmolVLM2-256M-Video-Instruct..."
modelscope download --model HuggingFaceTB/SmolVLM2-256M-Video-Instruct --local_dir ../model_zoo/SmolVLM2-256M-Video-Instruct

# 下载 Qwen3-0.6B (作为语言模型)
echo "Downloading Qwen3-0.6B..."
modelscope download --model Qwen/Qwen3-0.6B --local_dir ../model_zoo/Qwen3-0.6B

echo "All models downloaded successfully into 'model_zoo' directory!"