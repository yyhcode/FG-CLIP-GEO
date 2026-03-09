#!/bin/bash

# ==============================================================================
# GeoText-1652 独立评测脚本
# ==============================================================================
# 用途: 单独评测已训练的模型checkpoint
# 使用: 修改下方参数配置区域，然后运行脚本
# ==============================================================================

# ---------- 日志文件 ----------
# 自动生成带时间戳的 log 文件，stdout + stderr 同时写入文件并显示在终端
OUTPUT_BASE="/home/YYH/GeoText/FG-CLIP-GEO/output"
LOG_FILE="${OUTPUT_BASE}/eval_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "日志文件: ${LOG_FILE}"
echo ""

# ==============================================================================
# 参数配置区域 - 请根据实际情况修改以下参数
# ==============================================================================

# ---------- GPU 设置 ----------
export CUDA_VISIBLE_DEVICES=0,1

# ---------- 模型路径配置 ----------
# Base模型路径（用于加载tokenizer和image processor）
MODEL_BASE="/home/data/yyh/data/fg-clip2-base"

# Checkpoint路径（要评测的模型checkpoint）
# 示例: "/home/YYH/GeoText/FG-CLIP-GEO/output/geotext_finetune_20260304_1619/checkpoint-6000"
# 请根据实际训练输出修改此路径
CHECKPOINT_PATH="/home/YYH/GeoText/FG-CLIP-GEO/output/geotext_finetune_20260304_1619/checkpoint-1800"

# ---------- 数据路径配置 ----------
# 测试文件路径（可选择 test_24G_version.json 或 test_951_version.json）
TEST_FILE="/home/YYH/GeoText/data/GeoText1652_Dataset/test_24G_version.json"

# 图像根目录
IMAGE_ROOT="/home/YYH/GeoText/data/GeoText1652_Dataset/images"

# ---------- 评测参数配置 ----------
MAX_LENGTH=64              # 文本最大长度 (64 for short, 196 for long captions)
WALK_TYPE="short"          # FG-CLIP walk类型: 'short' 或 'long'
IMAGE_BATCH_SIZE=8         # 图像批次大小（根据GPU内存调整）
TEXT_BATCH_SIZE=256        # 文本批次大小
K_VALUES="1 5 10"          # Recall@K 值

# ---------- 工作目录 ----------
WORK_DIR="/home/YYH/GeoText/FG-CLIP-GEO"

# ==============================================================================
# 参数检查和验证
# ==============================================================================

echo "=============================================="
echo "GeoText-1652 独立评测"
echo "=============================================="
echo ""

# 检查CHECKPOINT_PATH是否已设置
if [ -z "${CHECKPOINT_PATH}" ]; then
    echo "错误: CHECKPOINT_PATH 未设置！"
    echo "请在脚本中设置 CHECKPOINT_PATH 变量"
    exit 1
fi

# 检查checkpoint目录是否存在
if [ ! -d "${CHECKPOINT_PATH}" ]; then
    echo "错误: Checkpoint目录不存在: ${CHECKPOINT_PATH}"
    exit 1
fi

# 检查base模型路径是否存在
if [ ! -d "${MODEL_BASE}" ]; then
    echo "错误: Base模型目录不存在: ${MODEL_BASE}"
    exit 1
fi

# 检查测试文件是否存在
if [ ! -f "${TEST_FILE}" ]; then
    echo "错误: 测试文件不存在: ${TEST_FILE}"
    exit 1
fi

# 检查图像根目录是否存在
if [ ! -d "${IMAGE_ROOT}" ]; then
    echo "错误: 图像根目录不存在: ${IMAGE_ROOT}"
    exit 1
fi

# 显示配置信息
echo "配置信息:"
echo "  Checkpoint: ${CHECKPOINT_PATH}"
echo "  Base Model: ${MODEL_BASE}"
echo "  Test File: ${TEST_FILE}"
echo "  Image Root: ${IMAGE_ROOT}"
echo "  GPU Devices: ${CUDA_VISIBLE_DEVICES}"
echo "  Max Length: ${MAX_LENGTH}"
echo "  Walk Type: ${WALK_TYPE}"
echo "  Image Batch Size: ${IMAGE_BATCH_SIZE}"
echo "  Text Batch Size: ${TEXT_BATCH_SIZE}"
echo "  K Values: ${K_VALUES}"
echo "=============================================="
echo ""

# ==============================================================================
# 运行评测
# ==============================================================================

# 切换到工作目录
cd "${WORK_DIR}" || {
    echo "错误: 无法切换到工作目录: ${WORK_DIR}"
    exit 1
}

echo "开始评测..."
echo ""

python -m fgclip2.eval.geotext_retrieval \
    --model-path ${CHECKPOINT_PATH} \
    --model-base ${MODEL_BASE} \
    --test-file ${TEST_FILE} \
    --image-root ${IMAGE_ROOT} \
    --max-length ${MAX_LENGTH} \
    --walk-type ${WALK_TYPE} \
    --image-batch-size ${IMAGE_BATCH_SIZE} \
    --text-batch-size ${TEXT_BATCH_SIZE} \
    --k-values ${K_VALUES} \
    --device cuda

echo ""
echo "=============================================="
echo "评测完成！"
echo "结果保存在: ${CHECKPOINT_PATH}/geotext_results.txt"
echo "日志文件: ${LOG_FILE}"
echo "=============================================="