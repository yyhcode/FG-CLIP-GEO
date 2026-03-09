#!/bin/bash

# ==============================================================================
# GeoText-1652 微调脚本 - 使用 FG-CLIP2-Base（含 Polar Spatial Loss）
# ==============================================================================
# 硬件: 2x NVIDIA 3090 (24GB each)
# 任务: 在 GeoText-1652 数据集上微调 FG-CLIP 模型
# 训练完成后自动评测 Recall@K (short + long)
# ==============================================================================

# ---------- 日志文件 ----------
OUTPUT_BASE="/home/YYH/GeoText/FG-CLIP-GEO/output"
TIMESTAMP=$(date +%Y%m%d_%H%M)
LOG_FILE="${OUTPUT_BASE}/finetune_${TIMESTAMP}.log"
mkdir -p "${OUTPUT_BASE}"
echo "日志文件: ${LOG_FILE}"
echo ""

# ---------- GPU 设置 ----------
export CUDA_VISIBLE_DEVICES=0,1
export NCCL_P2P_DISABLE=1

# ---------- 路径配置 ----------
MODEL_PATH="/home/data/yyh/data/fg-clip2-base"
TRAIN_DATA="/home/YYH/GeoText/data/train_fgclip_format_enriched_color_neg10.json"
IMAGE_ROOT="/home/YYH/GeoText/data/GeoText1652_Dataset/images"
TEST_FILE="/home/YYH/GeoText/data/GeoText1652_Dataset/test_24G_version.json"
OUTPUT_DIR="${OUTPUT_BASE}/geotext_finetune_${TIMESTAMP}"

# ---------- 训练参数 ----------
NUM_GPUS=2
BATCH_SIZE=256
GRADIENT_ACCUMULATION=2
LEARNING_RATE=2e-5
NUM_EPOCHS=18
WARMUP_RATIO=0.1
MAX_SEQ_LENGTH=196
SAVE_STEPS=500
LOGGING_STEPS=50

# ---------- 数据参数 ----------
MAX_NUM_PATCHES=576
BOX_IMAGE_SIZE=384

# ---------- 评测参数 ----------
EVAL_IMAGE_BATCH_SIZE=8
EVAL_TEXT_BATCH_SIZE=256

# ---------- 创建输出目录 ----------
mkdir -p "${OUTPUT_DIR}"

# ============================================================================
# 记录配置信息
# ============================================================================
{
echo "=============================================="
echo "GeoText-1652 微调训练 + 自动评测"
echo "=============================================="
echo "时间戳: ${TIMESTAMP}"
echo "模型: ${MODEL_PATH}"
echo "训练数据: ${TRAIN_DATA}"
echo "输出目录: ${OUTPUT_DIR}"
echo "GPU设备: ${CUDA_VISIBLE_DEVICES}"
echo "GPU数量: ${NUM_GPUS}"
echo "每卡批次: $((BATCH_SIZE / NUM_GPUS))"
echo "梯度累积: ${GRADIENT_ACCUMULATION}"
echo "有效批次: $((BATCH_SIZE * GRADIENT_ACCUMULATION))"
echo "学习率: ${LEARNING_RATE}"
echo "训练轮数: ${NUM_EPOCHS}"
echo "Spatial Loss: True (weight=0.5)"
echo "=============================================="
echo ""
} | tee -a "${LOG_FILE}"

# ============================================================================
# 阶段一：训练
# ============================================================================
cd "$(dirname "$0")/../.."

nohup torchrun --nproc_per_node=${NUM_GPUS} \
    --master_port=29501 \
    fgclip2/train/train_fgclip2.py \
    --model_name_or_path ${MODEL_PATH} \
    --base_model ${MODEL_PATH} \
    --loss_type reduce \
    --train_use_word_size ${NUM_GPUS} \
    --data_path ${TRAIN_DATA} \
    --image_folder ${IMAGE_ROOT} \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs ${NUM_EPOCHS} \
    --per_device_train_batch_size $((BATCH_SIZE / NUM_GPUS)) \
    --gradient_accumulation_steps ${GRADIENT_ACCUMULATION} \
    --learning_rate ${LEARNING_RATE} \
    --text_model_lr ${LEARNING_RATE} \
    --warmup_ratio ${WARMUP_RATIO} \
    --lr_scheduler_type "cosine" \
    --logging_steps ${LOGGING_STEPS} \
    --save_strategy "steps" \
    --save_steps ${SAVE_STEPS} \
    --save_total_limit 3 \
    --bf16 True \
    --tf32 True \
    --dataloader_num_workers 4 \
    --max_seq_length ${MAX_SEQ_LENGTH} \
    --max_num_patches ${MAX_NUM_PATCHES} \
    --box_image_size ${BOX_IMAGE_SIZE} \
    --add_box_loss True \
    --use_spatial_loss True \
    --spatial_loss_weight 0.5 \
    --naflex_train True \
    --freeze_backbone False \
    --freeze_mm_mlp_adapter False \
    --report_to "none" \
    --gradient_checkpointing True \
    --ddp_find_unused_parameters True \
    >> "${LOG_FILE}" 2>&1 &

TRAIN_PID=$!
echo "训练进程已启动，PID: ${TRAIN_PID}"
echo "使用以下命令查看日志: tail -f ${LOG_FILE}"
echo ""

wait ${TRAIN_PID}
TRAIN_EXIT_CODE=$?

{
echo ""
echo "=============================================="
if [ ${TRAIN_EXIT_CODE} -eq 0 ]; then
    echo "训练完成！退出码: 0"
else
    echo "训练失败！退出码: ${TRAIN_EXIT_CODE}"
    echo "跳过评测。"
    echo "=============================================="
    exit ${TRAIN_EXIT_CODE}
fi
echo "模型保存在: ${OUTPUT_DIR}"
echo "=============================================="
} | tee -a "${LOG_FILE}"

# ============================================================================
# 阶段二：自动评测（训练成功后）
# ============================================================================

# 评测函数：对指定模型路径运行 short + long 两种 walk_type
run_eval() {
    local EVAL_MODEL_PATH="$1"
    local EVAL_LABEL="$2"

    echo ""
    echo "=============================================="
    echo "评测: ${EVAL_LABEL}"
    echo "模型路径: ${EVAL_MODEL_PATH}"
    echo "=============================================="

    for WALK in short long; do
        if [ "${WALK}" = "short" ]; then
            MAX_LEN=64
        else
            MAX_LEN=196
        fi

        echo ""
        echo "--- walk_type=${WALK}  max_length=${MAX_LEN} ---"

        CUDA_VISIBLE_DEVICES=0 python -m fgclip2.eval.geotext_retrieval \
            --model-path "${EVAL_MODEL_PATH}" \
            --model-base "${MODEL_PATH}" \
            --test-file "${TEST_FILE}" \
            --image-root "${IMAGE_ROOT}" \
            --max-length ${MAX_LEN} \
            --walk-type ${WALK} \
            --image-batch-size ${EVAL_IMAGE_BATCH_SIZE} \
            --text-batch-size ${EVAL_TEXT_BATCH_SIZE} \
            --k-values 1 5 10 \
            --device cuda
    done

    echo ""
    echo "评测完成: ${EVAL_LABEL}"
    echo "=============================================="
}

# 所有评测输出同时写入日志文件和终端
{

# 评测 1：最终保存的模型（OUTPUT_DIR 根目录）
if [ -f "${OUTPUT_DIR}/model.safetensors" ] || [ -f "${OUTPUT_DIR}/pytorch_model.bin" ]; then
    run_eval "${OUTPUT_DIR}" "最终模型 (${OUTPUT_DIR})"
fi

# 评测 2：最后一个 checkpoint
LAST_CHECKPOINT=$(ls -td ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | head -1)
if [ -n "${LAST_CHECKPOINT}" ] && [ -d "${LAST_CHECKPOINT}" ]; then
    # 如果 checkpoint 和最终模型不同，额外评测
    if [ "${LAST_CHECKPOINT}" != "${OUTPUT_DIR}" ]; then
        run_eval "${LAST_CHECKPOINT}" "最新Checkpoint (${LAST_CHECKPOINT})"
    fi
else
    echo "未找到 checkpoint，仅评测最终模型。"
fi

echo ""
echo "=============================================="
echo "全部完成！日志文件: ${LOG_FILE}"
echo "=============================================="

} 2>&1 | tee -a "${LOG_FILE}"

