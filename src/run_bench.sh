#!/bin/bash
# 20261207 补实验（回应老师反馈：多组 Benchmark + SOTA 横向对比），只用 3B。
#   A. 三个 HalLoc 子集（caption / instruct / vqa）都按同一流程：val 500 条（seed 0）定参数 → test 全部跑一次。
#   B. 对照条件补 SOTA 思路改造的检测分数：blank（灰图）、noimg（去图，M3ID 式点互信息）、vcd（加噪原图，VCD 式）。
# caption 的 other:4 / blank / noimg 已有结果，这里只补缺的条件，之后用 merge_runs.py 合并。
# 只产生逐 token 对数概率，不做评测；评测参数在 val 上冻结后才对 test 评测（见作业 README「补实验」节）。
# test 按样本分 4 片（--shard i/4），两张卡各跑两个进程，最后把各片拼起来。
# 在服务器作业目录下运行，JOBS 选要跑的段：
#   CUDA_VISIBLE_DEVICES=0 JOBS="val_caption test_caption:0/4 ..." nohup bash src/run_bench.sh > logs/bench_w0.log 2>&1 < /dev/null &
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4
MODEL=$HOME/models/Qwen2.5-VL-3B-Instruct
PY=.venv/bin/python
run() {  # run <输出目录> <子集> <切分> <条数> <对照> [分片]
    if [ -f "$1/run_summary.json" ]; then echo "跳过（已完成）$1"; return; fi
    echo "开始 $1 $(date '+%F %T')"
    $PY src/vig_score.py --model "$MODEL" --subset "$2" --split "$3" --n "$4" --seed 0 --controls "$5" \
        ${6:+--shard $6} --out "$1"
    echo "完成 $1 $(date '+%F %T')"
}
CTRL=other:4,blank,noimg,vcd
for J in $JOBS; do
    S=${J#*:}; S=${S/\//of}   # test_vqa:1/4 -> 1of4
    case $J in
        val_caption)    run results/20261207_dev_vcd_qwen25vl3b_caption_val500 caption val 500 vcd ;;
        val_instruct)   run results/20261207_dev_qwen25vl3b_instruct_val500 instruct val 500 $CTRL ;;
        val_vqa)        run results/20261207_dev_qwen25vl3b_vqa_val500 vqa val 500 $CTRL ;;
        test_caption:*) run results/20261207_test_ctrl_qwen25vl3b_caption_all/shard_$S caption test 0 blank,noimg,vcd ${J#*:} ;;
        test_instruct:*) run results/20261207_test_qwen25vl3b_instruct_all/shard_$S instruct test 0 $CTRL ${J#*:} ;;
        test_vqa:*)     run results/20261207_test_qwen25vl3b_vqa_all/shard_$S vqa test 0 $CTRL ${J#*:} ;;
        *) echo "未知段 $J"; exit 1 ;;
    esac
done
echo "结束 $(date '+%F %T')"
