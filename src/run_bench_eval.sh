#!/bin/bash
# 20261207 补实验的评测（run_bench.sh 跑完之后）。分两步，第二步之前先把协议文件的 SHA-256 记进作业 README：
#   STEP=fit   bash src/run_bench_eval.sh   # 合并 val 结果、评测到词、在 val 上冻结阈值和标准化常数 → results/final/protocol_20261207.json
#   STEP=apply bash src/run_bench_eval.sh   # 拼接 test 分片、合并、按冻结协议在 test 上评测 → results/final/bench_test_*.json
# 原来的 protocol_20261118.json 不动；caption 的 ★VIG×4 在新协议里会重新拟合一次，阈值应与旧协议完全相同（作为核对）。
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}  # 服务器 venv 没有 pandas 时：PY="$HOME/.local/bin/uv run --no-project --python .venv/bin/python --with pandas python"
P=results/final/protocol_20261207.json
R=results/20261207
METHODS="vig4:vig_other4@max nll:nll@max entropy:entropy@max gray:vig_blank@max noimg:vig_noimg@max vcd:vig_vcd@max combo:z:nll@max+vig_other4@max"

evalw() { for L in official core; do $PY src/eval_words.py "$1" --labels $L > "$1/eval_$L.txt"; done; }

cat_shards() {  # 把 <目录>/shard_*/scores.jsonl 拼成 <目录>/scores.jsonl
    local d=$1
    [ -f "$d/scores.jsonl" ] && return
    for s in "$d"/shard_*; do [ -f "$s/run_summary.json" ] || { echo "$s 没跑完"; exit 1; }; done
    cat "$d"/shard_*/scores.jsonl > "$d/scores.jsonl"
    $PY - "$d" <<'EOF'
import json, sys, glob
d = sys.argv[1]
ss = [json.load(open(f)) for f in sorted(glob.glob(f"{d}/shard_*/run_summary.json"))]
out = {"n_total": sum(s["n_total"] for s in ss), "n_skipped_tokenize_mismatch": sum(s["n_skipped_tokenize_mismatch"] for s in ss),
       "seconds_max_shard": max(s["seconds"] for s in ss), "seconds_sum": round(sum(s["seconds"] for s in ss), 1),
       "n_shards": len(ss), "gpu": ss[0]["gpu"]}
json.dump(out, open(f"{d}/run_summary.json", "w"), ensure_ascii=False, indent=1)
print(d, out)
EOF
}

if [ "$STEP" = fit ]; then
    V=${R}_dev_merged_qwen25vl3b_caption_val500
    [ -f $V/scores.jsonl ] || $PY src/merge_runs.py --out $V --base results/20261117_dev_multi_qwen25vl3b_val500 \
        --take results/20261117_dev_qwen25vl3b_val500:blank,noimg --take ${R}_dev_vcd_qwen25vl3b_caption_val500:vcd
    declare -A VAL=([caption]=$V [instruct]=${R}_dev_qwen25vl3b_instruct_val500 [vqa]=${R}_dev_qwen25vl3b_vqa_val500)
    for B in caption instruct vqa; do
        evalw ${VAL[$B]}
        for M in $METHODS; do
            $PY src/final_eval.py fit --method ${B}_${M%%:*} --run ${VAL[$B]} --score "${M#*:}" --protocol $P
        done
    done
    sha256sum $P
elif [ "$STEP" = apply ]; then
    for d in ${R}_test_ctrl_qwen25vl3b_caption_all ${R}_test_qwen25vl3b_instruct_all ${R}_test_qwen25vl3b_vqa_all; do cat_shards $d; done
    T=${R}_test_merged_qwen25vl3b_caption_all
    [ -f $T/scores.jsonl ] || $PY src/merge_runs.py --out $T --base results/20261118_test_qwen25vl3b_caption_all \
        --take ${R}_test_ctrl_qwen25vl3b_caption_all:blank,noimg,vcd
    declare -A TEST=([caption]=$T [instruct]=${R}_test_qwen25vl3b_instruct_all [vqa]=${R}_test_qwen25vl3b_vqa_all)
    sha256sum $P
    for B in caption instruct vqa; do
        evalw ${TEST[$B]}
        for M in $METHODS; do
            $PY src/final_eval.py apply --method ${B}_${M%%:*} --run ${TEST[$B]} --protocol $P --out results/final/bench_test
        done
    done
fi
