#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python -m llava.eval.model_vqa_science \
    --model-path ./checkpoints/llava-v1.5-7b_htc_vlm \
    --question-file ./playground/data/eval/scienceqa/llava_test_CQM-A.json \
    --image-folder ./playground/data/eval/scienceqa/test \
    --answers-file ./playground/data/eval/scienceqa/answers/llava-v1.5-7b_htc_vlm.jsonl \
    --single-pred-prompt \
    --temperature 0 \
    --voco_num 1 \
    --conv-mode vicuna_v1

python llava/eval/eval_science_qa.py \
    --base-dir ./playground/data/eval/scienceqa \
    --result-file ./playground/data/eval/scienceqa/answers/llava-v1.5-7b_htc_vlm.jsonl \
    --output-file ./playground/data/eval/scienceqa/answers/llava-v1.5-7b_htc_vlm_output.jsonl \
    --output-result ./playground/data/eval/scienceqa/answers/llava-v1.5-7b_htc_vlm_result.json