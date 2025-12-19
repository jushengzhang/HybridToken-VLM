#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python -m llava.eval.model_vqa_loader \
    --model-path ./checkpoints/llava-v1.5-7b_htc_vlm \
    --question-file ./playground/data/eval/MME/llava_mme.jsonl \
    --image-folder ./playground/data/eval/MME/MME_Benchmark_release_version \
    --answers-file ./playground/data/eval/MME/answers/llava-v1.5-7b_htc_vlm.jsonl \
    --voco_num 1 \
    --temperature 0 \
    --conv-mode vicuna_v1

cd ./playground/data/eval/MME

python convert_answer_to_mme.py --experiment llava-v1.5-7b_htc_vlm

cd eval_tool

python calculation.py --results_dir answers/llava-v1.5-7b_htc_vlm

