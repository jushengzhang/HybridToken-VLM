#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python -m llava.eval.model_vqa_loader \
    --model-path ./checkpoints/llava-v1.5-7b_htc_vlm \
    --question-file ./playground/data/eval/pope/llava_pope_test.jsonl \
    --image-folder ./playground/data/coco/val2014 \
    --answers-file ./playground/data/eval/pope/answers/llava-v1.5-7b_htc_vlm.jsonl \
    --voco_num 1 \
    --temperature 0 \
    --conv-mode vicuna_v1

python llava/eval/eval_pope.py \
    --annotation-dir ./playground/data/eval/pope/coco \
    --question-file ./playground/data/eval/pope/llava_pope_test.jsonl \
    --result-file ./playground/data/eval/pope/answers/llava-v1.5-7b_htc_vlm.jsonl

