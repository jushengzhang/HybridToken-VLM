#!/bin/bash
export CUDA_VISIBLE_DEVICES="0"

python -m llava.eval.model_vqa \
    --model-path ./checkpoints/llava-v1.5-7b_htc_vlm \
    --question-file ./playground/data/eval/mm-vet/llava-mm-vet.jsonl \
    --image-folder ./playground/data/eval/mm-vet/mm-vet/images \
    --answers-file ./playground/data/eval/mm-vet/answers/llava-v1.5-7b_htc_vlm.jsonl \
    --voco_num 1 \
    --temperature 0 \
    --conv-mode vicuna_v1

mkdir -p ./playground/data/eval/mm-vet/results

python scripts/convert_mmvet_for_eval.py \
    --src ./playground/data/eval/mm-vet/answers/llava-v1.5-7b_htc_vlm.jsonl \
    --dst ./playground/data/eval/mm-vet/results/llava-v1.5-7b_htc_vlm.json