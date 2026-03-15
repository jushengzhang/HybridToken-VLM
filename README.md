# HybridToken-VLM: Hybrid Token Compression for Vision-Language Models

## CVPR 2026

[Jusheng Zhang](), [Xiaoyang Guo](), [Kaitong Cai](), [Qinhan Lv](), [Yijia Fan](), [Wenhao Chai](), [Jian Wang](), [Keze Wang]()

<p align="left">
  <a href='https://arxiv.org/abs/2512.08240'>
  <img src='https://img.shields.io/badge/Arxiv-2406.12275-A42C25?style=flat&logo=arXiv&logoColor=A42C25'></a> 
  <a href='https://arxiv.org/pdf/2512.08240'>
  <img src='https://img.shields.io/badge/Paper-PDF-purple?style=flat&logo=arXiv&logoColor=yellow'></a> 
</p>

## TL;DR

HTC-VLM is a hybrid token compression method that disentangles semantic anchors (discrete MGVQ tokens) from appearance (continuous ViT patch features) and compresses their hybrid representation into a single `<voco>` token. By preserving both high-level semantics and fine-grained details, HTC-VLM reduces token and compute costs while maintaining grounded visual understanding. It provides a practical path to scale vision–language models.

![pipeline](./assets/pipeline.png)

## Preparation

### Install

1. Clone this repository and navigate to HTC-VLM folder

```bash
git clone https://xxxx/HTC-VLM.git
cd HTC-VLM
```

2. Install Package

```Shell
conda create -n htc_vlm python=3.10 -y
conda activate htc_vlm
pip install --upgrade pip  # enable PEP 660 support
pip install -e .
```

3. Install additional packages for training cases

```
pip install -e ".[train]"
pip install flash-attn --no-build-isolation
cp HTC-VLM/llava/model/language_model/cache_py/modeling_attn_mask_utils.py /data/miniconda3/envs/htc_vlm/lib/python3.10/site-packages/transformers/modeling_attn_mask_utils.py
```

### Data and Pre-trained weights

HTC-VLM only requires visual instruction fine-tuning. Download the compatible LLaVA checkpoints (base LLM and projection layers) from the LLaVA model zoo: [MODEL_ZOO.md](https://github.com/haotian-liu/LLaVA/blob/main/docs/MODEL_ZOO.md). In addition, obtain the instruction-tuning annotations file [llava_v1_5_mix665k.json](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/blob/main/llava_v1_5_mix665k.json) and the images from the datasets listed below.

Also download the MGVQ checkpoint [mgvq_f16c32_g8.pt](https://huggingface.co/mkjia/MGVQ/blob/main/mgvq_f16c32_g8.pt) and place it at `llava/model/MGVQ/checkpoints/` .

- COCO: [train2017](http://images.cocodataset.org/zips/train2017.zip)
- GQA: [images](https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip)
- OCR-VQA: [download script](https://drive.google.com/drive/folders/1_GYPY5UkUy7HIcR0zq3ZCFgeZN7BAfm_?usp=sharing), we save all files as `.jpg`
- TextVQA: [train_val_images](https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip)
- VisualGenome: [part1](https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip), [part2](https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip)

After downloading all of them, organize the data as follows in `./playground/data`,

```
├── coco
│   └── train2017
├── gqa
│   └── images
├── ocr_vqa
│   └── images
├── textvqa
│   └── train_images
└── vg
    ├── VG_100K
    └── VG_100K_2
```

## Train

HTC-VLM is trained on 8 A100 GPUs (80GB each). If you have fewer GPUs available, decrease the `per_device_train_batch_size` and compensate by raising `gradient_accumulation_steps` so that the effective global batch size stays constant: `per_device_train_batch_size` × `gradient_accumulation_steps` × `num_gpus`.

To run vision instruction tuning on your setup, execute:

```
bash scripts/finetune.sh
```

## Evaluation

We evaluate visual understanding using the same protocols as LLaVA. For complete instructions on dataset preparation and testing procedures, see the LLaVA repository: [Evaluation.md](https://github.com/haotian-liu/LLaVA/blob/main/docs/Evaluation.md).

## Citation

If you find this work useful, please consider citing our paper:

```bash
@misc{zhang2025hybridtokenvlmhybridtokencompression,
      title={HybridToken-VLM: Hybrid Token Compression for Vision-Language Models}, 
      author={Jusheng Zhang and Xiaoyang Guo and Kaitong Cai and Qinhan Lv and Yijia Fan and Wenhao Chai and Jian Wang and Keze Wang},
      year={2025},
      eprint={2512.08240},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2512.08240}, 
}
```

## 

## Acknowledgement

- [LLaVA](https://github.com/haotian-liu/LLaVA), [VoCo-LLaMA](https://github.com/Yxxxb/VoCo-LLaMA): the projects we built upon and adapted from.
- [Vicuna](https://github.com/lm-sys/FastChat): our base model (Vicuna‑7B), which provides strong language capabilities.



