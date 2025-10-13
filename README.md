# Dynamic Rank Adaptation for Vision-Language Models

The code of the paper [Dynamic Rank Adaptation for Vision-Language Models](https://arxiv.org/abs/2507.05668).

## Method

![DRA](./../../../../Users/Mobulan/Documents/Papers/DynamicRank/图像/DRA.jpg)

## Fast Start

1. Prepare the datasets following [CoOp](https://github.com/KaiyangZhou/CoOp/blob/main/DATASETS.md)
2. Change the data path in `setting.py`
3. Uncommet the dataset name in `train.py` Line 304-314
4. Run `python train.py`

## Acknowledgement

This repository is mainly based on [CoOp](https://github.com/KaiyangZhou/CoOp), [MMA](https://github.com/ZjjConan/VLM-MultiModalAdapter). Thanks for their great work!

## Citation

```latex
@article{wang2025dynamic,
  title={Dynamic Rank Adaptation for Vision-Language Models},
  author={Wang, Jiahui and Xu, Qin and Jiang, Bo and Luo, Bin},
  journal={arXiv preprint arXiv:2507.05668},
  year={2025}
}
```

