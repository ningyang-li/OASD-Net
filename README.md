# OASD-Net

Official implementation of **OASD-Net: Order-Aligned Sampling-Decoupling Network for Lunar Landform Recognition**.

OASD-Net realizes target detection, instance segmentation, and semantic segmentation of lunar landforms (craters and lineaments) from digital orthophoto map (DOM) data.

## Requirements

- Linux
- Python >= 3.8 (developed with Python 3.12)
- PyTorch >= 2.0 (developed with PyTorch 2.5.1) and matching torchvision
- [Detectron2](https://github.com/facebookresearch/detectron2)
- `timm`, `opencv-python-headless`, `scipy`, `shapely`

## Installation

```bash
# detectron2
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'

# other dependencies
pip install timm opencv-python-headless scipy shapely

# CUDA kernel for MSDeformAttn (CUDA_HOME must be set)
cd oasd_net/modeling/pixel_decoder/ops
sh make.sh
# or: python setup.py build install

# parallel experts for MoS/MoD
cd ../moe
python setup.py install
```

> For RTX 50 series / RTX Pro 6000 GPUs (Blackwell architecture), modify
> `oasd_net/modeling/pixel_decoder/ops/src/cuda/ms_deform_attn_cuda.cu` first:
> in `ms_deform_attn_forward_cuda` and `ms_deform_attn_backward_cuda`, replace
> `AT_DISPATCH_FLOATING_TYPES(value.type(), ...)` with
> `AT_DISPATCH_FLOATING_TYPES(value.scalar_type(), ...)`.
> On other GPUs keep the original code.

## Dataset Preparation

Organize a dataset in COCO format under `datasets/<DATASET>/`:

```
datasets/<DATASET>/
├── train2017/                          # training images
├── val2017/                            # validation images
├── test2017/                           # evaluation images
└── annotations/
    ├── instances_sem_train2017.json    # instance annotations (COCO json)
    ├── instances_sem_val2017.json
    ├── instances_sem_test2017.json
    └── sem/
        ├── train2017/                  # semantic segmentation masks (png)
        └── val2017/
        └── test2017/
```

The dataset is selected through the environment variable `OASD_DATASET` (default `LU`), e.g. `ChangE`, `LU`, `LRO-L4`. Crater datasets use the class `crater` and lineament datasets (LRO-L4/LRO-L3/LRO-Catena) use the class `lineament`; this is handled automatically in `train_net.py`.


| Dataset | Config |
| --- | --- |
| ChangE | `configs/oasd_net_R50_e4_k1_task3_ChangE.yaml` |
| LU | `configs/oasd_net_R50_e4_k1_task3_LU.yaml` |
| LRO-L4 | `configs/oasd_net_R50_e4_k1_task3_LRO-L4.yaml` |

## Training

```bash
OASD_DATASET=LRO-L4 python train_net.py --num-gpus 2 \
    --config-file configs/oasd_net_R50_e4_k1_task3_LRO-L4.yaml
```


## Evaluation

```bash
OASD_DATASET=LRO-L4 python train_net.py --eval-only --num-gpus 2 \
    --config-file configs/oasd_net_R50_e4_k1_task3_LRO-L4.yaml \
    MODEL.WEIGHTS output/model_best.pth \
    OUTPUT_DIR output_vis
```

The evaluation reports COCO metrics for target detection (AP50, mAP, mAP-S/M/L, AR50) and instance segmentation (AP50, mAP, AR50), together with semantic segmentation metrics (mIoU, pAcc, Recall, Dice). Full results are written to `output_vis/inference/`.

## Prediction and Visualization

Set `DATASET` at the top of `predict.py`, then run:

```bash
python predict.py
```

The script loads `output/model_best.pth`, runs inference on `val2017`, and saves the predicted instance masks, bounding boxes, and semantic maps, along with the ground truth, to the `vis/` folder.

## License and Acknowledgement

This project is released under the Apache License 2.0. It is modified from [MaskDINO](https://github.com/IDEA-Research/MaskDINO) and [Mask2Former](https://github.com/facebookresearch/Mask2Former).
