# Quant4RISC Hardware-Aligned Fake Quantization

本仓库用于验证面向硬件方案的模型伪量化算法，并为后续逐比特量化后端共享 operator schema 和计算路径语义。

当前 fake-quant 后端使用浮点张量执行 quant-dequant：`round + clip` 生成逻辑 INT8 编码后立即反量化，Linear/Conv 统一使用 FP32 GEMM。FP16/BF16 pre-cast、FPCast、bias 和 epilogue 会真实模拟浮点舍入。真实 INT8/INT32 张量、partial sum、溢出和 bit-exact 属于后续逐比特后端。

## 已验证环境

本页参考结果于 2026-07-14 在以下环境产生：

| 组件 | 版本 |
| --- | --- |
| OS | Linux |
| GPU | NVIDIA A800-SXM4-80GB |
| NVIDIA Driver | 570.172.08 |
| Python | 3.10.19 |
| PyTorch | 2.6.0+cu124 |
| TorchVision | 0.21.0+cu124 |
| CUDA Runtime | 12.4 |
| cuDNN | 9.1.0 |
| NVIDIA `pytorch-quantization` | 2.1.2 |
| NumPy | 1.26.4 |
| PyYAML | 6.0.3 |
| Pillow | 12.0.0 |
| Ultralytics | 8.4.60 |

评测命令默认使用 Conda 环境名 `skw_starvla`，可以通过 `CONDA_ENV` 覆盖。

## 环境配置

初始化第三方子模块：

```bash
git submodule update --init --recursive
```

创建基础环境：

```bash
conda create -n skw_starvla python=3.10 -y
conda activate skw_starvla

python -m pip install \
  torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124

python -m pip install \
  numpy==1.26.4 pillow==12.0.0 pyyaml==6.0.3 \
  huggingface-hub safetensors tqdm

python -m pip install \
  pytorch-quantization==2.1.2 \
  --extra-index-url https://pypi.ngc.nvidia.com
```

安装本地模型依赖：

```bash
python -m pip install -e pytorch-image-models
python -m pip install -e segmentation_models.pytorch
python -m pip install -e ultralytics
```

确认关键依赖和 GPU：

```bash
conda run --no-capture-output -n skw_starvla python -c \
  "import torch, torchvision, pytorch_quantization; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

## 数据和模型

### L1/L2

L1/L2 使用脚本固定种子生成的合成输入，不需要下载数据集或 checkpoint。

### ImageNet 分类

模型：`resnet50.tv_in1k`，由 timm/Hugging Face Hub 加载预训练权重。

数据目录需要是 ImageFolder 格式：

```text
datasets/imagenet-1k/val/<class-name>/*.JPEG
```

本次本地目录包含 50,000 张图片；当前 class-map/evaluator 实际纳入 49,950 张，以下结果均使用相同的 49,950 张样本。

首次运行允许模型下载时，建议设置 Hugging Face token：

```bash
export HF_TOKEN=<your-token>
export HF_HOME=$PWD/models/hf_home
export TORCH_HOME=$PWD/models/torch_home
```

### COCO 目标检测

模型文件：

```text
models/ultralytics/yolo26n.pt
```

COCO val2017 目录：

```text
datasets/coco/images/val2017/
datasets/coco/labels/val2017/
datasets/coco/val2017.txt
```

本次使用完整 5,000 张 val2017。检测指标由 Ultralytics validator 计算。当前缺少 `datasets/coco/annotations/instances_val2017.json`，因此没有额外运行 `faster-coco-eval`，但 Ultralytics 的 Precision、Recall、mAP50 和 mAP50-95 均已完成。

## 运行方法

所有命令从仓库根目录执行。

### L1/L2 三后端

```bash
conda run --no-capture-output -n skw_starvla \
  python quant4risc5/scripts/evaluate_quantization_metrics.py \
  --output logs/Quantization_Metrics/full_all_backends.json
```

该脚本对比：

- FP32 reference
- NVIDIA `pytorch-quantization` PTQ
- 本框架 hardware-aligned W8A8 fake quant

### ResNet-50 FP32

```bash
CUDA_VISIBLE_DEVICES=0 \
BATCH_SIZE=128 WORKERS=4 DEVICE=cuda MODEL_DTYPE=fp32 \
RESULTS_FILE=logs/Image_Classification/full_resnet50_fp32.json \
scripts/run_image_eval.sh resnet50.tv_in1k all datasets/imagenet-1k/val
```

### ResNet-50 NVIDIA PTQ

```bash
CUDA_VISIBLE_DEVICES=0 \
BATCH_SIZE=128 WORKERS=4 DEVICE=cuda MODEL_DTYPE=fp32 \
CALIBRATION_BATCHES=10 \
RESULTS_FILE=logs/Image_Classification/full_resnet50_nvidia_ptq.json \
bash scripts/run_nvidia_quant_image_eval.sh \
  resnet50.tv_in1k all datasets/imagenet-1k/val
```

### ResNet-50 本框架 W8A8

```bash
CUDA_VISIBLE_DEVICES=0 \
BATCH_SIZE=128 WORKERS=4 DEVICE=cuda MODEL_DTYPE=fp32 \
CALIBRATION_BATCHES=10 \
QUANT_CONFIG=scripts/qconv_qlinear_w8a8_fake_quant.yaml \
RESULTS_FILE=logs/Image_Classification/full_resnet50_framework_w8a8.json \
scripts/run_quant_image_eval.sh \
  resnet50.tv_in1k all datasets/imagenet-1k/val
```

### YOLO26n FP32

```bash
CUDA_VISIBLE_DEVICES=0 \
conda run --no-capture-output -n skw_starvla \
  python quant4risc5/scripts/evaluate_object_detection.py \
  --model yolo26n.pt \
  --data ultralytics/ultralytics/cfg/datasets/coco.yaml \
  --mode all --batch-size 32 --workers 4 \
  --device cuda --model-dtype fp32 \
  --results-format json \
  --results-file logs/Object_Detection/full_yolo26n_fp32.json \
  --project logs/Object_Detection/ultralytics_runs \
  --name full_fp32
```

### YOLO26n NVIDIA PTQ

```bash
CUDA_VISIBLE_DEVICES=0 \
conda run --no-capture-output -n skw_starvla \
  python quant4risc5/scripts/evaluate_object_detection.py \
  --model yolo26n.pt \
  --data ultralytics/ultralytics/cfg/datasets/coco.yaml \
  --mode all --batch-size 32 --workers 4 \
  --device cuda --model-dtype fp32 \
  --quant-backend nvidia --calibration-batches 10 \
  --results-format json \
  --results-file logs/Object_Detection/full_yolo26n_nvidia_ptq.json \
  --project logs/Object_Detection/ultralytics_runs \
  --name full_nvidia_ptq
```

## 参考结果

### L1 QLinear

算子：`Linear(32,16)`。校准输入为 64 个标准正态样本；结果种子为 `20260713`。

| 后端 | 输入 | MSE | Cosine | SQNR (dB) | Max abs error |
| --- | --- | ---: | ---: | ---: | ---: |
| FP32 | Normal | 0 | 1.000000 | n/a | 0 |
| FP32 | Uniform | 0 | 1.000000 | n/a | 0 |
| FP32 | Boundary | 0 | 1.000000 | n/a | 0 |
| NVIDIA PTQ | Normal | 2.42396e-05 | 0.999963 | 41.2613 | 0.016915 |
| NVIDIA PTQ | Uniform | 3.62496e-05 | 0.999981 | 44.2052 | 0.019053 |
| NVIDIA PTQ | Boundary | 910.9604 | 0.843831 | 0.3411 | 59.4657 |
| 本框架 W8A8 | Normal | 6.82069e-05 | 0.999905 | 37.1621 | 0.120525 |
| 本框架 W8A8 | Uniform | 2.52755e-02 | 0.989016 | 16.1162 | 1.560301 |
| 本框架 W8A8 | Boundary | 921.6659 | 0.808813 | 0.2903 | 59.9063 |

Boundary 输入超过仅由正态校准数据确定的激活范围，因此发生预期饱和。

### L1 QConv

算子：`Conv2d(3,4,3,padding=1)`。

| 后端 | 输入 | MSE | Cosine | SQNR (dB) | Max abs error |
| --- | --- | ---: | ---: | ---: | ---: |
| FP32 | Normal | 0 | 1.000000 | n/a | 0 |
| FP32 | Uniform | 0 | 1.000000 | n/a | 0 |
| FP32 | Boundary | 0 | 1.000000 | n/a | 0 |
| NVIDIA PTQ | Normal | 2.35490e-05 | 0.999953 | 40.2218 | 0.018636 |
| NVIDIA PTQ | Uniform | 2.93898e-05 | 0.999981 | 44.1262 | 0.019716 |
| NVIDIA PTQ | Boundary | 452.1646 | 0.685369 | 0.3385 | 68.7596 |
| 本框架 W8A8 | Normal | 4.85490e-05 | 0.999902 | 37.0797 | 0.021312 |
| 本框架 W8A8 | Uniform | 9.72988e-04 | 0.999384 | 28.9271 | 0.655733 |
| 本框架 W8A8 | Boundary | 453.1874 | 0.686404 | 0.3287 | 68.8873 |

### L2 TinyMLP

模型：`TinyMLP(32,64,10)`。当前 L2 是固定种子的合成 block smoke，不是真实模型激活回放。

| 后端 | 层/输出 | MSE | KL divergence | Cosine | SQNR (dB) |
| --- | --- | ---: | ---: | ---: | ---: |
| FP32 | fc1 | 0 | 1.46683e-08 | 1.000000 | n/a |
| FP32 | fc2/output | 0 | 9.31323e-09 | 1.000000 | n/a |
| NVIDIA PTQ | fc1 | 2.09688e-05 | 1.07157e-05 | 0.999972 | 42.4680 |
| NVIDIA PTQ | fc2/output | 7.93154e-06 | 3.46079e-06 | 0.999922 | 38.0453 |
| 本框架 W8A8 | fc1 | 5.00730e-05 | 2.43138e-05 | 0.999932 | 38.6877 |
| 本框架 W8A8 | fc2/output | 1.32620e-05 | 5.65872e-06 | 0.999869 | 35.8128 |

### ImageNet ResNet-50 全量

统一设置：FP32 模型输入、`resnet50.tv_in1k`、49,950 个有效验证样本。两个量化后端均使用 10 个 calibration batches；当前没有单独指定 calibration dataset，因此校准样本来自同一 val loader 的前 10 个 batch。

| 后端 | Top-1 (%) | Top-5 (%) | Top-1 相对 FP | Top-5 相对 FP | 量化层 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 75.9680 | 92.7908 | 0 | 0 | 0 |
| NVIDIA PTQ | 75.6356 | 92.5746 | -0.3323 | -0.2162 | 54 |
| 本框架 W8A8 | 75.2292 | 92.4484 | -0.7387 | -0.3423 | 54 |

本框架的 53 个 Conv2d 和 1 个 Linear 均走 W8A8 fake quant；54 层全部是逻辑 INT8 输出、物理浮点输出，并统一使用 FP32 GEMM 仿真。

### COCO YOLO26n 全量

统一设置：FP32 模型输入、`yolo26n.pt`、COCO val2017 全部 5,000 张、`imgsz=640`。NVIDIA PTQ 使用 10 个 calibration batches。

| 后端 | Precision | Recall | mAP50 | mAP50-95 | 量化层 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 0.649859 | 0.506808 | 0.550019 | 0.395196 | 0 |
| NVIDIA PTQ | 0.635129 | 0.479925 | 0.521757 | 0.360383 | 102 |

本轮尚未运行本框架 W8A8 的 YOLO26n 全量结果，因此该表不提供本框架检测分数。

## 当前未统计项目

以下结果按本轮范围暂不统计：

- 本框架 W8A8 YOLO26n 全量检测
- 图像分割三后端
- 人脸识别三后端
- PPL、姿态估计和生成模型指标
- 逐比特后端 bit-exact 指标

L1/L2 当前未配置项目验收阈值，所以原始结果中的 acceptance 状态是 `not_evaluated`。bit-exact 明确标记为 `deferred_to_bitwise_backend`。

## 原始结果文件

```text
logs/Quantization_Metrics/full_all_backends.json
logs/Image_Classification/full_resnet50_fp32.json
logs/Image_Classification/full_resnet50_nvidia_ptq.json
logs/Image_Classification/full_resnet50_framework_w8a8.json
logs/Object_Detection/full_yolo26n_fp32.json
logs/Object_Detection/full_yolo26n_nvidia_ptq.json
```

`logs/` 默认不提交 Git。README 中的表格是当前可复现参考值，正式回归应重新运行命令并保留对应 JSON。
