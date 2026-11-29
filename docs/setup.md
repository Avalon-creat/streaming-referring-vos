# 环境配置

中文 | [English](setup_en.md)

## 要求

- Linux，NVIDIA 显卡，显存至少 24 GB（开发时用的是 L40，48 GB）
- conda
- 能访问 GitHub（克隆时可以指定代理，见下）

## 安装

```bash
bash scripts/setup_env.sh
conda activate rvos
```

脚本会创建 Python 3.12 环境，安装 PyTorch 2.7.1，把 SAM 3 按固定的提交克隆到 `third_party/sam3` 并以可编辑方式安装，最后安装本项目。

如果只能通过代理访问 GitHub：

```bash
GIT_PROXY=http://127.0.0.1:1082 bash scripts/setup_env.sh
```

### 选哪个 PyTorch 版本

SAM 3 的 README 推荐 CUDA 12.6 及以上。一台机器能用的 CUDA 版本受显卡驱动限制，所以脚本默认安装 PyTorch 2.7.1 的 CUDA 11.8 版本，驱动版本在 520 以上即可使用。驱动较新时可以换成更新的版本：

```bash
TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash scripts/setup_env.sh
```

## 模型权重

### SAM 3

SAM 3 的权重以 SAM License 发布在 Hugging Face 的 `facebook/sam3` 仓库，需要申请访问权限。有权限的话，从那里下载 `sam3.pt` 放到 `checkpoints/`。否则可以从 ModelScope 的镜像下载同一个文件，脚本会校验文件的哈希值：

```bash
bash scripts/download_weights.sh
```

### Qwen2.5-VL

各脚本默认从 `checkpoints/Qwen2.5-VL-7B-Instruct` 读取 Qwen2.5-VL-7B-Instruct（约 17 GB）。从 ModelScope 下载：

```bash
pip install modelscope
modelscope download --model Qwen/Qwen2.5-VL-7B-Instruct \
    --local_dir checkpoints/Qwen2.5-VL-7B-Instruct
```

或从 Hugging Face 下载：

```bash
pip install huggingface_hub
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct \
    --local-dir checkpoints/Qwen2.5-VL-7B-Instruct
```

模型放在其他目录时，用各脚本的 `--vlm` 参数指定。

## 数据

MeViS 的 `valid_u` 部分（50 段带标注掩码的视频，CC BY-NC-SA 4.0）用下面的脚本下载到 `data/mevis/valid_u/`：

```bash
bash scripts/download_mevis.sh
```

无法直接访问 Hugging Face 时，把 `HF_ENDPOINT` 设为镜像地址，例如 `https://hf-mirror.com`。

## 目录

```
docs/          文档
scripts/       命令行入口和环境脚本
src/rvos/      Python 包
tests/         单元测试
third_party/   固定版本的外部代码（不进版本库）
checkpoints/   模型权重（不进版本库）
data/          数据集和测试视频（不进版本库）
outputs/       运行结果（不进版本库）
logs/          运行日志（不进版本库）
```
