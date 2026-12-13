# 环境配置

## 要求

- Linux，NVIDIA 显卡，全量评测使用 A800 80 GB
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


### Qwen3.5-9B 和 MeViS

请按[复现实验](../README.md#复现实验)准备独立的推理环境、模型权重与数据。
