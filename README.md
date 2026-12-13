# 流式指代视频分割｜SAM 3 + Qwen3.5-9B

给定一句自然语言和逐帧到达的视频，系统持续判断目标身份，并在每帧输出对应的分割掩码。比如“找出最后开始游动的鱼”，模型可以先保留多个候选，等动作出现后再确认目标，并把动作发生的时间和轨迹编号留给后续窗口。

**本分支在小组基线上加入了按对象组织的跨窗口记忆和异常触发复核。** 全量实验冻结 SAM 3 与 Qwen3.5-9B，无需针对 RVOS 额外训练。在原版 MeViS Valᵘ 的 793 条表达上，在线决策取得 **56.46 J&F**，固定历史的离线输出修复回放取得 **60.57 J&F**。

[核心代码](#核心代码) · [复现实验](#复现实验) · [评测结果](#评测结果) · [原始基线](docs/baseline.md) · [Baseline in English](README_en.md)

## 从视频帧到目标掩码

1. **确定候选类别。** Qwen3.5-9B 读取首帧和完整表达，提取供 SAM 3 检测的短语，如 `fish`。后续语义判断始终保留原句。
2. **逐帧积累证据。** SAM 3 输出每个实例的轨迹 ID 和掩码。程序逐帧记录可见性与掩码中心，按表达提供相对位置和运动统计。对比速度时使用共同可见的相邻帧。
3. **按对象读写记忆。** 每条表达独立从空历史开始。Qwen 读取最近至多 8 张编号图、轨迹统计及候选的历史事件，返回 `selected_ids` 和 `events`。每条事件包含对象 ID、观察描述和证据帧。程序检查证据帧及 ID 可见性、过滤重复记录。事件语义仍可能出错。
4. **从当前帧更新输出。** 多选取掩码并集，两次判断之间沿用 ID，掩码随跟踪逐帧更新。原始在线协议将合法空选与无效回答分开记录，两者都输出空掩码，无效回答不写入事件。

### 何时提前复核

常规判断固定在第 0、8、16、24…帧。中间遇到以下任一事件，可提前调用同一个 9B 模型。同帧多个原因合并成一次调用，常规时间表继续保留。

| 触发条件 | 处理 |
|---|---|
| 所选 ID 从可见变为消失 | 仍有候选时立即复核；没有候选时记录丢失状态 |
| 丢失期间有候选出现 | 原 ID 重现或新 ID 出现时重新评估 |
| 所选 ID 的相邻帧掩码 IoU 首次降至 ≤ 0.1 | 对每个连续可见的已选 ID 单独检测，持续低值期间避免重复触发 |

**案例 · 进出门洞的猴子**（视频 `3dde46eaaf53`，表达 `7`）。第 32 帧选中 [0, 1, 3]。第 34 帧，ID 3 的相邻帧掩码 IoU 降至 0，触发复核后只保留 [3]。第 34～39 帧的平均 J 为 0.811；在同一批候选上模拟沿用旧选择，平均 J 为 0.255。第 40 帧定期判断再次选中 [3]。触发只依赖预测掩码，真值用于事后计算 J。

全量评测先缓存逐帧生成的 SAM 轨迹，再按时间顺序运行选择器。例如第 16 帧只展示第 9～16 帧的图像，旧事件可通过记忆进入提示词。当前决策不会回写过去帧。这里的在线性指因果约束，端到端实时帧率尚未实测。

## 核心代码

| 想了解的问题 | 建议从这里读起 |
|---|---|
| 全量实验如何串联 | [启动脚本](scripts/run_mevis_table4.sh) → [四阶段评测入口](scripts/mevis_table4.py) |
| 如何生成候选和编号图 | [逐帧跟踪](src/rvos/streaming.py) · [标注与基线](src/rvos/referring.py) |
| 如何构建每次模型输入 | [run_video](scripts/mevis_backend_e2e.py) · [选择提示词与掩码并集](scripts/mevis_short_e2e.py) |
| 如何记录与读取事件 | [TrackMemory](src/rvos/memory.py) |
| 何时复核、如何验证选择 | [Schedule](scripts/mevis_trigger.py) · [read_selection](scripts/compare_qwen.py) |
| 如何对齐论文表 4 | [数据来源与协议](experiments/table4/README.md) · [校验脚本](scripts/table4_verify.py) · [评分函数](scripts/streamingrvos_metrics.py) |

## 复现实验

### 1. 准备环境和数据

在仓库根目录执行命令。全量实验使用单张 A800 80 GB。以下路径对应实际 AutoDL 配置。

- 按[环境说明](docs/setup.md)配置 Conda 环境 `rvos` 和 `checkpoints/sam3.pt`，用于跟踪和评分。
- 准备独立的 9B 环境，安装兼容 GPU 的 PyTorch、支持 `Qwen3_5ForConditionalGeneration` 的 Transformers、NumPy 和 Pillow。默认解释器为 `/root/venvs/rvos-qwen35/bin/python`，权重为 `/root/autodl-tmp/rvos/checkpoints/Qwen3.5-9B`。首帧短语和后续判断共用这份权重。下方一键命令假定两个环境和权重已就绪。
- 已有 `data/mevis/valid_u` 时直接校验。首次下载可运行 `bash scripts/download_mevis.sh`。该脚本获取 v2 文件，校验程序复用其中与原版一致的图像和掩码，另建 `data/mevis/table4_valid_u`，指向原版 793 条表达清单。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/table4_verify.py
/root/venvs/rvos-qwen35/bin/python scripts/mevis_table4.py inventory
```

预期校验 50 个视频、3,440 帧，列出 793 条表达和 6,547 次常规判断。额外复核次数由运行中的选择决定。

### 2. 运行全量在线评测

```bash
export TABLE4_OUTPUT=/root/autodl-tmp/rvos/mevis_table4_793_qwen35
bash scripts/run_mevis_table4.sh
```

启动脚本依次执行 `prepare`（提取短语）、`generate`（SAM 跟踪）、`select`（自主选择与复核）、`score`（对照真值评分）。其他机器可在启动脚本中调整解释器路径，并在各阶段统一传入 `--model` 和 `--sam3` 指定权重。

同一视频中短语相同的表达通过硬链接复用候选。中断后确认旧进程已退出，再用相同配置和输出目录重启。已完成的轨迹和判断可复用，评分中断需重新评分。更换模型、提示词或判断规则时请使用新输出目录。

| 输出目录中的文件 | 内容 |
|---|---|
| `report.json` | 全量汇总和逐表达得分 |
| `expressions/<视频>/<表达>/sample.json` | 原句与模型提取的短语 |
| `expressions/<视频>/<表达>/iou/<视频>/timeline.json` | 常规判断、触发原因、所选 ID 和耗时 |
| 同目录下的 `<帧号>.json` | 输入帧、提示词、原始回答和接受的事件 |
| `tracks/` | 编号图和压缩掩码，重算分数时需要保留 |

### 3. 可选：复现离线格式修复

以下脚本针对上述已完成的 793 条实验，依赖对应的原始回答和掩码。请在同一终端使用前面设置的 `PYTHONPATH` 和 `TABLE4_OUTPUT`。无需重新调用 Qwen。

```bash
conda run --no-capture-output -n rvos python scripts/rescore_format.py --out "$TABLE4_OUTPUT"
conda run --no-capture-output -n rvos python scripts/rescore_visibility.py --out "$TABLE4_OUTPUT"
```

第一步生成 `format_replay.json`。第二步从该文件继续处理截断回答和不可见 ID，生成 `visibility_replay.json`。第二步会核对原实验的修复数量，用于复查这批日志。模型环境或输出改变后，数量可能不同。

## 评测结果

按原版 MeViS Valᵘ 的全部表达评分。每条表达先对帧平均，再对表达等权平均。J 衡量区域重叠，F 衡量边界匹配，J&F 为二者均值，均采用百分制。

| 方法 | J | F | J&F |
|---|---:|---:|---:|
| StreamingRVOS-4B，表 4 公开预测复算 | 56.11 | 64.28 | 60.20 |
| 本组全链路 9B，在线决策 | 53.57 | 59.34 | **56.46** |
| 固定历史回放，补齐末尾右花括号 | 57.32 | 63.73 | 60.53 |
| 固定历史回放，进一步修复截断输出并过滤不可见 ID | 57.36 | 63.79 | **60.57** |

**为什么相差 4.12 分？** 8,205 次判断中，514 次未通过原始解析与可见性检查。补一个末尾右花括号就恢复了 451 次，贡献 4.07 分。进一步修复语法后，剩余 62 次选择含不可见 ID，其中 26 次保留部分合法 ID，36 次变为空选。回放沿用原来的事件历史和调用时刻，恢复的选择仅影响当次判断到下次判断前的掩码。修复规则接入在线流程后可能改变后续记忆与触发，仍需重新验证。

**记忆与复核是否运行？** 736 条表达曾读取当前视觉窗口之前的事件证据。1,658 次额外复核中，893 次保持原选择，680 次产生有效变化，85 次输出无效。要估计模块的独立收益，还需在相同表达上分别关闭历史回传和提前复核。

开发阶段使用过验证集中的 12 条表达。原始小组基线的 57.30 来自 v2 的 150 条随机样本，不能直接用来计算全量提升。完整历史配置及用法见[基线文档](docs/baseline.md)。

## 参考与致谢

本项目基于 [SAM 3](https://github.com/facebookresearch/sam3)、[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) 及 [MeViS](https://github.com/henghuiding/MeViS)。提前复核参考 [StreamingRVOS 的 OMCP 机制](https://github.com/wkzhang636/StreamingRVOS)，按本项目能获得的轨迹可见性与邻帧掩码设计触发条件。评分函数来源、数据版本和作者公开预测见[复核记录](experiments/table4/README.md)。
