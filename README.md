# 流式指代视频分割

中文 | [English](README_en.md)

给定一句自然语言和一段逐帧到达的视频，在每一帧上分割出这句话所指的目标，并且不能使用未来帧。

**当前状态：** 开发中。仓库里目前是一个不需要训练的基线，以及评测和查看它的工具。随时间累积证据、筛选追踪器的记忆、发现并纠正错误，这三部分都还没有实现。

## 基线的做法

把句子所指的那一类物体的每个实例都作为一条带编号的轨迹保留下来，再让视觉语言模型判断句子指的是哪几条。两个模型都是冻结的，没有任何训练。

1. **第一帧。** Qwen2.5-VL 读入句子和这一帧，给出一个表示物体类别的短语（如 "elephant"、"red car"）。
2. **每一帧。** SAM 3 按这个短语检测出所有实例，并追踪已知的实例。检测结果和已有轨迹的匹配由 `rvos.association` 完成，它替换了 SAM 3 自带的匹配步骤，使同一个物体始终保持同一个编号。
3. **每 8 帧。** 把当前帧和之前的三帧（相隔 4 帧）交给 Qwen2.5-VL，每条轨迹都描了轮廓、标了编号，让它回答句子指的是哪些编号。
4. **输出。** 每一帧的掩码是最近一次被选中的轨迹的掩码之并。新的回答直接替换旧的回答。

整个流程是严格因果的：`rvos.streaming` 每次只把最新的一帧交给 SAM 3，其他帧它读不到。

## 结果

MeViS `valid_u`，从 907 条语句中随机抽取 150 条（随机种子 0）：

| 语句类型 | 条数 | J | F | J&F | 上限 J&F |
|---|---|---|---|---|---|
| 全部 | 150 | 0.544 | 0.603 | 0.573 | 0.833 |
| 指代一个目标 | 111 | 0.531 | 0.594 | 0.562 | 0.838 |
| 指代多个目标 | 31 | 0.597 | 0.655 | 0.626 | 0.773 |
| 没有目标 | 8 | 0.525 | 0.525 | 0.525 | 1.000 |

“上限”指：轨迹不变，事后对照标注挑出最吻合的那几条轨迹，能得到的分数。实际分数和上限之间的差距，丢在“选哪条轨迹”上，而不是分割或追踪上。

读这些数字时请注意：

- 分数按 MeViS 的标准计算：从第一帧起每一帧都计分，而标注是标注者看完整段视频后给出的。流式方法在前几帧无法知道后面才出现的信息。
- 视觉语言模型的回答对轨迹的画法很敏感。把轮廓线的宽度改动一个像素，在一个 24 条语句的子集上，多数语句的回答都发生了变化，J&F 变动约 0.03。
- 速度约为每帧 0.3 秒（单张 NVIDIA L40，两个模型在同一张卡上，显存约 24 GB）。

复现：

```bash
python scripts/evaluate_mevis.py \
    --split data/mevis/valid_u \
    --output outputs/valid_u_sample150/baseline \
    --sample 150
```

## 环境配置

见 [docs/setup.md](docs/setup.md)。

## 用法

对一段视频（视频文件或存放帧的目录）分割一句话所指的目标：

```bash
python scripts/segment_referring.py \
    --video data/mevis/valid_u/JPEGImages/d56a6ec78cfa \
    --sentence "The elephant facing us and then turning around to walk away." \
    --output outputs/elephant_turning
```

在 MeViS 上评测，生成 `scores.json`，其中有每条语句的分数、上限和视觉语言模型的每次回答：

```bash
python scripts/evaluate_mevis.py \
    --split data/mevis/valid_u --output outputs/valid_u_sample150/baseline --sample 150
```

把一次评测渲染成带标注的视频和一个网页。网页上能看到每条语句在每次提问时，视觉语言模型看到了什么、回答了什么：

```bash
python scripts/render_gallery.py \
    --split data/mevis/valid_u \
    --scores outputs/valid_u_sample150/baseline/scores.json \
    --output outputs/valid_u_sample150/baseline/gallery
```

只按一个短语追踪所有实例，不涉及句子：

```bash
python scripts/track_instances.py \
    --video third_party/sam3/assets/videos/bedroom.mp4 \
    --phrase "child" \
    --output outputs/bedroom_child
```

## 目录结构

```
scripts/       命令行入口和环境脚本
src/rvos/
    association.py    检测结果与轨迹的匹配
    sam3_model.py     换上了上述匹配步骤的 SAM 3
    streaming.py      逐帧驱动 SAM 3
    language.py       给视觉语言模型的提示词，以及对其回答的解析
    referring.py      基线流程
    metrics.py        J 和 F
    mevis.py          读取 MeViS 数据
    evaluation.py     每条语句的分数与上限，以及汇总
    rendering.py      带标注的视频
    video_io.py       视频读写
    visualization.py  在画面上绘制轨迹
tests/         单元测试
docs/          文档
```

## 测试

```bash
pytest
```

## 致谢

本项目基于 [SAM 3](https://github.com/facebookresearch/sam3)（SAM License）和 [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL)，在 [MeViS](https://github.com/henghuiding/MeViS)（CC BY-NC-SA 4.0）上评测。仓库中不包含它们的代码、权重或数据。
