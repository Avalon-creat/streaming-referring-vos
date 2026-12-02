# MeViS 配对实验

样本清单见同目录 mevis12.json。按官方 valid_u 语句选了 12 个不同视频，每类 4 条单目标表达式，排除了先前的兔子视频。分组表示语句特征，尚未经过原视频人工复核。跑模型之前先看原视频，确认类别，并在可判定的 history 样本上填写从 0 开始的 last_evidence_frame（关键证据最后可见帧）。无法确认就保留 null。保存同一份清单供两组使用。每条的 phrase 是手动指定的粗类别，实验测量候选生成之后的决策表现。

在项目根目录运行：

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
conda activate rvos
python scripts/mevis_paired.py prepare
python scripts/mevis_paired.py run --model checkpoints/Qwen2.5-VL-7B-Instruct --output outputs/mevis12_7b
/root/venvs/rvos-qwen35/bin/python scripts/mevis_paired.py run --model checkpoints/Qwen3.5-9B --output outputs/mevis12_9b
python scripts/mevis_paired.py report --left outputs/mevis12_7b --right outputs/mevis12_9b
```

prepare 冻结 SAM 3 的标号图片、轨迹摘要及各帧候选对标注的 J/F；评分数据只在模型回答后使用。run 每个视频重置事件记忆。首帧及此后每 8 帧复核，每次看最近最多 8 张图，每视频分别跑 A（只选 ID）、B（选择并写事件、下轮清空）、C（选择并写事件、下轮读回）。三组共用同样的选择说明、图像和几何信息。每轮接受零或一个可见 ID。多选、非法编号和格式错误均单列 invalid，本轮输出空掩码。不做首帧全候选填充或额外模型回退。选择从当前帧持续到下轮，期间轨迹消失时输出空掩码。

输出目录内每视频一份 JSON。scores 给出整段和已标注尾段的 J/F/JF；decisions 保存模型原文、编号、候选、延迟、C 的有效事件和离线最佳轨迹。after 从标注帧的下一帧开始；outside_window 从首次输入已完全移除关键帧的判断时刻开始。缺失边界或有效尾段时指标留空。report 按视频等权汇总并给出组别、逐视频差值、胜平负及失败计数。耗时含模型调用和解码，不含 SAM 3；格式正确不代表事件事实正确。两模型的处理器和运行环境可能不同。

中断后重复原命令会跳过已经完成且配置匹配的视频。修改代码、模型、样本或缓存后使用新输出目录。使用不同 SAM 3 权重或不同数据集时请指定新的 --cache 路径。--plan 可传入清单的子集，先用 1 条冒烟，结果可复用到完整清单。对分歧视频可用子集在 9B run 上增加 --reference outputs/mevis12_7b 并指定新的 --output；额外 fixed 条件会重放 7B 在该轮之前写入的 C 历史，逐轮核验提示词哈希。对比 7B 的 scores.C 和这份结果的 scores.fixed。
