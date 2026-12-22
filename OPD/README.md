# 单 Teacher 搜索 OPD

在 SAR 根目录运行。依赖 TRL 1.20.0 和仓库的 `infer_beam_topk.SidPrefixTrie`。子类只改动 Student 的采样过程，Teacher 对相同轨迹打分，TRL 在生成位置计算全词表散度。默认使用 Reverse KL。此版本支持纯文本、单 Teacher、Transformers 采样。

## 输入

分别指定 Student 和 Teacher 的本地 SFT checkpoint。两者需要包含相同的 token 到 ID 映射，前缀树也要用这套 SID 词表构建。

用 `--data` 指定已经准备好的 OPD JSONL，每行包含 TRL 的 `prompt` 字段。对于 Qwen Instruct 推荐使用对话格式，保留实际任务的 system 和 user 消息，末尾不附标准答案。

```json
{"prompt":[{"role":"system","content":"你是小红书的智能助手。"},{"role":"user","content":"当前搜索词为上海旅游攻略。预测用户最可能交互的笔记语义 SID。"}]}
```

也可以用已经套好模板的字符串作为 `prompt`。直接读取文件，行数和重复请求保持不变。没有默认训练集，也不会从 SFT 数据自动构建 OPD 数据。

## 启动

先将下列环境变量设为实际路径，输出目录应为新目录或空目录。

```bash
sbatch OPD/train.slurm \
  --student "$STUDENT" --teacher "$TEACHER" \
  --data "$OPD_JSONL" --output-dir "$OUTPUT_DIR" \
  --prefix-cache /data/WindSigh/qilin/SAR/data/sid_prefix_cache_qwen3.npz
```

也可以在已分配 GPU 的环境使用 `python -m OPD.train` 加上相同参数。默认单卡 batch 32，学习率 5e-6，1 epoch，BF16，FlashAttention 2，梯度累积 1，关闭梯度检查点和 vLLM。每轮保存一次，最多保留两个 checkpoint，另存最终模型到 `final/`。

- `--max-steps 2 --batch-size 2` 可用于短跑验证，会更新 Student 并写入指定目录。
- `--no-trie` 替代 `--prefix-cache` 可对照 TRL 原生采样。此时允许提前 EOS 或产生非法 SID。
- `--beta` 取 0、0.5、1 分别对应 Forward KL、JSD、Reverse KL。`--temperature` 同时影响采样和损失。
- `--report-to swanlab` 开启日志，Slurm 脚本默认使用本地模式。默认不开启外部记录。
- 固定生成五个 SID token，未额外生成 EOS。TRL 的 `completions/clipped_ratio` 因而会显示 1，五个位置均参与蒸馏。约束仅作用于采样，KL 不做候选集掩码。

## CPU 测试

在已分配 CPU 的计算节点设置 `SID_STUDENT`、`SID_TEACHER` 指向两个本地分词器目录，`SID_CACHE` 指向缓存文件，然后执行 `python -m unittest -v OPD.test_opd`。测试使用随机初始化的微型 Qwen2 和合成 prompt，不读取 SFT 权重。未设置环境变量时只测试数据入口。
