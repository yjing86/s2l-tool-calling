# 第四轮补充实验：执行方案

**2026-12-07 起草 · 给执行者看的操作方案 · 目标：12/9 前出结果，12/10 写进报告，12/11 23:59 交**

12/7 执行记录：已从本机读回两套基模、4 个代理检查点、20 个历史适配器和 106,500 条历史预测，核验结果见[校验清单](../results/followup/round4-input-checks.json)。6 个已弃用的旧 Pod 均已删除。控制台只剩本轮 A40，运行总价约 $0.61/小时，启动后余额 $9.71。新机已通过 SSH 核验 GPU、CPython 3.12 和数据卷挂载。

**12/8 收尾。** 已完成预注册的五种子主比较和区分过滤与聚类作用的两个对照。25 个新推理批次、23,640 条新预测均已备份，75 份评分所需文件的 SHA-256 与服务器一致。另复用 5 批历史随机组预测。未跑原计划中其余 16 个推理批次和可选剂量实验。三组统计已[独立复核](../results/followup/round4-filter-controls.json)。结果回传后已停止并删除第四轮 Pod 和附带数据卷，全程未新增充值。

## 0. 背景与现状

前三轮结论：在 25% 和 10% 预算下，C（分字段 S2L）和 B（标准 S2L）都没有超过随机 A。事后审计给出的解释是：合成参考答案里约 4.6% 编造了用户没给的值，这些题的代理损失一直很高，聚成小簇，S2L 的等配额把它们整簇选走。一页摘要（11/30 已交）承诺在最终报告前检验这个解释。

本轮检验两件事：

1. **主实验**：先剔除代理最终损失最高的 10% 候选题，再做 C（记为 Cf）。同时对随机也做同样的过滤（记为 Af），用来区分"过滤本身有用"和"轨迹聚类有用"。
2. **剂量实验（可选，看预算）**：在干净的随机子集里掺入 12% 噪声题（N12），对照组掺入同样数量的干净难题（H12），基线是不掺（N0）。

**已经完成、不要改动的部分：**

| 内容 | 位置 | 状态 |
|---|---|---|
| 预注册 | `results/followup/round4-registration.json`，提交 `37fcea9` | 已推送，训练前冻结 |
| 选样脚本 | `scripts/select_round4.py` | 已运行，先逐一复现了全部历史 A/B/C 子集 |
| 新测试集脚本 | `scripts/reserve_round4_test.py` | 已运行，得到 576 道全新题（v3） |
| 输入打包脚本 | `scripts/register_round4.py` | 已运行 |
| Pod 上的执行脚本 | `scripts/run_round4.py` | 已在 A40 完成 10 次主实验训练，模型已冻结并在本机核验；推理回执见[实验日志](experiment-log.md#round-4-checkpoint-freeze-and-inference-restart-december-7-utc) |
| 打包好的输入（610 MB） | `local/followup/round4/inputs/` | 只在本机，不进 git |

`inputs/` 里有：候选池 `train.jsonl`、`reference-run.json`（训练命令模板）、`args.json`（提示模板参数）、`v2/`（1,500 题和已缓存的提示）、`v3/test.jsonl`（576 题）、`selection/<种子>/{Af,Cf,N0,N12,H12}.jsonl`、`legacy/`（20 个已有适配器：A/B/C/全池 × 种子 42–46）。

**更正：** 一页摘要写的是"在 2,076 组未用过的题上评估"。实际上 holdout-v2 已经用掉其中 1,500 组，真正全新的只有 576 组。报告里要按实际情况写（见第 8 节）。

## 1. 规则

- **预注册不能改。** 子集、阈值、种子、检验方法都以 `round4-registration.json` 为准。脚本会校验每个文件的 SHA-256，对不上就停下来报告，不要改哈希绕过去。
- **冻结后才能推理。** `run_round4.py` 先训练、写 `freeze-primary.json`，然后才生成预测。不要在冻结前看任何新模型的准确率。
- **不要按准确率挑检查点。** 每个模型用第一个跨过 3,005,228 个输入词元的检查点，脚本已经写死。
- **出错不要悄悄跳过。** 比如某道 v3 题在准备提示时报 "gold assistant output failed parser roundtrip"，要停下来报告，不能删题继续。
- **钱：** 账户余额约 $8.88（12/7，迁移计费前）。A40 每小时 $0.60，停着的盘每小时约 $0.04。主实验预计约 $4–5。每完成一个阶段记一次余额。**Pod 空闲时立刻 Stop。**
- **SSH 登录信息不写进仓库。** 仓库只发布汇总统计和哈希。

## 2. 机器

**先停掉正在迁移的 Pod。** 12/7 尝试启动旧 A40 时，原主机没有空闲 GPU，RunPod 自动迁移出 `thorough_white_macaw-migration-3`（ID `6m43hz8dkm75rn`）。它在整盘复制 50 GB 数据卷，大约每 75 秒 1%，要两个多小时，期间按 $0.60/小时计费。实验需要的东西本机都有，用不上旧盘。

1. 迁移目标 `migration-3` 已停止并删除，已通过控制台列表核验。12/7 用户另行确认，可以丢弃不再使用的旧卷，须先保存实验关键材料。其余旧 Pod 应按此授权逐台核对；新建的第四轮工作盘须保留到训练、推理、回传与校验全部结束。
2. 点 **Deploy** 开一台新 Pod：
   - GPU：**A40 × 1**，Secure Cloud（约 $0.59/小时）。没有 A40 时可选 RTX A6000 48GB（约 $0.69/小时），不要选更贵的卡。
   - 模板：RunPod PyTorch（Ubuntu 24.04、Python 3.12、CUDA 12.x）。`restore_gpu_envs.py` 要求 Linux x86_64 + CPython 3.12。
   - Volume Disk：**60 GB**（挂载在 `/workspace`），Container Disk 用默认值。
   - 勾选 SSH（"Start SSH terminal"/暴露 TCP 22 端口）。
   - 名字建议 `cs260d-round4`。
3. Pod 运行后打开 Connect，复制 "SSH over exposed TCP" 的 IP 和端口。本机密钥是 `~/.ssh/id_ed25519`，账户里已登记过，之前几轮用的就是它。
4. 连上后确认环境：

```bash
python3.12 --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h /workspace
```

新盘是空的，第 3 节的代码、输入和模型都要上传，第 4 节的两个环境都要安装。

## 3. 上传代码、输入和模型

在本机项目根目录：

```bash
export POD="root@<IP>"; export PORT=<端口>
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new"
git archive --format=tar HEAD | $SSH $POD "mkdir -p /workspace/r4/code && tar -x -C /workspace/r4/code"
rsync -az --info=progress2 -e "$SSH" local/followup/round4/inputs/ $POD:/workspace/r4/inputs/
```

模型（约 4 GB）必须上传，上传后在 Pod 上用 `sha256sum` 核对 `config.json`、`tokenizer.json` 和权重文件，与本机 `local/models/Qwen3.5-2B/` 一致。下面的 `<模型路径>` 就是 `/workspace/r4/models/Qwen3.5-2B`：

```bash
rsync -az --info=progress2 -e "$SSH" local/models/Qwen3.5-2B/ $POD:/workspace/r4/models/Qwen3.5-2B/
```

## 4. 环境

在 Pod 上（`docs/environment.md` 第 "Restart a training Pod" 节）：

```bash
cd /workspace/r4/code
python3 scripts/restore_gpu_envs.py --plan
python3 scripts/restore_gpu_envs.py --stage train   # 先装训练环境
python3 scripts/restore_gpu_envs.py --stage vllm    # 可以和训练并行装
```

两条命令输出的 JSON 里有解释器路径，下面记为 `$TRAIN_PY` 和 `$VLLM_PY`。环境默认装在 `/workspace/r4/code/local/envs/round2`（数据卷上，Stop 后保留）。每个环境大约 10–15 GB，60 GB 的盘够用；装之前 `--plan` 会报告所需空间。

## 5. 运行

先只训练（vLLM 环境还在装时也能跑）：

```bash
cd /workspace/r4/code/scripts
ARGS="--inputs /workspace/r4/inputs --out /workspace/r4/output --model <模型路径> --train-python $TRAIN_PY --eval-python $VLLM_PY"
nohup python3.12 -u run_round4.py $ARGS --train-only > /tmp/r4.log 2>&1 &
```

vLLM 环境验证通过后，再跑完整流程（已完成的阶段会校验后跳过）：

```bash
nohup python3.12 -u run_round4.py $ARGS > /tmp/r4.log 2>&1 &
```

主实验结束后，**如果余额还有 $4 以上**，加 `--dose` 再跑一次，跑剂量实验。余额不够就不跑，报告里写明。

**预计耗时（参考前几轮实测）：**

| 阶段 | 内容 | 时间 |
|---|---|---|
| 新 Pod 准备 | 上传约 4.6 GB + 装两个环境 | 约 20–40 分钟 |
| 准备 v3 提示 | 576 题 | 约 3 分钟 |
| 主实验训练 | Af、Cf × 5 个种子，每次约 16 分钟 | 约 2.7 小时 |
| 新模型推理 | 10 个模型 × (1,500 + 576 题) | 约 2.2 小时 |
| 已有模型推理 | 基座 + 20 个适配器，各 576 题 | 约 1.5 小时 |
| 剂量实验（可选） | 9 次训练 + 9 个模型 × 2,076 题 | 约 4.5 小时 |

**监控：**

```bash
tail -n 3 /tmp/r4.log
ls /workspace/r4/output/training /workspace/r4/output/predictions/*
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
tail -n 2 /workspace/r4/output/attempts/*/steps.jsonl
```

日志里应依次出现：`Verified prompts v3` → 10 次 `Verified fit` → `Frozen primary` → `Verified generation` × 41（新模型 20 次，已有模型 21 次）。训练步数大约 125–128 步。如果 GPU 利用率持续为 0、日志也不动超过 10 分钟，停下来检查，不要空烧钱。

## 6. 取回结果

在本机：

```bash
mkdir -p local/followup/round4/output
rsync -az -e "$SSH" --exclude '/attempts/' --exclude '*.pt' --exclude '*.pth' \
  --exclude 'train.swift.jsonl' --exclude 'training_args.bin' \
  $POD:/workspace/r4/output/ local/followup/round4/output/
```

核对：`freeze-primary.json` 的哈希、41 个 `metrics.json` 的 `count`（v2 为 1500，v3 为 576）。**取回并核对完立刻在控制台 Stop Pod。**

## 7. 分析（新写 `scripts/summarize_round4.py`）

输出 `results/followup/round4-results.json`，只放汇总数字和哈希，不放逐题预测。参考 `scripts/summarize_round3.py` 和 `scripts/round2_holdout_stats.py` 的写法。

1. **数据**：新模型的 v2 和 v3 预测在 `local/followup/round4/output/predictions/`。已有模型的 v2 预测是第二、三轮的结果：A/B/C 在 `local/runpod/repo/local/followup/round2/holdout-evaluation/predictions/`，全池种子 42 为 `full-s42-step125`，种子 43–46 在 `local/followup/round3/output/predictions/s{种子}-full25/`。合并后每个模型 2,076 题。
2. **主检验**：Cf − A，五个种子逐对相减，双侧配对 t 检验（自由度 4），报告均值、逐种子差值、种子 95% 区间和 p 值。再做 TOST 等效检验，等效区间为 ±1 个百分点。
3. **次要对比**：Cf − C、Af − A、Cf − Af、全池 − A。每个都报告种子区间和固定模型的请求组自助法区间（10,000 次，随机种子 260205，按 `group_id` 整组重抽）。
4. **只看 v3（576 道全新题）**：上面所有对比再算一遍，单独报告。
5. **机制指标**：
   - 复制率：模型预测里的字符串参数值，有多少原样出现在用户请求中（不区分大小写）。规则和 `claude/noise_vs_models.json` 那次分析一致。
   - 干净题准确率：用 `scripts/select_round4.py` 里的 `strict_noise` 规则标出测试题中参考答案有噪声的题，只在干净题上算准确率和上面的对比。
6. **剂量实验（如果跑了）**：N12 − N0、H12 − N0、N12 − H12，三个种子，只做描述性报告。
7. **子集组成**：Af、Cf 的噪声比例、干净难题比例、函数种类数，直接从 `local/followup/round4/selection/summary.json` 取。

## 8. 写进报告

报告源文件：`local/course/submission/source/report.tex`。编译：`cd local/course/submission/source && pdflatex -output-directory=../qa report.tex`（跑两遍），然后复制 `../qa/report.pdf` 到 `deliverables/report.pdf`。

1. 在第 6 节（post hoc audit）"A label-free filter" 一段之后，新增小节"Testing the explanation (Round 4)"：一张表（A、C、Af、Cf、全池在 2,076 题和 576 题上的准确率，以及 Cf−A、Af−A、Cf−C），一段结果，一段机制指标。剂量实验如果跑了，再加一小段。
2. 按结果选结论措辞（预注册里已写好对应关系）：
   - Cf 明显高于 A：过滤让轨迹选样在这份数据上有了收益。
   - Af 和 Cf 差不多、都高于 A：有用的是过滤本身，不是轨迹聚类。
   - Cf 不高于 A，复制率也没变：噪声解释错误或不完整，要如实写。
   - 都不显著：用 TOST 的结果说明差距能否排除在 ±1 个百分点以外，不要把"不显著"写成"相等"。
3. 同步修改摘要、引言贡献列表最后一条、结论里 "Our next experiments…" 那段（改成已完成，并写明还没做的部分）。
4. 第 4 节测试集描述里加上 576 道全新题，并更正"约 2,000 道未用过的题"的说法。
5. **所有数字从 `round4-results.json` 来**，不要手抄。写完后用 humanizer 再过一遍文字。

## 9. 提交

- 提交：`scripts/summarize_round4.py`、`results/followup/round4-results.json`、`deliverables/report.pdf`、本文件的更新。不要提交 `local/`、`260D_presentation guideline.pdf`、`claude/dataset_noise_examples.json`。
- 提交信息末尾加：`Co-Authored-By: ...`（按仓库惯例）。
- 删除旧 Pod 前核对关键材料的本地副本。公开仓库保存可发布的代码、结果汇总和校验信息，原始语料、逐题预测和模型权重保存在本地。

## 10. 监督检查点（我会逐项核对）

| # | 检查什么 | 怎么查 |
|---|---|---|
| 1 | 训练前没改预注册 | `git log results/followup/round4-registration.json` 只有 `37fcea9` |
| 2 | 10 个模型都在第一个跨过预算的步数停下 | 各 `training/*/completed.json` 的 `final_step` 和 `steps.jsonl` |
| 3 | 冻结早于第一份新预测 | `freeze-primary.json` 的修改时间早于所有 `predictions/*/metrics.json` |
| 4 | 每个模型的题数正确 | v2 为 1,500、v3 为 576，题目 ID 集合相同 |
| 5 | 已有模型在 v2 上的准确率和第二、三轮报告的一致 | 例如 A 五个种子平均 55.19% |
| 6 | 统计口径和预注册一致 | 主检验是 Cf − A、双侧、自由度 4 |
| 7 | 报告里每个新数字都能在 `round4-results.json` 找到 | 逐个对照 |
| 8 | Pod 用完已经停掉 | 迁移目标已移除；第四轮 Pod 在回传验收后停止，记录余额 |
