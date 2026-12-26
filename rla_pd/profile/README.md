# Qwen3-8B 单卡校准与八卡配比预测

我们在单张海光 BW1000 DCU（gfx936）上测量 Qwen3-8B 的 Prefill 和 Decode 耗时，结合多对一传输带宽，估算 2P6D 到 6P2D 五种配比的稳态吞吐上限。校准环境为 SGLang 0.5.18、Torch 2.11、FP16、TP=1，page size 64，关闭 CUDA Graph。

## 选型

主情景假设 Prefill 批大小为 1，每个 Decode 实例同时处理 8 条请求。每种负载下，先将各配比的预测吞吐除以该负载的最佳预测吞吐，再对六种负载的相对值取等权几何平均。[综合得分](../results/profile/scores.csv)最高的是 2P6D（91.86%），3P5D 得分为 88.55%。这一分数只衡量相对容量，不能解释为 DCU 利用率。

本项目重点测试 ToolAgent 和合成长输入负载。2P6D 在两者上均受 Prefill 限制。把一张卡从 Decode 调给 Prefill 后，**3P5D 在两种目标负载的[预测排名](../results/profile/ranking.csv)中均为第一**，因此在线路由实验固定采用 3P5D。

### 仅用历史窗口复核

最初的 ToolAgent 容量估算使用全部 21,073 条有效记录，覆盖了后续验证和测试窗口。为检查选型对这些窗口的依赖，我们在实验后另做了[历史窗口复核](../results/profile/toolagent-history.csv)。按[预测器的时间切分点](../routing/rla.py#L10-L18)，只保留时间戳早于 2,214 秒的 12,633 条有效记录，保持单卡延迟曲线、通信带宽和批大小不变。

| 配比 | 全量预测（请求/秒） | 历史窗口预测（请求/秒） | 两次排名 |
|---|---:|---:|---:|
| 2P6D | 4.729 | 4.722 | 3 |
| **3P5D** | **6.414** | **6.422** | **1** |
| 4P4D | 5.131 | 5.137 | 2 |
| 5P3D | 3.848 | 3.853 | 4 |
| 6P2D | 2.566 | 2.569 | 5 |

两个窗口的排名一致。表中数值均为离线模型估算。在线实验只测试了 3P5D，实测指标见[主实验结果](../../README.md#实测结果)。

## 数据与算法

- [hardware.json](../results/profile/hardware.json) 记录设备事件计时。GEMM 以 2n³ 计算浮点操作数，拷贝带宽以两倍缓冲区字节数除以耗时。用两种规模中更高的中位吞吐作 Roofline 的参考速率。
- [samples.jsonl](../results/profile/samples.jsonl) 包含 156 轮 one_batch 计时。39 个组合各舍弃第 1 轮，取后 3 轮中位数。每轮 Prefill 生成首 token，Decode 测 32 步。批大小为 1、4、8、16、32、64，输入长度为 128 到 15,872。48 个候选组合中 9 个超出预设 KV 池（139,264 tokens），未跑。[校准表](../results/profile/calibration.csv)的 P 和 D 以整批毫秒为单位，range_pct 为后三轮极差除以中位数。理论参考列采用因果注意力和权重流量的近似模型，配比预测直接使用实测延迟曲线。
- [predict.py](predict.py) 按长度线性插值。Prefill 以整批时间除以批大小。Decode 以平均上下文位置的步延迟乘输出长度减一，再除以批大小。输入长度低于最小测试点时采用最小点的测量值，高于最大点不超过 5% 时按比例延伸。长度超出覆盖范围的批大小不出排名。ToolAgent 仅纳入输入、输出长度均为正且总长不超过 16,384 的请求。
- 每 token KV 为 144 KiB，按 64 token 分页。通信上限取各接收端的[实测聚合带宽](../results/fanin/fanin_summary.csv)总和除以平均 KV 大小，假设各发送端均匀分配给接收端。P 和 D 的计算容量分别为卡数除以相应平均摊销时间。三项容量取最小值。估算未模拟前缀命中、突发到达、启动、同步、路由和跨阶段资源竞争。

## 离线复核

从仓库根目录进入 `rla_pd/`。使用仓库附带的校准结果和带宽数据，无需模型权重或 DCU。先按[复跑说明](../../README.md#在集群复跑)准备公开轨迹，历史复核只读取 `data/toolagent_trace.jsonl`。

```bash
python3 profile/predict.py results/profile --history-check
```

该命令生成 `results/profile/toolagent-history.csv`，保留原有 `ranking.csv`。查看已有全量结果可直接运行 `python3 profile/report.py results/profile`，再打开 `results/profile/Qwen3-8B.html`，无需下载原始轨迹。

## 重新校准

以下步骤在集群的 `rla_pd/` 目录中执行。需要 Slurm、Apptainer、`../../sglang.sif` 和公开数据集。先运行 `bash scripts/fetch.sh`。使用 Python 3.11+ 运行 `python3 profile/download.py > profile/download.log`，脚本会创建 `../../../models/Qwen3-8B` 并按清单校验[模型权重](https://www.modelscope.cn/models/Qwen/Qwen3-8B)的大小和 SHA-256。校准作业会检查下载日志中的 `MODEL READY`。

提交 `sbatch profile/run.slurm` 会申请一张 DCU。作业完成后，用实际作业号替换下方的 JOBID。预测命令默认使用仓库附带的多对一带宽数据，可通过 `--fan` 传入另行测得的 `fanin_summary.csv`。

```bash
r=runs/JOBID
python3 profile/calibrate.py "$r"
python3 profile/predict.py "$r"
python3 profile/score.py "$r"
python3 profile/predict.py "$r" --history-check
```
