# RLA-PD

**基于 SGLang 的 P/D 分离式推理与剩余长度感知路由优化**

*Python · SGLang · Mooncake · HIP IPC · Remaining-Length-Aware Routing*

两张 Decode 卡各有 5 条在途请求，一张预计还要生成 900 个 token，另一张预计只剩 160 个。新请求该发给谁？

RLA-PD 在 Python 客户端跟踪流式生成进度，估计每张卡还需生成的 token 总量。**RLA-v2 先选在途请求最少的卡，遇到并列才选预计剩余量最小的卡。** SGLang 负责 P/D 分离式推理，Mooncake HIP IPC 负责传输 KV 缓存。

我们在单节点 8 张海光 DCU 上部署 Qwen3-8B（3P5D），回放 ToolAgent 轨迹。**6 RPS 下，相比同一客户端的 P/D Load-Aware 基线，RLA-v2 的达标吞吐提升 24.19%，首 token 延迟 P95 降低 8.98%。** 端到端延迟 P95 增加 0.54 秒。在 8 和 10 RPS 下，P/D Load-Aware、RLA-v1 和 RLA-v2 的达标率均低于 1%。

[核心代码](rla_pd/routing/rla.py) · [已有方法与项目贡献](#已有方法与项目贡献) · [核心算法](#核心算法) · [测试负载](#测试负载) · [主实验结果](#实测结果) · [复现步骤](#无硬件快速验证) · [代码导航](rla_pd/README.md)

## 为什么选 3P5D

我们根据 Qwen3-8B 的单卡实测延迟和卡间多对一带宽，[预测了 2P6D 到 6P2D 五种配比的吞吐上限](rla_pd/profile/README.md#选型)。当 Prefill 批大小为 1、Decode 批大小为 8 时，2P6D 的六类负载综合得分最高，但在 ToolAgent 和合成长输入负载上都受限于 Prefill。

把一张卡从 Decode 调给 Prefill 后，**3P5D 在这两类目标负载上的[预测吞吐](rla_pd/results/profile/ranking.csv)均排名第一**，因此后续路由实验固定采用 3P5D。

## 已有方法与项目贡献

主实验在同一个[自研 Python 客户端](rla_pd/benchmarks/replay_scale.py#L40-L52)中比较 **P/D Load-Aware（主基线）、RLA-v1 和 RLA-v2**。三者采用相同的 Prefill 规则，区别在于如何选择 Decode 实例。下表中 P 和 D 分别表示 Prefill 和 Decode。

| 策略与日志名 | 来源与用途 | 选卡规则 |
|---|---|---|
| [Round Robin](rla_pd/routing/load_router.py#L15-L20) `rr` | 经典轮询，项目复现的早期基线 | 按请求序号分别在 3 张 P 卡和 5 张 D 卡间轮转。 |
| [P/D Load-Aware](rla_pd/routing/load_router.py#L11-L34) `load` | 本项目命名并实现的**分阶段负载感知基线** | P 选未完成请求的输入 token 总量最少的卡，D 选在途请求最少的卡，并列时轮转。 |
| [RLA-v1](rla_pd/routing/rla.py#L34-L38) `rla` | 本项目设计的第一版剩余长度感知路由 | 在并发限制内，允许候选 D 卡的在途请求数比最小值多 1 条，再选预计剩余 token 总量最少的卡。 |
| [**RLA-v2**](rla_pd/routing/rla.py#L40-L45) `v2` | 本项目设计的第二版，**主要评估对象** | 选在途请求最少的 D 卡，仅在并列时比较预计剩余 token 总量，仍并列则轮转。 |
| [CCA](rla_pd/routing/cca.py) `cca` | 本项目[早期探索](rla_pd/results/cca/comparison.csv)的通信竞争感知路由 | 当多张 D 卡的在途请求数并列最少时，用待传 KV 量和实测带宽估计传输代价，选代价最低的卡。 |

主实验使用 SGLang 运行推理服务，客户端选卡后直接向 P、D 实例发送请求，**未经过 SGLang 官方网关**。[补充消融实验](#补充消融实验)分别比较请求路径和官方网关的两种路由策略。

## 核心算法

[Past-Future Scheduler](https://arxiv.org/abs/2507.10150) 等已有研究利用历史输出分布和生成进度预测请求长度。本项目把按输入长度分桶的条件中位数用于 **Decode 实例选择**，具体实现集中在 [routing/rla.py](rla_pd/routing/rla.py)。

1. [预测器](rla_pd/routing/rla.py#L12-L22)将 12,633 条 ToolAgent 历史请求按输入长度分桶，在每个桶内按输出长度排序。
2. [估计剩余长度](rla_pd/routing/rla.py#L24-L32)时，若请求已生成 `k` 个 token 且仍未结束，就取桶内历史输出长度 `L > k` 的样本，计算 `L − k` 的中位数。符合条件的样本少于 50 条时，改用全部桶中满足同一条件的样本。
3. 路由器[派发请求](rla_pd/routing/rla.py#L56-L72)时按 `k = 0` 计入所选 Decode 卡，收到流式进度后用新估计[更新负载](rla_pd/routing/rla.py#L74-L81)，请求结束时移除。选卡时只使用已知信息。

例如，5 张 D 卡分别有 4、5、7、7、7 条在途请求，前两张卡预计还需生成 900 和 160 个 token。v1 选剩余量更少的第二张，v2 选请求数更少的第一张。如果前两张卡各有 5 条请求，且剩余量估计不变，两版都会选第二张。

**并列有多常见？** [6 RPS 三轮记录](rla_pd/results/stress-trials.csv)显示，RLA-v2 共派发 1,800 次，其中 1,309 次（72.72%）有多张 Decode 卡的在途请求数并列最少。保持当时的负载和轮转起点不变，若改用 P/D Load-Aware 的轮转规则，这些并列场景中有 **804 次（61.42%）** 会选中另一张卡。可用 [`tied_min` 和 `changed_vs_base`](rla_pd/benchmarks/compare_scale.py#L69-L73) 核对。

## 测试负载

主实验和补充实验都回放同一组 **600 条请求**。我们从 [Mooncake FAST’25 ToolAgent](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) 的 23,608 条记录中保留输入、输出长度均为正且总长不超过 16,384 个 token 的请求。以第 2,214 秒为界，按到达时间取[切分后的第 451–1,050 条](rla_pd/benchmarks/run_scale.py#L27-L32)。下图只统计这个测试窗口，每条请求计一次。

![ToolAgent 测试窗口的输入长度分布，600 条请求中有 263 条集中在 6K 到 8K 区间，占 43.83%](rla_pd/results/prompt-lengths.svg)

输入长度中位数为 **6,171** 个 token，P95 为 **13,337** 个 token。输入长度至少为 8K 的 75 条请求占总数的 **12.50%**，贡献了 **25.89%** 的输入 token。

## 实测结果

**6 RPS 下，RLA-v2 相比 P/D Load-Aware 的首 token 延迟 P95 降低 8.98%，达标吞吐提升 24.19%。** 三轮中，首 token 延迟 P95 均有降低，达标吞吐有两轮提高。累计达标请求从 350 条增至 431 条。输出吞吐提升 0.81%，端到端延迟 P95 增加 0.54 秒。

### 五档压力测试

单节点 8 张海光 DCU，Qwen3-8B FP16，TP=1，3P5D。目标 RPS 指平均到达速率。每档独立部署三轮，每轮在同一作业内轮换测试 P/D Load-Aware、RLA-v1 和 RLA-v2。共 45 组、27,000 次回放，全部完成。Decode 在途数包含等待 Prefill 的请求。

![三种策略在五档到达速率下的首 token 延迟和达标吞吐](rla_pd/results/pressure.svg)

两表均先按轮计算指标，再取三轮算术平均值。每轮的 TTFT P95 取 600 个请求延迟从小到大排序后的第 570 个值。**粗体**标出同档最优均值。相对变化用未舍入的均值计算，最后一列按同轮配对统计。

### 首 token 延迟 P95（TTFT，秒，越低越好）

| 目标 RPS | P/D Load-Aware | RLA-v1 | RLA-v2 | v2 相对基线变化 | v2 优于基线的轮数 |
|---:|---:|---:|---:|---:|---:|
| 2 | 2.840 | **2.720** | 2.798 | -1.47% | 2/3 |
| 4 | **2.791** | 2.800 | 2.927 | +4.86% | 1/3 |
| 6 | 5.626 | 5.516 | **5.121** | -8.98% | 3/3 |
| 8 | **20.853** | 21.544 | 21.902 | +5.03% | 0/3 |
| 10 | 36.461 | 37.715 | **36.198** | -0.72% | 1/3 |

高压下，基线和 v2 的首 token 延迟都明显上升。同档比较时，8 RPS 下 v2 三轮均慢于基线，P95 平均高 1.049 秒。10 RPS 下 v2 的 P95 平均低 0.263 秒，但只有一轮快于基线。

### SLO 达标吞吐（Goodput，请求/秒，越高越好）

每轮 Goodput 为达标请求数除以该轮总用时，包含最后一条请求发出后的排空时间。达标要求为 TTFT ≤ 1 秒且 TPOT ≤ 100 毫秒。只输出一个 token 时仅检查 TTFT。

| 目标 RPS | P/D Load-Aware | RLA-v1 | RLA-v2 | v2 相对基线变化 | v2 优于基线的轮数 |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.5257 | 0.5211 | **0.5584** | +6.22% | 2/3 |
| 4 | 0.9046 | 0.9729 | **0.9990** | +10.42% | 2/3 |
| 6 | 0.9226 | 0.9952 | **1.1457** | +24.19% | 2/3 |
| 8 | **0.0337** | 0.0157 | 0.0182 | -45.91% | 2/3 |
| 10 | **0.0082** | 0.0052 | 0.0026 | -68.68% | 0/3 |

**8 和 10 RPS 下，参与五档测试的三种策略达标率都低于 1%。** v2 的平均 Goodput 分别比基线低 0.0155 和 0.0057 请求/秒。以 8 RPS 为例，P/D Load-Aware 三轮分别有 2、1、10 条请求达标，v2 分别有 3、2、2 条。v2 前两轮的 Goodput 略高，第三轮的差距使三轮均值低于基线。

<details>
<summary>展开查看三种策略的输出吞吐、TPOT、端到端延迟和 SLO 达标数</summary>

TPOT 为每个请求首个 token 之后的平均生成间隔，单 token 请求不参与 TPOT 分位数计算。输出吞吐为每轮生成的 token 总数除以含排空时间的该轮总用时。延迟和输出吞吐均取三轮均值。达标数按三轮累计，每档每策略共 1,800 次回放。

| 目标 RPS | 策略 | TPOT P95 (ms) | 端到端 P95 (s) | 输出吞吐 (token/s) | 达标数 / 总数 | 达标率 |
|---:|---|---:|---:|---:|---:|---:|
| 2 | P/D Load-Aware | 61.73 | 23.420 | 281.00 | 498 / 1800 | 27.67% |
| 2 | RLA-v1 | 61.67 | 23.092 | 281.34 | 493 / 1800 | 27.39% |
| 2 | RLA-v2 | 61.62 | 23.355 | 281.49 | 528 / 1800 | 29.33% |
| 4 | P/D Load-Aware | 61.78 | 23.531 | 522.10 | 461 / 1800 | 25.61% |
| 4 | RLA-v1 | 62.26 | 23.853 | 523.33 | 495 / 1800 | 27.50% |
| 4 | RLA-v2 | 62.22 | 23.672 | 524.57 | 507 / 1800 | 28.17% |
| 6 | P/D Load-Aware | 62.28 | 24.064 | 701.58 | 350 / 1800 | 19.44% |
| 6 | RLA-v1 | 62.18 | 24.768 | 703.03 | 377 / 1800 | 20.94% |
| 6 | RLA-v2 | 61.89 | 24.604 | 707.26 | 431 / 1800 | 23.94% |
| 8 | P/D Load-Aware | 66.80 | 37.343 | 689.85 | 13 / 1800 | 0.72% |
| 8 | RLA-v1 | 67.28 | 38.054 | 696.23 | 6 / 1800 | 0.33% |
| 8 | RLA-v2 | 67.63 | 38.164 | 691.48 | 7 / 1800 | 0.39% |
| 10 | P/D Load-Aware | 67.57 | 48.975 | 699.04 | 3 / 1800 | 0.17% |
| 10 | RLA-v1 | 67.73 | 48.424 | 680.74 | 2 / 1800 | 0.11% |
| 10 | RLA-v2 | 67.48 | 49.329 | 688.18 | 1 / 1800 | 0.06% |

</details>

### 如何解读实验

- [回放程序](rla_pd/benchmarks/replay_scale.py#L40-L62)使用合成 token ID、模拟共享前缀，按轨迹固定每条请求的输出长度。TTFT 从客户端开始路由计至首次收到生成进度。请求完成只表示回放成功，SLO 另行逐条判定。
- 五档实验中的三种策略都维护预测状态以便核对决策，仅两版 RLA 用预测参与选卡。实验比较选卡规则，未单独测量预测器开销。
- 2/4/6 和 8/10 RPS 分两批运行，物理节点有差异。同档三轮复用同一条轨迹，结果适合做同档配对比较，不能据此推断其他工作负载下的收益。

[45 组逐轮数据](rla_pd/results/stress-trials.csv) · [15 组策略均值](rla_pd/results/stress-means.csv) · [汇总代码](rla_pd/benchmarks/stress_report.py) · [交互图表源文件](rla_pd/results/stress.html)

## 补充消融实验

在 ToolAgent 6 RPS 下，我们用官方网关的 Round Robin（RR）作共同对照，分别改变请求路径和路由策略。每轮三组共享同一组 3P5D 实例，按相同的到达时间表各回放 600 条请求。下表给出三轮均值，达标数按三轮累计。

| 请求路径与策略 | TTFT P95 (s) ↓ | TPOT P95 (ms) ↓ | 输出吞吐 (token/s) ↑ | Goodput (请求/s) ↑ | 达标数 / 总数 |
|---|---:|---:|---:|---:|---:|
| A · SGLang 官方网关 RR | 11.397 | 65.76 | 647.44 | 0.5731 | 235 / 1800 |
| B · SGLang 官方网关 Power of Two | 14.856 | 65.42 | 657.50 | 0.5182 | 210 / 1800 |
| C · 自研客户端直连 RR | 11.074 | 65.90 | 678.02 | 0.7937 | 311 / 1800 |

**固定 Round Robin（A 与 C）** 后，客户端直连的 Goodput 三轮均高于官方网关，平均多 0.2206 请求/秒，TTFT P95 有两轮更低。两条路径在请求构造、网关转发和 P/D 配对上都有差异，无法单独估算网关转发耗时。

**固定 SGLang 官方网关（A 与 B）** 后，Power of Two 三轮的 Goodput 均低于 RR，TTFT P95 均高于 RR。按三轮均值计算，Power of Two 的 **Goodput 低 9.59%，TTFT P95 高 30.34%**，同时输出吞吐高 1.55%，TPOT P95 低 0.52%。

三组均未使用 RLA。RLA-v2 的收益以[主实验](#实测结果)中同一客户端的 P/D Load-Aware 为基线。

<details>
<summary>展开查看网关配置、补测顺序和逐轮数据</summary>

[逐轮记录](rla_pd/results/routing-6rps.csv)中，A、B、C 分别对应 `gw_rr`、`gw_p2c`、`client_rr`。D、E 来自主实验的 P/D Load-Aware 和 RLA-v2，未计入上表。

集群使用 `sglang-router 0.3.2`，网关策略分别为 [`round_robin`](https://github.com/sgl-project/sglang/blob/v0.5.18/sgl-model-gateway/bindings/python/src/sglang_router/router_args.py#L24-L33) 和 [`power_of_two`](https://github.com/sgl-project/sglang/blob/v0.5.18/sgl-model-gateway/src/policies/power_of_two.rs#L46-L84)。

6 RPS 补测复用[相同的 Worker 参数](rla_pd/benchmarks/run_scale.py#L59-L74)和[回放时间表](rla_pd/benchmarks/run_scale.py#L27-L45)。每轮重启 3 个 Prefill 和 5 个 Decode 实例并预热，轮内共享这 8 个实例。三轮依次按 A → B → C、B → C → A、C → A → B 运行。

- A、B 分别启动 `sglang_router.launch_router`，启用 `--pd-disaggregation` 和 `--disable-retries`。`--policy`、`--prefill-policy` 和 `--decode-policy` 在 A 中均为 `round_robin`，在 B 中均为 `power_of_two`。注册 3 个带 bootstrap 端口的 Prefill 地址和 5 个 Decode 地址，待全部健康后向网关的 `/generate` 发送流式请求。
- C 以从 0 开始的请求序号 `i` 分别选择第 `i % 3` 个 Prefill 实例和第 `i % 5` 个 Decode 实例，使用相同的 `bootstrap_room` 向两端并发提交请求。
- 三组均按轨迹固定输出长度，使用 `temperature=0` 和 `ignore_eos=True`。TTFT 从客户端开始派发计至首次收到生成进度。可用[逐轮记录](rla_pd/results/routing-6rps.csv)中的 `passed / seconds` 复算 Goodput，再按策略取三轮均值。网关补测脚本尚未收录。

</details>

## 无硬件快速验证

从仓库根目录开始，使用 Python 3.10+ 标准库执行。测试使用模拟服务和合成样本，不会提交作业。

```bash
cd rla_pd
python3 -B -m unittest discover -s tests
python3 -B -m tests.simulate_scale
python3 -B -m tests.simulate_stress
python3 -m benchmarks.stress_report results/stress-trials.csv build
```

浏览器打开 build/stress.html 查看曲线。原始数据按 workload、rep、policy 分组，load、rla、v2 分别代表 P/D Load-Aware、RLA-v1、RLA-v2。

## 在集群复跑

以下命令用于复跑五档主实验。

测试环境为 SGLang 0.5.18、PyTorch 2.11、Apptainer 1.2.4 和 Slurm。需要支持海光 DCU 的 SGLang 镜像及 aiohttp、Mooncake、HIP IPC。检查 [scripts/launch.sh](rla_pd/scripts/launch.sh) 中的 /opt/hyhal 挂载、HIP_VISIBLE_DEVICES 和作业资源，按集群需要设置 SBATCH_PARTITION。从仓库根目录执行 `cd rla_pd` 后再运行下列命令。镜像和模型路径相对于这个目录分别为 `../../sglang.sif` 和 `../../../models/Qwen3-8B`。

1. 执行 `bash scripts/fetch.sh` 下载公开轨迹、校验 SHA-256 并生成合成样本。执行 `python3 -m benchmarks.plot --prompt-lengths` 可重绘输入长度分布图。模型可事先准备，或用 Python 3.11+ 执行 `python3 profile/download.py > profile/download.log`。
2. 执行 `python3 -m benchmarks.run_scale --p 3 --context 16384 --rep 1 --dry-run` 检查测试计划。运行 `python3 -m benchmarks.evaluate_rla` 验证长度预测。
3. 确认资源开销后执行 `bash scripts/submit_scale.sh` 测 2/4/6 RPS 和固定长输入。执行 `bash scripts/submit_stress.sh` 测 8/10 RPS。每个脚本会提交三次串行的八卡作业。两批之间没有自动依赖，请在第一批结束后启动第二批。
4. 各作业结果写入 runs 下的作业号目录。用下列命令汇总，按每批重复序号依次传入实际作业号。

```bash
python3 -m benchmarks.stress_report runs build SCALE1 SCALE2 SCALE3 STRESS1 STRESS2 STRESS3
```

## 其他实验与数据来源

- [单卡校准与配比预测](rla_pd/profile/README.md) · [多对一实测](rla_pd/results/fanin/fanin_summary.csv) · [单卡校准结果](rla_pd/results/profile/calibration.csv)
- `sbatch profile/topo.slurm` 检查 56 条有向链路。用 `sbatch profile/fanin.slurm` 测试多对一竞争，完成后执行 `python3 profile/fanin_stats.py runs/JOBID`。
- [早期实验](rla_pd/experiments/)包含 [3P5D 基线](rla_pd/experiments/baseline/)、[负载均衡](rla_pd/experiments/load/)、[通信竞争](rla_pd/experiments/cca/)、[RLA-v1](rla_pd/experiments/v1/) 和 [RLA-v2](rla_pd/experiments/v2/)。不同阶段的数据窗口和运行条件有差异，建议在同一作业内做配对比较。
- [Mooncake FAST25 traces](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) · [Azure LLM Inference Trace / Splitwise](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) · [Qwen3-8B](https://www.modelscope.cn/models/Qwen/Qwen3-8B) · [SGLang](https://github.com/sgl-project/sglang)

仓库只提供实验程序和筛选后的测量结果。权重、容器和第三方原始轨迹需另外获取，遵循各上游项目许可。
