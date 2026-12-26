# RLA-PD

**基于 SGLang 的 P/D 分离式推理与剩余长度感知路由优化**

*Python · SGLang · Mooncake · HIP IPC · Remaining-Length-Aware Routing*

当两张 Decode 卡各有 5 条在途请求，一张预计还要生成 900 个 token，另一张只剩 160 个时，按请求数轮询无法区分两者。**RLA-v2 只在请求数并列最少时比较剩余量，把新请求发给预计剩余工作量更小的卡。**

在单机 8 张海光 BW1000 DCU 上运行 Qwen3-8B（3P5D），以 6 RPS 回放 ToolAgent。相比同一客户端的负载感知基线，**Goodput 提升 24.19%，TTFT P95 降低 8.98%**（TTFT ≤ 1 秒，TPOT ≤ 100 毫秒）。端到端 P95 增加 0.54 秒。在 8 和 10 RPS 下，三种主实验策略的达标率均低于 1%。

[核心代码](rla_pd/routing/rla.py) · [方法与贡献](#已有方法与项目贡献) · [基线选择](#为什么选择这条基线) · [系统架构](#系统架构) · [预测精度](#预测器精度验证) · [主实验](#实测结果) · [网关对照](#补充消融实验) · [快速验证](#无硬件快速验证) · [代码导航](rla_pd/README.md)

## 为什么选 3P5D

3P5D 用 3 张卡做 Prefill（P），5 张卡做 Decode（D）。我们结合 Qwen3-8B 的单卡实测延迟和卡间多对一带宽，[预测了五种配比的吞吐上限](rla_pd/profile/README.md#选型)。假设 Prefill 批大小为 1、Decode 批大小为 8，2P6D 的六类负载综合得分最高，但在 ToolAgent 和合成长输入负载上都受限于 Prefill。调一张卡给 Prefill 后，**3P5D 在这两类目标负载上均排名第一**。

最初选型使用了 ToolAgent 全部 21,073 条有效记录，包含后续测试窗口。事后[仅用历史窗口复核](rla_pd/profile/README.md#仅用历史窗口复核)，五种配比的排名不变，3P5D 的预测上限从 6.414 变为 6.422 请求/秒。[容量表](rla_pd/results/profile/ranking.csv)中，这五种配比都受 Prefill 或 Decode 计算容量限制，KV 传输带宽未改变排名。线上只测了 3P5D，预测容量与 SLO 达标吞吐分开报告。

## 已有方法与项目贡献

主实验在同一个[自研 Python 客户端](rla_pd/benchmarks/replay_scale.py#L40-L52)中比较 **P/D Load-Aware（主基线）、RLA-v1 和 RLA-v2**。三者采用相同的 Prefill 规则，区别在于如何选择 Decode 实例。

| 策略与日志名 | 来源与用途 | 选卡规则 |
|---|---|---|
| [Round Robin](rla_pd/routing/load_router.py#L15-L20) `rr` | 经典轮询，项目复现的早期基线 | 按请求序号分别在 3 张 P 卡和 5 张 D 卡间轮转。 |
| [P/D Load-Aware](rla_pd/routing/load_router.py#L11-L34) `load` | 本项目命名并实现的**分阶段负载感知基线** | P 选未完成请求的输入 token 总量最少的卡，D 选在途请求最少的卡，并列时轮转。 |
| [RLA-v1](rla_pd/routing/rla.py#L34-L38) `rla` | 本项目设计的第一版剩余长度感知路由 | 在并发限制内，允许候选 D 卡的在途请求数比最小值多 1 条，再选预计剩余 token 总量最少的卡。 |
| [**RLA-v2**](rla_pd/routing/rla.py#L40-L45) `v2` | 本项目设计的第二版，**主要评估对象** | 选在途请求最少的 D 卡，仅在并列时比较预计剩余 token 总量，仍并列则轮转。 |

主实验通过自研客户端直连 SGLang 实例。`load` 是项目自行实现的基线，未调用 SGLang 官方网关的 Load-Aware。官方网关和直连客户端的对比出现在[补充消融实验](https://github.com/ZhouTao6666/RLA-PD#%E8%A1%A5%E5%85%85%E6%B6%88%E8%9E%8D%E5%AE%9E%E9%AA%8C)中。

### 为什么选择这条基线

在早期 ToolAgent 对照中，我们用同一个直连客户端，每轮按原始到达间隔回放 150 条请求。负载感知策略的三轮平均 Goodput 较轮询**最高提升 21.00%**。在[该批次的逐轮记录](rla_pd/results/cca/trials.csv)中，轮询（`rr`）和负载感知（`load`）的平均 Goodput 分别为 0.9821 和 1.1883 请求/秒。

正式压测将负载感知策略作为主基线。RLA-v2 保留 Prefill 规则和 Decode 的最少请求数规则，仅在 Decode 并列时引入剩余长度预测。这使我们能在同一客户端上单独评估预测对选卡的影响。主实验每轮使用另一个 600 条请求的窗口，增幅与前期对照分开计算。

## 系统架构

![RLA-PD 在客户端选择一对 Prefill 和 Decode 实例，Mooncake HIP IPC 传输 KV 缓存，流式响应更新剩余量](rla_pd/results/architecture.svg)

[客户端](rla_pd/benchmarks/replay_scale.py#L34-L55)先选定一对 P、D 实例，再用同一个 `bootstrap_room` 并发派发。P 计算并传输 KV 缓存，D 流式返回生成进度。进度更新只影响后续请求的选卡，已派发的请求留在原实例上。D 的在途请求数包含等待 Prefill 的请求。

## 核心算法

[Past-Future Scheduler](https://arxiv.org/abs/2507.10150) 等工作利用历史输出分布和生成进度预测请求长度。我们将按输入长度分桶的条件中位数用于 **Decode 实例选择**。预测器和路由器都在 [routing/rla.py](rla_pd/routing/rla.py)。

1. [建立历史分布](rla_pd/routing/rla.py#L12-L22)时，把 12,633 条历史请求按输入长度的二进制位数分桶，例如 128–255 个 token 落在同一桶。桶内按输出长度排序。
2. 对于已生成 `k` 个 token 且仍未结束的请求，[预测器](rla_pd/routing/rla.py#L24-L32)只看桶内输出长度 `L > k` 的样本，取 `L − k` 的中位数。符合条件的样本少于 50 条时，改用所有桶中 `L > k` 的样本。若仍无样本，返回 1。
3. [路由器](rla_pd/routing/rla.py#L56-L90)为每张 Decode 卡维护剩余 token 总量。派发时按 `k = 0` 登记，收到新进度时用新估计替换旧值，请求结束时扣除最后一次估计。

### 从 RLA-v1 到 RLA-v2

预测会有误差。v1 可能因为预计剩余量较低，选中一张已经多接了 1 条请求的卡。为限制误判对并发数的影响，v2 只在请求数并列时使用预测。例如，若五张卡各有 4、5、7、7、7 条请求，前两张预计还剩 900 和 160 个 token，v1 会选第二张，v2 会选第一张。

[6 RPS 三轮记录](rla_pd/results/stress-trials.csv)中，每种策略派发 1,800 次。v1 有 **267 次（14.83%）** 选中了在途请求数高于最小值的卡，v2 为 0 次。v2 有 **1,309 次（72.72%）** 遇到最小值并列，其中 **804 次（61.42%）** 与基线轮转规则选了不同的卡。

[统计选卡差异](rla_pd/benchmarks/compare_scale.py#L69-L75)时，我们在 v2 每次派发的负载和轮转起点上重算基线选择。这 804 次只能说明预测改变了选卡，无法判断单条请求是否变快。

## 测试负载

[Mooncake FAST’25 ToolAgent](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) 提供请求时间、输入输出长度和前缀信息。23,608 条记录中，21,073 条满足输入、输出长度均为正且总长不超过 16,384 个 token。下表按[到达时间](rla_pd/benchmarks/run_scale.py#L27-L32)列出路由实验使用的三个窗口。

| 有效记录的时间范围或顺序 | 请求数 | 用途 |
|---|---:|---|
| 早于第 2,214 秒 | 12,633 | 建立剩余长度预测器的历史分布 |
| 从第 2,214 秒起的第 1–450 条 | 450 | 离线验证预测误差 |
| 从第 2,214 秒起的第 451–1,050 条 | 600 | 五档主实验和网关补充实验复用的测试窗口 |

[回放程序](rla_pd/benchmarks/traces.py)根据长度和 `hash_ids` 合成 token ID，模拟共享前缀。它按目标速率等比例缩放到达间隔，保留突发流量。每条请求的实际输出长度通过 `max_new_tokens` 和 `ignore_eos=True` 固定。[路由器](rla_pd/benchmarks/replay_scale.py#L40-L52)只接收请求编号、输入长度和随后观察到的生成进度，无法提前读取目标输出长度。

![ToolAgent 测试窗口的输入长度分布，600 条请求中有 263 条集中在 6K 到 8K 区间，占 43.83%](rla_pd/results/prompt-lengths.svg)

| 测试窗口长度（token） | 均值 | 中位数 | P95 | 最大值 |
|---|---:|---:|---:|---:|
| 输入 | 5,751.75 | 6,171 | 13,337 | 15,666 |
| 输出 | 147.90 | 26 | 554 | 2,000 |

75 条输入至少 8,192 个 token 的请求只占 **12.50%**，却贡献了 **25.89%** 的输入 token。输出长度也有明显差异，半数请求最多生成 26 个 token，最长的要生成 2,000 个。

## 预测器精度验证

在 450 条验证请求上，比较两种预测器的平均绝对误差（MAE，单位为 token）。两者都只使用仍可能继续生成的历史样本，区别在于是否按输入长度分桶。分桶后，**刚派发时的 MAE 降低 22.25%，已生成 16 个 token 时降低 28.92%**。在测量的 64、128 和 256 个 token 三个位置，降幅均不足 1.5%。

<details>
<summary>查看各生成位置的样本数和预测误差</summary>

| 已生成 token 数 | 仍在生成的请求数 | 全局条件中位数 MAE | RLA 分桶 MAE | MAE 变化 |
|---:|---:|---:|---:|---:|
| 0 | 450 | 135.284 | 105.186 | -22.25% |
| 16 | 319 | 180.668 | 128.411 | -28.92% |
| 32 | 184 | 173.804 | 160.071 | -7.90% |
| 64 | 153 | 143.157 | 141.830 | -0.93% |
| 128 | 144 | 133.715 | 132.378 | -1.00% |
| 256 | 117 | 115.487 | 113.761 | -1.49% |

每行只评估实际输出长度超过该位置的请求，跨行样本构成不同。可用[验证脚本](rla_pd/benchmarks/evaluate_rla.py)复算[逐窗口误差表](rla_pd/results/v1/rla-validation.csv)中 `window=all` 的 `conditional_mae` 和 `rla_mae`。这组指标衡量预测精度，路由性能由下方在线实验评估。

</details>

## 实测结果

### 五档压力测试

单节点 8 张海光 BW1000 DCU，Qwen3-8B FP16，TP=1，3P5D。[每个实例](rla_pd/benchmarks/run_scale.py#L59-L74)的上下文上限为 16,384 个 token，最多同时运行 8 条请求，KV 页大小为 64 个 token，关闭 CUDA Graph。

目标 RPS 是平均每秒到达的请求数。每档独立部署三轮，每轮在同一作业内轮换三种策略的测试顺序。共 45 组、27,000 次回放，全部完成。额外的固定长输入测试与网关实验单独统计。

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

### 6 RPS 下的收益与代价

- v2 比基线**多了 81 条达标请求**。基线三轮分别有 106、102、142 条达标，v2 为 103、138、190 条。累计达标率从 350/1,800（19.44%）升至 431/1,800（23.94%），增加 4.50 个百分点。两组共 3,600 次回放，TPOT 超过 100 毫秒的请求为 0，所有未达标请求都超过了 1 秒的 TTFT 门槛。
- v2 的 TTFT P95 三轮均降低，Goodput 有两轮提高。输出吞吐只提高 0.81%（701.58 → 707.26 token/s），端到端延迟 P95 增加 0.54 秒（24.064 → 24.604 秒）。24.19% 衡量的是达标吞吐增幅。

<details>
<summary>同一批请求换用不同的 TTFT 门槛，结论会变吗？</summary>

固定 TPOT ≤ 100 毫秒，对原有 6 RPS 日志[离线重算](rla_pd/benchmarks/slo_sensitivity.py)。七档门槛下，v2 的平均 Goodput 均高于基线，但增幅从 2.63% 到 43.13% 不等。各行共用相同的请求和计时，不能算作独立重复实验。

| TTFT 上限（ms） | P/D Load-Aware（请求/s） | RLA-v2（请求/s） | Goodput 变化 | v2 优于基线的轮数 |
|---:|---:|---:|---:|---:|
| 500 | 0.1266 | 0.1462 | +15.48% | 2/3 |
| 750 | 0.3586 | 0.5133 | +43.13% | 3/3 |
| 1000 | 0.9226 | 1.1457 | +24.19% | 2/3 |
| 1250 | 1.5156 | 1.5789 | +4.18% | 2/3 |
| 1500 | 2.0374 | 2.1392 | +5.00% | 2/3 |
| 2000 | 2.9754 | 3.1378 | +5.46% | 3/3 |
| 3000 | 3.9583 | 4.0623 | +2.63% | 3/3 |

[逐轮达标数和用时](rla_pd/results/slo-6rps.csv)可复算整张表。1,000 毫秒一行沿用主实验预设门槛。

</details>

### 如何解读实验

- TTFT 从客户端开始路由计至首次收到生成进度。回放成功和达到 SLO 分开统计。
- 三种策略都维护预测状态以便核对决策，仅两版 RLA 使用预测选卡。实验没有单独测量预测器开销。
- 2/4/6 和 8/10 RPS 分两批运行，物理节点有差异。三轮复用相同的请求轨迹，适合做同档配对比较。其他负载、模型和跨节点场景仍需单独验证。

[45 组逐轮数据](rla_pd/results/stress-trials.csv) · [15 组策略均值](rla_pd/results/stress-means.csv) · [汇总代码](rla_pd/benchmarks/stress_report.py) · [交互图表源文件](rla_pd/results/stress.html)

## 补充消融实验

在 ToolAgent 6 RPS 下，我们用官方网关的 Round Robin（RR）作共同对照，分别改变请求路径和路由策略。每轮三组共享同一组 3P5D 实例，按相同的到达时间表各回放 600 条请求。下表给出三轮均值，达标数按三轮累计。

| 请求路径与策略 | TTFT P95 (s) ↓ | TPOT P95 (ms) ↓ | 输出吞吐 (token/s) ↑ | Goodput (请求/s) ↑ | 达标数 / 总数 |
|---|---:|---:|---:|---:|---:|
| A · SGLang 官方网关 RR | 11.397 | 65.76 | 647.44 | 0.5731 | 235 / 1800 |
| B · SGLang 官方网关 Power of Two | 14.856 | 65.42 | 657.50 | 0.5182 | 210 / 1800 |
| C · 自研客户端直连 RR | 11.074 | 65.90 | 678.02 | 0.7937 | 311 / 1800 |

**固定 Round Robin（A 与 C）** 后，客户端直连的 Goodput 三轮均高于官方网关，三轮均值从 0.5731 升至 0.7937 请求/秒（**+38.49%**），TTFT P95 有两轮更低。两条路径在请求构造、网关转发和 P/D 配对上都有差异，无法单独估算网关转发耗时。

**固定 SGLang 官方网关（A 与 B）** 后，Power of Two 三轮的 Goodput 均低于 RR，TTFT P95 均高于 RR。按三轮均值计算，Power of Two 的 **Goodput 低 9.59%，TTFT P95 高 30.34%**，同时输出吞吐高 1.55%，TPOT P95 低 0.52%。

A、B、C 均未使用 RLA，与主实验分属不同批次。RLA-v2 的收益以[主实验](#实测结果)中同一客户端的 P/D Load-Aware 为基线。

<details>
<summary>展开查看网关配置、补测顺序和逐轮数据</summary>

[逐轮记录](rla_pd/results/routing-6rps.csv)中，A、B、C 分别对应 `gw_rr`、`gw_p2c`、`client_rr`。D、E 来自主实验的 P/D Load-Aware 和 RLA-v2，未计入上表。

集群使用 `sglang-router 0.3.2`，网关策略分别为 [`round_robin`](https://github.com/sgl-project/sglang/blob/v0.5.18/sgl-model-gateway/bindings/python/src/sglang_router/router_args.py#L24-L33) 和 [`power_of_two`](https://github.com/sgl-project/sglang/blob/v0.5.18/sgl-model-gateway/src/policies/power_of_two.rs#L46-L84)。

[网关实验脚本与复跑说明](rla_pd/experiments/gateway/README.md)包含网关注册、回放、计时、校验和汇总步骤。每轮重新部署并预热 3P5D，三轮依次按 A → B → C、B → C → A、C → A → B 运行。A、B 同时设置全局、Prefill 和 Decode 策略，关闭重试。C 按请求序号分别在 3 个 P 和 5 个 D 中轮转。

</details>

## 无硬件快速验证

从仓库根目录开始，使用 Python 3.10+ 标准库即可。以下命令使用仓库自带的匿名汇总和模拟服务，无需权重、DCU 或集群账号。

```bash
cd rla_pd
python3 -B -m unittest discover -s tests
python3 -B -m unittest experiments.gateway.test_gateway
python3 -B -m tests.simulate_scale
python3 -B -m tests.simulate_stress
python3 -B -m benchmarks.stress_report results/stress-trials.csv build
python3 -B -m benchmarks.slo_sensitivity
```

[表格测试](rla_pd/tests/test_readme.py)会从 CSV 重算首页的主实验、网关消融、预测误差和 SLO 数据。用浏览器打开 `build/stress.html` 查看五档曲线。最后一条命令核对原始门槛的达标数与用时，打印七档门槛下的 Goodput。仓库只发布汇总，逐请求日志留在本地。

还可以在 CPU 上运行[真实网关回环测试](rla_pd/experiments/gateway/README.md#真实网关回环测试)，用 8 个模拟实例验证 A、B、C 的请求路径。

### 用公开轨迹复算预测结果

继续在 `rla_pd/` 运行。`--toolagent` 只下载本实验需要的一份公开轨迹，校验 SHA-256 并生成合成负载。下面三条 `--dry-run` 命令只检查回放计划和 token 长度。

```bash
bash scripts/fetch.sh --toolagent
python3 -B -m benchmarks.evaluate_rla
python3 -B -m benchmarks.plot --prompt-lengths
python3 -B profile/predict.py results/profile --history-check
python3 -B -m benchmarks.run_scale --p 3 --context 16384 --rep 1 --dry-run
python3 -B -m benchmarks.run_stress --p 3 --context 16384 --rep 1 --dry-run
python3 -B -m experiments.gateway.run --rep 1 --dry-run
```

以上命令会重建预测误差表、输入长度图和历史配比表。完整的六类负载选型需用 `bash scripts/fetch.sh` 准备全部轨迹，具体见[单卡校准与配比预测](rla_pd/profile/README.md)。

## 在集群复跑

<details>
<summary>展开查看运行环境、作业资源和汇总命令</summary>

在 `rla_pd/` 中先完成上方轨迹准备。实测环境使用 SGLang 0.5.18、PyTorch 2.11、Apptainer 1.2.4 和 Slurm。镜像需支持海光 DCU、Mooncake HIP IPC 和 `aiohttp`。检查 [scripts/launch.sh](rla_pd/scripts/launch.sh) 中的 `/opt/hyhal` 挂载和 `HIP_VISIBLE_DEVICES`，按集群设置 `SBATCH_PARTITION`。

- 镜像路径为 `../../sglang.sif`，权重目录为 `../../../models/Qwen3-8B`。可用 Python 3.11+ 执行 `python3 profile/download.py > profile/download.log` 下载并校验模型。
- **以下提交脚本会申请集群资源。** [常规批次](rla_pd/scripts/scale.slurm)和[高压批次](rla_pd/scripts/stress.slurm)每轮均使用单节点 8 张 DCU、96 核和 340 GiB 内存，时限分别为 75 和 40 分钟。
- `bash scripts/submit_scale.sh` 提交 2/4/6 RPS 和固定长输入。第一批完成后再用 `bash scripts/submit_stress.sh` 提交 8/10 RPS。每批三轮按 `afterany` 串行执行，前一轮失败后下一轮仍会启动。两批之间没有自动依赖。

每轮结果写到 `runs/作业号/`。按轮次替换下列占位符。第一条命令重建五档报告，第二条从前三轮的逐请求日志重算 6 RPS 达标数。

```bash
python3 -B -m benchmarks.stress_report runs build SCALE1 SCALE2 SCALE3 STRESS1 STRESS2 STRESS3
python3 -B -m benchmarks.slo_sensitivity --runs runs/SCALE1 runs/SCALE2 runs/SCALE3 --output build/slo-6rps.csv
```

[网关对照](rla_pd/experiments/gateway/README.md#复跑与汇总)单独运行，另需 `sglang-router 0.3.2`。

</details>

## 其他实验与数据来源

- [单卡校准与配比预测](rla_pd/profile/README.md) · [多对一实测](rla_pd/results/fanin/fanin_summary.csv) · [单卡校准结果](rla_pd/results/profile/calibration.csv)
- 如需另测硬件，先在 `rla_pd/` 创建 `runs/` 目录。`sbatch profile/topo.slurm` 和 `sbatch profile/fanin.slurm` 分别提交 56 条有向链路和多对一竞争测试。后者完成后运行 `python3 profile/fanin_stats.py runs/JOBID`。两项测试均无需模型权重。
- [Mooncake FAST25 traces](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) · [Azure LLM Inference Trace / Splitwise](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) · [Qwen3-8B](https://www.modelscope.cn/models/Qwen/Qwen3-8B) · [SGLang](https://github.com/sgl-project/sglang)

<details>
<summary>查看早期路由实验与代码</summary>

- [试跑](rla_pd/experiments/pilot/) · [3P5D 基线](rla_pd/experiments/baseline/) · [负载均衡](rla_pd/experiments/load/) · [RLA-v1](rla_pd/experiments/v1/) · [RLA-v2](rla_pd/experiments/v2/)
- [通信竞争感知路由（CCA）](rla_pd/routing/cca.py)在多张 Decode 卡的在途请求数并列最少时，根据待传 KV 量和实测带宽选择预计传输代价最低的卡。在[早期 ToolAgent 对照](rla_pd/results/cca/comparison.csv)中，CCA 的平均 Goodput 略低于负载感知基线，后续五档主实验未纳入该策略。[实验脚本](rla_pd/experiments/cca/)

</details>

仓库只提供实验程序和筛选后的测量结果。权重、容器和第三方原始轨迹需另外获取，遵循各上游项目许可。
