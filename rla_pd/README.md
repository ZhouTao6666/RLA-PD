# RLA-PD 代码导航

**[routing/rla.py](routing/rla.py) 是核心算法文件**，包含条件剩余长度预测模型 `Model` 和请求路由器 `Router`。可对照[架构图](../README.md#系统架构)阅读，也可以直接从 [v2 选卡规则](routing/rla.py#L40-L45)开始。

## 预测器怎么工作

1. 压测启动时，[run_scale.py](benchmarks/run_scale.py#L27-L30) 和 [run_stress.py](benchmarks/run_stress.py#L27-L30) 都调用 `Model(specs('toolagent'))`。[Model.__init__](routing/rla.py#L12-L22) 选取时间戳小于 2,214 秒、输入输出长度均为正且总长不超过 16,384 的 12,633 条请求，按输入长度分桶并排序。统计表只保存在内存里，无需下载预测器权重。
2. [Model.remaining(n, k)](routing/rla.py#L24-L32) 先找到输入长度 `n` 所在的桶，例如 128 到 255 个 token 属于同一桶。对已生成 `k` 个 token 且仍未结束的请求，只考虑输出长度 `L > k` 的历史样本，返回 `L - k` 的中位数。桶内符合条件的样本少于 50 条时，用全部桶中满足 `L > k` 的样本。没有匹配样本时返回 1。
3. [Router.reserve](routing/rla.py#L56-L72) 选择实例并按 `k = 0` 登记新请求。[流式回放](benchmarks/replay_scale.py#L34-L37) 每次读到更大的生成计数，都会调用 [Router.progress](routing/rla.py#L74-L81) 更新对应卡的预计剩余总量。[v2](routing/rla.py#L40-L45) 优先选择在途请求最少的卡，并列时比较预计剩余总量，仍并列时轮转。

[验证脚本](benchmarks/evaluate_rla.py)用时间切分后的前 450 条有效请求计算[预测误差](results/v1/rla-validation.csv)。五档正式实验使用紧接着的 600 条请求。可在 [test_stream](tests/test_v2.py#L97-L107) 中查看一个请求如何随生成进度更新预测。

## 复核实验结果

以下命令在 `rla_pd/` 下执行。前两项只需 Python 标准库与仓库文件。后三项需要先运行 `bash scripts/fetch.sh --toolagent`，其中网关检查只生成回放计划。

| 想复核的内容 | 运行命令 | 对应数据 |
|---|---|---|
| 首页主实验、网关、预测误差和 SLO 表格 | `python3 -B -m unittest tests.test_readme` | [45 组主实验记录](results/stress-trials.csv) · [网关及主实验对照](results/routing-6rps.csv) |
| 6 RPS 下七档 TTFT 门槛 | `python3 -B -m benchmarks.slo_sensitivity` | [各轮达标数和用时](results/slo-6rps.csv) |
| 五种配比在全量和历史窗口的排名 | `python3 -B profile/predict.py results/profile --history-check` | [预测吞吐](results/profile/toolagent-history.csv) |
| 450 条验证请求的预测误差、600 条测试请求的长度分布 | `python3 -B -m benchmarks.evaluate_rla` | [各生成位置的 MAE](results/v1/rla-validation.csv) |
| 网关与直连 RR 轮换顺序 | `python3 -B -m experiments.gateway.run --rep 1 --dry-run` | [网关补充实验](experiments/gateway/README.md) |

## 按任务找文件

| 目录 | 主要入口 |
|---|---|
| [routing/](routing/) | [RLA-v1 与 v2](routing/rla.py#L34-L45)、[P/D Load-Aware](routing/load_router.py)、[通信竞争感知路由](routing/cca.py) |
| [benchmarks/](benchmarks/) | [2/4/6 RPS](benchmarks/run_scale.py)、[8/10 RPS](benchmarks/run_stress.py)、[汇总报告](benchmarks/stress_report.py)、[SLO 复算](benchmarks/slo_sensitivity.py) |
| [scripts/](scripts/) | [准备数据](scripts/fetch.sh)、[提交常规作业](scripts/submit_scale.sh)、[提交压力测试](scripts/submit_stress.sh) |
| [profile/](profile/) | [单卡校准与配比预测](profile/README.md)、[拓扑](profile/topo.py)、[多对一带宽](profile/fanin.py) |
| [results/](results/) | [主实验 45 组数据](results/stress-trials.csv)、[五档均值](results/stress-means.csv)、[性能曲线](results/pressure.svg)、[网关对照 A–C 和主实验 D/E](results/routing-6rps.csv) |
| [tests/](tests/) | [路由测试](tests/test_v2.py)、[首页数据核验](tests/test_readme.py)、[常规回放模拟](tests/simulate_scale.py)、[高压回放模拟](tests/simulate_stress.py) |
| [experiments/](experiments/) | [网关对照](experiments/gateway/README.md)与早期的[试跑](experiments/pilot/)、[基线](experiments/baseline/)、[负载均衡](experiments/load/)、[通信竞争](experiments/cca/)、[v1](experiments/v1/) 和 [v2](experiments/v2/) 实验 |

[首页复现说明](../README.md#无硬件快速验证)从仓库根目录开始。已在 `rla_pd/` 时，跳过第一条 `cd` 命令。`benchmarks/` 和 `experiments/` 下的 Python 程序用模块名启动，例如 `python3 -m benchmarks.run_stress --help`。`run_*` 负责启动实例和配置负载，`replay_*` 发送请求，`compare_*` 校验与汇总。
