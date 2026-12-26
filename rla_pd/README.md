# RLA-PD 代码导航

**先看 [routing/rla.py](routing/rla.py)。** 这个文件包含条件剩余长度预测模型 `Model` 和请求路由器 `Router`。

## 预测器怎么工作

1. **建表**。压测启动时，[run_scale.py](benchmarks/run_scale.py#L27-L30) 和 [run_stress.py](benchmarks/run_stress.py#L27-L30) 都调用 `Model(specs('toolagent'))`。[Model.__init__](routing/rla.py#L12-L22) 选取时间戳小于 2,214 秒、输入输出长度均为正且总长不超过 16,384 的 12,633 条请求，按输入长度分桶并排序。统计表只保存在内存里，无需下载预测器权重。
2. **预测**。[Model.remaining(n, k)](routing/rla.py#L24-L32) 先找到输入长度 `n` 所在的桶，例如 128 到 255 个 token 属于同一桶。对已生成 `k` 个 token 且仍未结束的请求，只考虑输出长度 `L > k` 的历史样本，返回 `L - k` 的中位数。桶内符合条件的样本少于 50 条时，用全部桶中满足 `L > k` 的样本。没有匹配样本时返回 1。
3. **选卡与更新**。[Router.reserve](routing/rla.py#L56-L72) 选择实例并按 `k = 0` 登记新请求。[流式回放](benchmarks/replay_scale.py#L34-L37) 每次读到更大的生成计数，都会调用 [Router.progress](routing/rla.py#L74-L81) 更新对应卡的预计剩余总量。[v2](routing/rla.py#L40-L45) 优先选择在途请求最少的卡，并列时比较预计剩余总量，仍并列时轮转。

[验证脚本](benchmarks/evaluate_rla.py)用时间切分后的前 450 条有效请求计算[预测误差](results/v1/rla-validation.csv)。五档正式实验使用紧接着的 600 条请求。可在 [test_stream](tests/test_v2.py#L97-L107) 中查看一个请求如何随生成进度更新预测。

## 按任务找文件

| 目录 | 主要入口 |
|---|---|
| [routing/](routing/) | [RLA-v1 与 v2](routing/rla.py#L34-L45)、[P/D Load-Aware](routing/load_router.py)、[通信竞争感知路由](routing/cca.py) |
| [benchmarks/](benchmarks/) | [2/4/6 RPS](benchmarks/run_scale.py)、[8/10 RPS](benchmarks/run_stress.py)、[汇总报告](benchmarks/stress_report.py) |
| [scripts/](scripts/) | [准备数据](scripts/fetch.sh)、[提交常规作业](scripts/submit_scale.sh)、[提交压力测试](scripts/submit_stress.sh) |
| [profile/](profile/) | [单卡校准与配比预测](profile/README.md)、[拓扑](profile/topo.py)、[多对一带宽](profile/fanin.py) |
| [results/](results/) | [主实验 45 组数据](results/stress-trials.csv)、[五档均值](results/stress-means.csv)、[性能曲线](results/pressure.svg)、[网关补充消融（A、B、C 组）](results/routing-6rps.csv) |
| [tests/](tests/) | [路由测试](tests/test_v2.py)、[常规回放模拟](tests/simulate_scale.py)、[高压回放模拟](tests/simulate_stress.py) |
| [experiments/](experiments/) | 早期的[试跑](experiments/pilot/)、[基线](experiments/baseline/)、[负载均衡](experiments/load/)、[通信竞争](experiments/cca/)、[v1](experiments/v1/) 和 [v2](experiments/v2/) 实验 |

从 `rla_pd/` 目录执行[快速验证与集群复跑命令](../README.md#无硬件快速验证)。`benchmarks/` 和 `experiments/` 下的 Python 程序用模块名启动，例如 `python3 -m benchmarks.run_stress --help`。`run_*` 负责启动实例和配置负载，`replay_*` 发送请求，`compare_*` 校验与汇总。
