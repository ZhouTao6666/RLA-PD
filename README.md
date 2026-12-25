# TopoPD

**面向 SGLang 分离式推理的负载感知路由与压测框架** · Python · Hygon DCU · Mooncake HIP IPC

当两个 Decode 实例都在处理 5 条请求时，能否用已生成的 token 数判断哪一张卡更快空闲？TopoPD 在外部异步客户端实现请求级调度，对比按请求数、预计剩余生成量和通信竞争选卡的效果。实验使用原版 SGLang 服务端。

## 核心算法

**条件剩余长度预测和选卡逻辑都在 [topopd/routing/rla.py](topopd/routing/rla.py)。** 五档压测共用这份代码。[代码目录导航](topopd/README.md)列出了复现实验、查看结果和运行测试的入口。

| 阅读顺序 | 代码 | 作用 |
|---|---|---|
| 1 | [Model.__init__](topopd/routing/rla.py#L12-L22) | 从 12,633 条历史请求构建按输入长度分桶的输出长度分布 |
| 2 | [Model.remaining](topopd/routing/rla.py#L24-L32) | 给定输入长度和已生成的 token 数，预测剩余生成量 |
| 3 | [Router.reserve](topopd/routing/rla.py#L56-L72) 和 [strict](topopd/routing/rla.py#L40-L45) | 选择 Prefill 和 Decode 实例，登记在途请求与预测负载 |
| 4 | [Router.progress](topopd/routing/rla.py#L74-L81) | 收到流式进度后，用新预测值替换该请求的旧预测值 |

例如，两张 Decode 卡各有 5 条在途请求，预计还需生成 900 和 160 个 token，RLA-v2 会选第二张。如果第一张卡只有 4 条在途请求，RLA-v2 会优先选第一张。

## 实测结果

单节点 8 张海光 BW，Qwen3-8B FP16，3 个 Prefill 实例和 5 个 Decode 实例，TP=1。每档每种策略在 3 次独立部署中回放相同的 600 条 ToolAgent 记录。五档共 27,000 次请求，均成功。各部署先计算 P95，再取三轮均值。

![ToolAgent 首 token 延迟与达标吞吐](topopd/results/pressure.svg)

| 平均到达速率 | PD-Aware 首 token P95 | RLA-v1 | RLA-v2 | v2 吞吐 token/s | v2 满足 SLO 的请求数 |
|---:|---:|---:|---:|---:|---:|
| 2 RPS | 2.840 s | 2.720 s | 2.798 s | 281.49 | 528 / 1800 |
| 4 RPS | 2.791 s | 2.800 s | 2.927 s | 524.57 | 507 / 1800 |
| 6 RPS | 5.626 s | 5.516 s | 5.121 s | 707.26 | 431 / 1800 |
| 8 RPS | 20.853 s | 21.544 s | 21.902 s | 691.48 | 7 / 1800 |
| 10 RPS | 36.461 s | 37.715 s | 36.198 s | 688.18 | 1 / 1800 |

**6 RPS** 时，v2 相比 PD-Aware 的平均首 token P95 降低 8.98%，达标吞吐由 0.923 升至 1.146 请求/秒，端到端 P95 增加约 0.54 秒。**8 RPS** 时，v2 的首 token P95 在三轮中均退化。单条轨迹、有限重复和两批次节点差异限制了结论的适用范围。

SLO 使用 TTFT ≤ 1 s 且 TPOT ≤ 100 ms，单 token 输出忽略 TPOT。吞吐包含排空时间。回放采用合成 token ID、模拟共享前缀和固定输出长度，仅评估服务性能。

[45 组逐轮数据](topopd/results/stress-trials.csv) · [五档均值](topopd/results/stress-means.csv) · [交互图表源文件](topopd/results/stress.html)

## 路由设计

- [PD-Aware](topopd/routing/load_router.py) 分别维护未完成 Prefill 的输入 token 总量和 Decode 在途请求数。两池独立回收，负载并列时循环选卡。
- [RLA](topopd/routing/rla.py) 只用输入长度和已观察到的生成进度预测负载。桶内输出长度大于当前进度的样本少于 50 条时，回退到全局条件分布。v1 允许受限的请求数偏差，v2 只在最少请求数并列时使用预测量。
- [CCA](topopd/routing/cca.py) 利用多发送端带宽衰减估算 KV 传输代价。客户端待接收量包含排队和计算，不能直接测量物理通信并发。[实验](topopd/results/cca/comparison.csv)未观察到稳定的尾延迟收益。

## 无硬件快速验证

从仓库根目录开始，使用 Python 3.10+ 标准库执行。测试使用模拟服务和合成样本，不会提交作业。

```bash
cd topopd
python3 -B -m unittest discover -s tests
python3 -B -m tests.simulate_scale
python3 -B -m tests.simulate_stress
python3 -m benchmarks.stress_report results/stress-trials.csv build
```

浏览器打开 build/stress.html 查看曲线。原始数据按 workload、rep、policy 分组，load、rla、v2 分别代表 PD-Aware、RLA-v1、RLA-v2。

## 在集群复跑

测试环境为 SGLang 0.5.18、PyTorch 2.11、Apptainer 1.2.4 和 Slurm。需要支持海光 DCU 的 SGLang 镜像及 aiohttp、Mooncake、HIP IPC。检查 [scripts/launch.sh](topopd/scripts/launch.sh) 中的 /opt/hyhal 挂载、HIP_VISIBLE_DEVICES 和作业资源，按集群需要设置 SBATCH_PARTITION。从仓库根目录执行 `cd topopd` 后再运行下列命令。镜像和模型路径相对于这个目录分别为 `../../sglang.sif` 和 `../../../models/Qwen3-8B`。

1. 执行 `bash scripts/fetch.sh` 下载公开轨迹、校验 SHA-256 并生成合成样本。模型可事先准备，或用 Python 3.11+ 执行 `python3 profile/download.py > profile/download.log`。
2. 执行 `python3 -m benchmarks.run_scale --p 3 --context 16384 --rep 1 --dry-run` 检查测试计划。运行 `python3 -m benchmarks.evaluate_rla` 验证长度预测。
3. 确认资源开销后执行 `bash scripts/submit_scale.sh` 测 2/4/6 RPS 和固定长输入。执行 `bash scripts/submit_stress.sh` 测 8/10 RPS。每个脚本会提交三次串行的八卡作业。两批之间没有自动依赖，请在第一批结束后启动第二批。
4. 各作业结果写入 runs 下的作业号目录。用下列命令汇总，按每批重复序号依次传入实际作业号。

```bash
python3 -m benchmarks.stress_report runs build SCALE1 SCALE2 SCALE3 STRESS1 STRESS2 STRESS3
```

## 其他实验与数据来源

- [单卡校准与配比预测](topopd/profile/README.md) · [多对一实测](topopd/results/fanin/fanin_summary.csv) · [单卡校准结果](topopd/results/profile/calibration.csv)
- `sbatch profile/topo.slurm` 检查 56 条有向链路。用 `sbatch profile/fanin.slurm` 测试多对一竞争，完成后执行 `python3 profile/fanin_stats.py runs/JOBID`。
- [早期实验](topopd/experiments/)包含 [3P5D 基线](topopd/experiments/baseline/)、[负载均衡](topopd/experiments/load/)、[通信竞争](topopd/experiments/cca/)、[RLA-v1](topopd/experiments/v1/) 和 [RLA-v2](topopd/experiments/v2/)。不同阶段的数据窗口和运行条件有差异，建议在同一作业内做配对比较。
- [Mooncake FAST25 traces](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) · [Azure LLM Inference Trace / Splitwise](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) · [Qwen3-8B](https://www.modelscope.cn/models/Qwen/Qwen3-8B) · [SGLang](https://github.com/sgl-project/sglang)

仓库只提供实验程序和筛选后的测量结果。权重、容器和第三方原始轨迹需另外获取，遵循各上游项目许可。
