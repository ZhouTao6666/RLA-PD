# 6 RPS 网关补充实验

A、B、C 共用同一批 3P5D 实例，每轮各回放相同的 600 条 ToolAgent 请求。三轮依次执行 ABC、BCA、CAB。A 和 B 比较同一网关内两种路由策略，A 和 C 比较 RR 在两条请求路径上的表现。两条路径的请求构造与 P/D 配对也有差异，无法单独估算转发耗时。

| 组别 | 程序中的策略名 | 请求路径 |
|---|---|---|
| A | `gw_rr` | 网关的全局、Prefill、Decode 策略均为 `round_robin` |
| B | `gw_p2c` | 网关的三项策略均为 `power_of_two` |
| C | `client_rr` | 客户端按从零开始的请求序号 `i` 选择 Prefill `i % 3` 和 Decode `i % 5`，复用同一 `bootstrap_room` 并发直连两端 |

[run.py](run.py) 复用[主实验](../../benchmarks/run_scale.py)的轨迹窗口、回放速率和实例参数。[replay.py](replay.py) 在每轮开始时预热实例。A、B 各启动一次官方网关，启用 `--pd-disaggregation` 和 `--disable-retries`，等待 8 个实例全部注册并通过健康检查后再计时。

## 不提交作业的检查

以下命令均从 `rla_pd/` 执行。第一条仅用 Python 标准库，模拟流式响应并检查轮换、路由参数、计时和报告校验。第二条需事先用 [`bash scripts/fetch.sh --toolagent`](../../scripts/fetch.sh) 准备轨迹，校验 SHA-256、请求数量、输入输出长度和时间表。

```bash
python3 -B -m unittest experiments.gateway.test_gateway
python3 -B -m experiments.gateway.run --rep 1 --dry-run
```

### 真实网关回环测试

在独立的 Python 虚拟环境中运行以下可选检查。它使用真实网关和 8 个只监听 `127.0.0.1` 的模拟 Worker，检查注册、P/D 配对和流式响应。无需权重或 DCU。预热后 A、B、C 各发 15 条请求，成功时会打印三行 `PASS`。模拟 Worker 的耗时不用于性能评估。

```bash
python3 -m pip install sglang-router==0.3.2 aiohttp==3.13.5
python3 -B -m experiments.gateway.smoke
```

## 复跑与汇总

按[主实验说明](../../../README.md#在集群复跑)准备 SGLang 0.5.18、Mooncake HIP IPC、Qwen3-8B、Apptainer 镜像与 Slurm 环境，另需镜像内提供上述网关和 `aiohttp`。检查 [gateway.slurm](gateway.slurm) 的资源配置，按需设置 `SBATCH_PARTITION`。

执行 `bash experiments/gateway/submit.sh` **会提交三个串行作业**。每轮申请单节点 8 张 DCU、96 核、340 GiB 内存，时限 35 分钟。每轮重启全部实例，上轮成功后才启动下一轮。第三轮结束后，A–C 的 9 行结果写入 `runs/第三轮作业号/routing-6rps.csv`。

要生成与[公开逐轮记录](../../results/routing-6rps.csv)相同格式的 15 行结果，将以下目录替换为对应轮次的实际目录。仅汇总网关实验时可省略整行 `--scale`。D、E 取自主实验的 `load` 和 `v2`，可在同轮内配对比较，和 A–C 属于不同批次。

```bash
python3 -B -m experiments.gateway.report \
  --gateway runs/GW1 runs/GW2 runs/GW3 \
  --scale runs/SCALE1 runs/SCALE2 runs/SCALE3 \
  --output build/routing-6rps.csv
```

[report.py](report.py) 需要各作业本地生成的 `config.json`、`trials.csv` 和各阶段的 `requests.jsonl`。它逐轮核对请求 ID、相对到达时间、长度和成功数，复算 P95 与 Goodput。仓库仅发布汇总，不含逐请求日志。

TTFT 从客户端开始派发到首次收到生成进度。TPOT 为首个到最后一个生成进度之间的耗时除以输出 token 数减一。TTFT ≤ 1,000 ms 且 TPOT ≤ 100 ms 的请求计为达标，单 token 输出只检查 TTFT，不参与 TPOT 分位数。每组每轮按升序第 `ceil(0.95 × n)` 个有效值取 P95，Goodput 为达标数除以该轮该组从启动回放到全部请求结束的秒数。
