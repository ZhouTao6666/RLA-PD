# TopoPD 代码导航

**核心算法在 [routing/rla.py](routing/rla.py)**。正式实验使用同一个 Router 执行 PD-Aware、RLA-v1 或 RLA-v2，配置名分别为 `load`、`rla`、`v2`。

| 任务 | 从这里开始 |
|---|---|
| 看一次请求如何选卡 | [Router.reserve](routing/rla.py#L56) |
| 看 v1 和 v2 的唯一区别 | [choose 和 strict](routing/rla.py#L34) |
| 看流式 token 怎么更新负载 | [接收进度](replay_scale.py#L37) → [Router.progress](routing/rla.py#L74) |
| 看预测器如何训练和验证 | [evaluate_rla.py](evaluate_rla.py) |
| 看测试如何验证选卡规则 | [test_v2.py](test_v2.py) |
| 复跑正式实验 | [submit_scale.sh](submit_scale.sh) 和 [submit_stress.sh](submit_stress.sh) |
| 查硬件测量和实验结果 | [profile](profile/) 和 [results](results/) |

`run_*` 启动实例和配置负载，`replay_*` 发送请求，`compare_*` 校验与汇总。正式实验使用后缀 `scale` 和 `stress`。早期的 `routing/legacy_rla.py` 供历史实验复现。

[返回项目说明和快速验证](../README.md)
