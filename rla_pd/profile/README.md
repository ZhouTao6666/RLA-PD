# Qwen3-8B 单卡校准与八卡配比预测

单卡 Slurm 测试，BW gfx936，SGLang 0.5.18，Torch 2.11，FP16，TP=1，page size 64，关闭 CUDA Graph，耗时 13 分 53 秒，退出码 0:0。原始权重来自 https://www.modelscope.cn/models/Qwen/Qwen3-8B 。下载时已比对模型仓库 16 个文件的大小与 SHA-256。下载包不包含权重、原始公开轨迹或 SIF。

## 选型

主情景固定单个 Prefill 请求和同一 Decode 实例上的 8 个活跃请求。为选一个通用配置，分别计算六种负载的预测吞吐与该负载最佳吞吐之比，再取等权几何平均。每种配比单独在每个负载上算容量，等权假设不代表生产请求频率。2P6D 综合相对容量 91.86%，3P5D 为 88.55%。后者最弱场景下保持同负载最佳容量的 83.33%，优于 2P6D 的 73.74%。主项目如果针对长输入及多发送端竞争，优先选 3P5D；若以六负载综合分为目标，选 2P6D。相对分数不能解释为 DCU 利用率或相对混部提升。

## 数据与算法

- hardware.json 记录每次设备事件计时。GEMM 以 2n³ 计算浮点操作数，拷贝带宽为两倍缓冲区字节数除以耗时。用两种规模中更高的中位吞吐作 Roofline 的参考速率，非硬件标称峰值。
- samples.jsonl 包含 156 轮 one_batch 计时。39 个组合，每组舍弃第 1 轮，取后 3 轮中位数。每轮 Prefill 生成首 token，Decode 测 32 步。批大小为 1、4、8、16、32、64；输入长度为 128 到 15872。48 个候选组合中 9 个超出预设 KV 池 139264 tokens，未跑。calibration.csv 的 P 和 D 以整批毫秒为单位，range_pct 为后三轮极差除以中位数。理论参考列采用因果注意力和权重流量的近似模型，校准后的预测直接使用实测延迟曲线。
- ranking.csv 逐请求按长度线性插值。Prefill 以整批时间除以批大小；Decode 以平均上下文位置的步延迟乘输出长度减一，再除以批大小。低于最小测试长度的按最小点计，高于最大点不超过 5% 的按比例延伸。需求超出覆盖范围的批大小不出排名。16K 限制下排除 2535 条超限 ToolAgent 请求，Azure 对话全部纳入。没有模拟前缀命中及到达突发。
- 每 token KV 为 144 KiB，按 64 token 分页。通信上限取各接收端的实测聚合带宽总和除以平均 KV 大小，假设各发送端均匀分配给接收端，拷贝结果来自多对一实验。估算未计入启动、同步、路由和跨阶段资源竞争，也不保证达到该容量。计算上限为 P 和 D 卡数分别除以相应平均摊销时间。三项容量取最小值。八卡在线测试见根目录 README。

## 从 rla_pd 目录执行

集群环境中已有模型和轨迹。若重新部署，需要相对 rla_pd/ 的 ../../sglang.sif、Slurm 与 Apptainer；下载权重脚本使用 Python 3.11+。在网络可达的登录节点运行 `bash scripts/fetch.sh` 获取公开数据集，按 README.md 标注来源。重新拉取权重时执行 python3 profile/download.py > profile/download.log，再执行 sbatch profile/run.slurm。请将下方作业号换为对应的新作业号。

```bash
r=runs/JOBID
python3 profile/calibrate.py "$r"
python3 profile/predict.py "$r"
python3 profile/score.py "$r"
```

离线包自带完整 CSV，无需重新下载权重即可查看结果。在 `rla_pd/` 目录执行 `python3 profile/report.py results/profile` 可重建结果页。打开 results/profile/Qwen3-8B.html 即可选择批大小和负载。
