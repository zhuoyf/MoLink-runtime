# 双 RTX 3090 Ti 动态 PP 实验

在 MoLink-runtime 的 `experiment/local-3090ti-heterogeneous-pp` 分支工作。Runtime 基线为 `100742ca61105011731ae92ab66a4c394c21395c`。实验使用本分支内置的 Native 模式和已有 Python 环境。结果目录由 Git 忽略。

## 启动和续跑

当前续跑任务可在仓库根目录直接启动和查看。入口复用原来的结果目录和模型，已有任务运行时会返回其 PID。它每 30 秒检查一次，连续两次确认双卡无 CUDA 进程后继续测量，已完成且配置一致的测量会跳过。

```bash
scripts/run_dynamic_pp_background.sh start
scripts/run_dynamic_pp_background.sh status
```

当前日志在 `runtime/experiments/local-3090ti-heterogeneous-pp/worker-mps-rerun/campaign.log`。容器重启后可再次运行 `start` 续跑。通过 `MOLINK_CAMPAIGN_DIR` 和 `MOLINK_CAMPAIGN_MODEL` 可以指定其他结果目录和本地模型。

在仓库根目录执行。默认每 30 秒检查 GPU，连续三次无 CUDA 进程后进入实验。各阶段按顺序运行，结束时释放当前实验的 MPS 服务及本次设置的时钟锁。自动化以空闲 GPU 的驱动默认时钟为起点，时钟验证使用负载期间的硬件样本。实验启动期间请保持整机 GPU 独占。

```bash
RUN="$PWD/runtime/experiments/local-3090ti-heterogeneous-pp"
MODEL=/workspace/model/Llama-3.1-8B
mkdir -p "$RUN"
nohup uv run --no-sync .venv/bin/python -m benchmarks.dynamic_pp.campaign \
  --model "$MODEL" --output-dir "$RUN" >>"$RUN/campaign.log" 2>&1 </dev/null &
```

```bash
tail -f "$RUN/campaign.log"
find "$RUN/logs" -name command.log
ps -p "$(cat "$RUN/campaign.pid")" -o pid,etime,args
kill -TERM "$(cat "$RUN/campaign.pid")"

uv run --no-sync .venv/bin/python -m benchmarks.dynamic_pp.summarize "$RUN"
cat "$RUN/summary.md"
```

停止前确认 `ps` 显示对应实验的 campaign 进程。停止后用同一条启动命令续跑。参数一致且完成的单元会跳过，中断的单元继续，失败试次保存在独立目录。用 `--retry-failed` 重试失败单元。变更正式参数、模型、Python 执行环境或代码版本时使用新结果目录。

本机 `/dev/shm` 为 64 MiB。默认复用 Runtime 文档中的 1 MiB NCCL buffer 和 1 MiB vLLM 队列 chunk，NCCL 仍使用原生传输选择。如果实际启动日志显示共享内存不足，可以在新的结果目录为整个实验传入 `--shm-dir /path/to/large-writable-directory`。控制器、MPS daemon、网络标定和服务会使用同一 PRoot 映射。

## 阶段和统计规则

- **A** 记录 GPU、驱动、功率、时钟、模型和 Runtime 信息。H0/H1 为对照。依次尝试 H2/H3，必要时检查 H4 和固定占空比的显存资源竞争。单卡和双卡 BF16 GEMM、DRAM 读写拷贝分别测量。排序采用实测 Transformer 时间，同一调度 step 的两端用 dispatch 时间、Prefill、Decode、Batch 和平均 Context 配对。至少三种 Prefill 和九种 Decode 形状覆盖，且两个阶段各至少 75% 的已覆盖形状显示对应方向优势时，环境通过反转筛选。1.3 倍和 2.0/1.5 倍为研究参考值。
- **B** 对 H0 的 Native、Native Matched、MoLink Static 做实际 KV 容量探测，再执行固定显存预算和固定逻辑 Blocks 的 16/16 对照。固定 Blocks 候选上限 6144，并发 32 的长请求至少需要 4609 Blocks（含 Null Block）。监控与 Observe 分别测量，Observe 使用同环境和同 KV 策略的 Profile。正式窗口关闭高频诊断。
- **C** 固定显存预算执行静态搜索并记录各切分的实际 KV 容量。W1/W4 并发 16 起步，16/16 的并发 32 测量若提升超过 5%，扩展并发 32 网格。代表环境正式覆盖四负载和 8/16/32/64 并发，每个单元测 120 秒，重复三次。Oracle 使用各负载等时间权重，比较所有具有完整有效结果的候选切分。缺测和失败单元保留在独立记录中。Oracle 忽略迁移和转换期。
- **D** 分别生成真实 NCCL、Prefill/Decode/Mixed、内存、权重和迁移 Profile。复用迁移检查器验证两种方向、Gate 开关、短长混合、Greedy 输出、KV Digest、缩扩容和高 KV 压力。独立服务通过实验 Worker 在背景迁移进度阶段注入一次失败。使用独立校准 Trace 选 Best Static。正式纯负载的 Oracle Gain 低于 10% 时记录证据并停止动态性能扩展。
- **E** Pilot 通过后运行纯交替及混合阶段的 Closed-loop 和三个固定到达率的 Open-loop。到达率取校准容量的 35%、65% 和 90%，Open-loop 复用同一到达时间、长度、顺序与 Prompt seed。包括纯交替 60/180/300 秒和稳定混合负载。Dynamic Naive 使用现有优化器的 `compute-kv` 模式，其分层评分只用预测计算吞吐，迁移成本和回收损失未纳入评分。完整 MoLink 使用 `full`。两者共用迁移安全检查和 Runtime 参数。

Output Throughput 按正式时间窗口收到的流式 token 计算，阶段切换时保留在途请求。动态 Goodput 的分子是在窗口内完成、正式期到达并达到 TTFT ≤1500 ms 和 TPOT ≤100 ms 的请求数，分母为窗口秒数。Open-loop TTFT 从计划到达时刻计算。延迟分位数基于相应到达批次成功返回的请求，失败和截止时仍在途的请求独立计数。CUDA 诊断另行采集两个 rank 的时间线，使用公共捕获区间内非 NCCL kernel 的区间并集计算流水线计算空泡。该观测包含通信等待、调度及主机空闲，吞吐窗口保持常规采样。GPU 利用率来自 NVML，DRAM 带宽来自独立微基准。

`hardware/`、`partition_search/`、`oracle/`、`profiles/`、`migration_validation/` 和 `dynamic_evaluation/` 保留原始记录。控制器的 `settings.json`、`exit.json` 和服务的 `workers.json` 用于核对每次实验的 GPU 限制及退出状态。
