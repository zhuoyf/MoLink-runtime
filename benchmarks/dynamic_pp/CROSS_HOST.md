# 3090 Ti + 4090 跨机 PP 粗测

PP rank 0 是 `10.130.151.14` 的 GPU 0（3090 Ti）。PP rank 1 是
`10.130.151.13` 的 GPU 0（4090）。TP=1、PP=2，通过 Ethernet 上的 NCCL
通信。两台机器各启动一个仅暴露选定 GPU 的临时容器。服务 API 监听 3090 Ti
宿主机回环地址，本地测量通过 SSH 转发连接。4090 上的 Runtime、Python 依赖和
同一份 Llama-3.1-8B 位于 `/home/emnets-2/zyf/crosshost-3090ti-4090`。

```bash
run="$PWD/runtime/experiments/crosshost-3090ti-4090"
mkdir -p "$run"
uv run --no-sync .venv/bin/python -m benchmarks.dynamic_pp.cross_host \
  --identity /path/to/authorized-ssh-key --out "$run" --retry-failed
```

先验证 16/16 服务能生成 8 个 token，再测 128 和 2048 token 的输入。
每个切分采用并发 16、30 秒预热、60 秒测量和 256 token 输出。
默认测七个 stack 对齐的切分，结果包括两端的服务日志和 GPU 遥测。
`oracle/summary.md` 随切分测量更新，完整粗测结果以全部七个切分都有
测量记录后的版本为准。Oracle 收益基于两种固定负载的静态结果估算。

## 4090 带宽竞争实验

沿用同一对 GPU、模型、镜像、Rank 顺序和 NCCL 网卡。4090 驱动拒绝
普通用户直接锁频。带宽竞争方式在同一容器内启动私有 MPS 服务。推理进程保留 100% 的
MPS active-thread 配置。背景客户端各使用 50%，共享两个各 256 MiB
的 CUDA 缓冲区，分别读写互不重叠的切片。H0 使用同样的客户端和缓冲区，
占空比为零。H4/H5 只在 H1–H3 的实测 Prefill 优势不足时尝试。

```bash
run="$PWD/runtime/experiments/crosshost-3090ti-4090/complementary-bandwidth"
uv run --no-sync .venv/bin/python -u -m benchmarks.dynamic_pp.cross_host_bandwidth \
  --identity /path/to/authorized-ssh-key --out "$run" --retry-failed \
  --api-port 18054 --local-port 18054 --master-port 29345 --idle-timeout 3600
```

先在 4090 上扫背景占空比，再做两端 GEMM、连续 DRAM 读写和真实
Llama 16/16 前向校准。有效带宽用三种尺寸的拷贝中位数表征，原始表保留
各尺寸读、写和拷贝速率。H1/H2/H3 的目标依次为 70%、50%、30%。
实际比例按 H0 归一化，见 `calibration.csv`。前向校准使用 CUDA Event，
以头节点记录的调度时间配对 worker 数据，并将实测 batch、Prefill、
Decode 和 Context 保存在原始试次。跨宿主机直接读取各自的 worker
快照。前向校准的显存预算为 0.90，以覆盖长 Context 的 Batch 64。
校准用批量请求和同步调度生成目标算子形状，正式 Serving 保持原启动方式的
异步调度。
Decode 和 Mixed 使用三次试次中都出现的最大实际 Decode batch。表中保留
计划并发、实际 batch 和 Context，实际 batch 的覆盖下限为计划并发的一半。
Serving 筛选使用双卡 CV 均 ≤5% 的形状，至少覆盖 W4 切块对应的
1024 和 2048 token Prefill、W1/W4 的两种 Decode Context，以及两种多请求
Decode 形状。
当两个方向都存在稳定反转且任一比值低于 1.3× 时，粗测最强配置。
正式复测覆盖该代表配置中用于同输出长度 Oracle 的全部可行切分。
候选配置按两阶段前向速度估算的负载间切分差排序，最终切分以 Serving 实测为准。
大 batch 的 Decode 校准在所有请求发出首 token、收集足够的配对前向样本后
结束该试次。正式 Serving 仍测到规定的请求输出长度和计时窗口。

静态 Serving 用 0.8 显存预算，W5 固定 6912 个 KV Blocks，其余负载
固定 4096 个。粗测使用 30 秒预热和 60 秒测量。正式窗口为 30 秒预热
和 180 秒测量，每个可行单元重复三次。所有切分和失败试次都保留。
每个成功单元另做短诊断，采集前向、NCCL 和流水线计算空泡。每次服务启动
只开启一次 CUDA trace，避免 Kineto 重启时造成 worker 退出。续跑会补采
缺失的诊断并沿用该试次已有的吞吐。Goodput
采用 TTFT ≤1500 ms、TPOT ≤100 ms。主 Oracle 对同输出长度的负载
等时间加权。W6/W7 的结果用于诊断极端负载。

`calibration.md` 和三个校准 CSV 记录原始硬件指标及互补性。各环境
`serving/<环境>/<轮次>/` 包含完整试次、`throughput.csv`、
`throughput_matrix.csv`、`throughput.png` 和 `oracle.json`。
矩阵与曲线以完整的有效重复计算均值，正式曲线标出重复测量标准差。
Oracle 同时保留跨负载切分损失
和缺测单元。等待 GPU 空闲或中断后可以用同一条命令续跑。

## 同宿主机双 4090

`--dual-4090` 将 PP rank 0 放到 4090 宿主机的 GPU 1，rank 1 放到
同宿主机的 GPU 0。显存流只在 rank 1 上运行。两个容器各自只看见一张
GPU，并共享本实验的 IPC 命名空间。NCCL 使用共享内存，显式关闭
cuMem host allocations，以兼容此 GPU 可见性配置。驱动、推理和校准均在
4090 宿主机上执行。SSH 隧道和原始结果拉取由当前容器发起。

```bash
run="$PWD/runtime/experiments/dual-4090-complementary-pp"
uv run --no-sync .venv/bin/python -u -m benchmarks.dynamic_pp.cross_host_bandwidth \
  --dual-4090 --stream-clients 1 --stream-mps 25 \
  --identity /path/to/authorized-ssh-key --out "$run" --retry-failed \
  --api-port 18054 --local-port 18054 --master-port 29345
```

同宿主机结果用独立的 H0 校准，并在 `settings.json` 记录实际 GPU UUID
和资源配置。带宽扫点与校准表以当前行进度持续写入本地 `--out`。

如果已有实测锁频扫点，传入 `--clock-pilot /path/to/clock-pilot` 并使用新
的 `--out`。扫点目录包含各频率的 `mhz-<频率>.json` 微基准结果，
其中 `mhz-0.json` 为原频对照。控制器用 H0 归一化的实测带宽选档，
以负载下的实际频率做预检，并在每轮结束后复位显存锁和 persistence。
锁频及复位命令保存在试次的 `clock-control/`。两个推理容器保留普通权限。
