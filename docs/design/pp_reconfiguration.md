# MoLink Runtime

基于 **vLLM 0.29.0+molink.cu129** 的动态 Pipeline Parallel 推理运行时。
当前动态调度和 Profiling 面向本地 Llama-2-7B 与 Llama-3.1-8B、PP=2、TP=1、V2 Model Runner、
BF16、eager 和 Triton Attention。CUDA 内核使用同版本预编译 wheel。

保留异构 GPU 状态采集、Profiling、在线成本更新与切分点选择；
权重迁移、非连续 Attention、Layer Stacking、KV Shrink/Expand、历史 KV、
Dirty Bitmap、增量 Patch、安全 Commit，以及显存预检、Admission Gate 和恢复机制。
动态 PP 的 KV 迁移默认使用明文，可选 [双向 TLS 加密](#kv-迁移加密)。
如需在不可信网络上使用不可信云端，见 [SCX 端云推理](molink_scx.md)。
`MOLINK_SECURITY=plain|scx` 单独选择推理模式，默认 `plain`。
SCX 将所有普通 PP 进程留在可信边端，云端只处理编码后的注意力。
调度器预留的 TEE 字段 `security_mode` 仍为 `off`，实际推理模式由
`GET /molink/security` 返回。

## 安装

Linux x86_64、Python 3.12、两张 CUDA GPU。使用 `uv`：

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python --no-deps -r requirements/runtime-cu129.txt
export VLLM_VERSION_OVERRIDE=0.29.0+molink.cu129
export VLLM_USE_PRECOMPILED=1
export VLLM_PRECOMPILED_WHEEL_LOCATION=https://github.com/vllm-project/vllm/releases/download/v0.29.0/vllm-0.29.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e .
uv pip check --python .venv/bin/python
```

`requirements/runtime-cu129.txt` 固定运行时及构建依赖的完整版本集合；
其他平台依赖与原生构建文件保留上游结构。此版本的动态 PP 启动入口使用 Python 服务端。

## 启动

```bash
MOLINK_MODE=manual CUDA_VISIBLE_DEVICES=0,1 bash scripts/serve.sh /path/to/llama \
  --max-model-len 512 --max-num-seqs 8 --max-num-batched-tokens 128 \
  --num-gpu-blocks-override 128 --gpu-memory-utilization 0.8
```

默认监听 `127.0.0.1:8000`，启动脚本将其余参数透传给 `vllm serve`。
指定 `MOLINK_MODE` 选择部署模式。各组应使用相同的 GPU 顺序、初始切分、模型、
请求负载及 serving 参数，包括 KV block 上限、调度 batch/token 上限和 Prefix Cache 配置。

| `MOLINK_MODE` | 启动行为 |
| --- | --- |
| `native` | 原生 vLLM PP2，使用原生执行配置 |
| `native-matched` | 原生 KV 与推理路径，显式匹配 V2、BF16、eager、Triton Attention、Batch Invariant 和采样器 |
| `molink-static` | MoLink 在线运行时和分层 KV，关闭监控与控制接口 |
| `monitor-only` | 采集资源与负载，通过只读接口提供状态 |
| `observe` | 根据 Profile 预测候选分层与收益，通过只读接口提供状态 |
| `manual` | 开启监控，使用管理接口发起迁移与标定 |
| `adaptive` | 加载 Profile 并按策略自动迁移，也可配置 Oracle Replay |

普通推理省略 `MOLINK_MODE` 时沿用各环境变量配置。SCX 默认使用单卡边端，
本地动态 PP2 需额外设置 `MOLINK_SCX_EDGE_PP=2` 并配置单独的迁移证书。
开发控制接口默认只监听本机。
64 MiB `/dev/shm` 容器可设置 `NCCL_BUFFSIZE=1048576`、
`NCCL_SHM_DISABLE=0`、`VLLM_MQ_MAX_CHUNK_BYTES_MB=1`。

```bash
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"/path/to/llama","prompt":"The capital of France is","max_tokens":32,"temperature":0}'
.venv/bin/python -m vllm.distributed.pp_reconfigure monitor --samples 1
.venv/bin/python -m vllm.distributed.pp_reconfigure reconfigure --boundary 18
```

`boundary=18` 表示 32 层模型使用 `18/14` 分层；必须是合法的 stack 对齐内部分界。
默认控制命令使用完整异步迁移，也可传 `--mode sync`。

| 参数 | 用途 |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` | 两张 GPU 的顺序 |
| `VLLM_PP_LAYER_PARTITION=16,16` | 初始分层；缺省由 vLLM 分配 |
| `VLLM_PP_RECONFIGURE_STACK_SIZE=2` | KV Layer Stacking 粒度 |
| `VLLM_PP_RECONFIGURE_KV_TRANSPORT` | 启动脚本默认 `pp`。选 `mtls` 加密 KV 迁移。关闭在线迁移时也支持原有 `nixl` |
| `VLLM_PP_RECONFIGURE_KV_TLS_DIR` | `mtls` 必填，存放本端证书、私钥及专用 CA 证书的目录 |
| `VLLM_PP_RECONFIGURE_KV_HOST` | PP1 的监听地址，PP0 连接此地址。默认 `127.0.0.1` |
| `VLLM_PP_RECONFIGURE_KV_PORT` | PP1 监听端口，默认 `0` 由系统分配。使用防火墙时可固定端口 |
| `VLLM_PP_RECONFIGURE_LOG_DIR` | 迁移事务日志，默认 `runtime/migrations` |
| `HETVLLM_RESOURCE_MONITOR=0` | 关闭资源监控和计时采样 |
| `HETVLLM_RESOURCE_MONITOR_INTERVAL=2` | worker 资源采样间隔（秒） |
| `HETVLLM_RESOURCE_MONITOR_LOG` | 可选节点监控日志目录 |
| `MOLINK_RESOURCE_MONITOR=0` | 在 Manual 模式下只开启手动控制接口 |
| `MOLINK_RUNNER_V2`、`MOLINK_EAGER`、`MOLINK_ATTENTION_BACKEND` | Runner、Eager、Attention 配置 |
| `MOLINK_BATCH_INVARIANT`、`MOLINK_FLASHINFER_SAMPLER` | Native Matched 执行配置消融 |
| `VLLM_PP_RECONFIGURE_DIAGNOSTICS=1` | 启用 `GET /molink/diagnostics` 和迁移详细计数 |
| `VLLM_PP_ADAPTIVE_PROFILE` | 预测调度使用的离线 Profiling 文件 |
| `VLLM_PP_ADAPTIVE_MODE` | 调度模式，提供 profile 时默认为 `full` |
| `VLLM_PP_ADAPTIVE_CONFIG` | JSON 策略参数，如 `{"horizon":60,"cooldown":30,"min_gain":0.05,"confirm_windows":2}` |
| `VLLM_PP_ADAPTIVE_WINDOW=15` | Scheduler 负载观测窗口（秒） |
| `VLLM_PP_ADAPTIVE_INTERVAL=5` | 自动决策间隔（秒） |
| `VLLM_PP_ADAPTIVE_LOG_DIR` | 调度日志，默认 `runtime/adaptive` |

## KV 迁移加密

假定两端机器、进程、显存和证书配置可信。每个服务实例在启动时选择一种 KV 传输方式，
与 `MOLINK_MODE=manual` 或 `adaptive` 独立。两段都必须选择相同的传输方式。
更换方式需重启服务。若要同时运行明文和加密实例，请分配独立的服务端口和 GPU 资源。

### 本机双卡试跑

在仓库根目录执行以下命令。测试脚本需要 OpenSSL，会新建目录、生成有效期 7 天的测试凭据，
删除临时 CA 私钥并拒绝覆盖已有目录。重复启动时可直接复用有效的凭据。
下面的容量参数用于两张 24 GiB 显卡上的 32 层 Llama 短请求验证，可按实际显存和负载调整。

```bash
bash scripts/create_molink_kv_certs.sh runtime/kv-certs
export CUDA_VISIBLE_DEVICES=0,1 VLLM_PP_LAYER_PARTITION=16,16
export NCCL_BUFFSIZE=1048576 VLLM_MQ_MAX_CHUNK_BYTES_MB=1
export MOLINK_MODE=manual VLLM_PP_RECONFIGURE_DIAGNOSTICS=1
export VLLM_PP_RECONFIGURE_KV_TLS_DIR="$PWD/runtime/kv-certs"
VLLM_PP_RECONFIGURE_KV_TRANSPORT=mtls bash scripts/serve.sh /path/to/llama \
  --served-model-name molink-check --max-model-len 512 --max-num-seqs 4 \
  --max-num-batched-tokens 256 --block-size 16 --no-enable-prefix-caching \
  --num-gpu-blocks-override 128 --gpu-memory-utilization 0.46 \
  --kv-cache-memory-bytes 805306368
```

在另一个终端验证当前传输方式、空载和带载双向迁移、KV 摘要及贪心输出。
示例按 32 层模型设置分界。其他层数可用 `--empty-boundaries`、`--loaded-boundaries` 调整。

```bash
.venv/bin/python benchmarks/overheads/molink_migration_check.py \
  --url http://127.0.0.1:8000 --model molink-check \
  --input-len 128 --output-len 64 --concurrency 2 \
  --empty-boundaries 14 16 --loaded-boundaries 18 16 \
  --expect-kv-transport mtls --mode async --gate --diagnostics
```

明文对照使用相同的服务命令，将 `mtls` 改为 `pp`，验证命令改为 `--expect-kv-transport pp`。
相同配置下比较两次输出的 `token_digest`。也可指定 `--mode sync` 或 `--mode async_no_patching`。
自动调度应在选定传输方式下重新标定，Profile 中的 `kv_transport` 必须匹配运行时。

### 传输边界与部署

- `mtls` 要求 PP=2、TP=DP=1，并拒绝同时启用独立的 vLLM KV connector。
  PP0 是 TLS 客户端，PP1 是服务端，两个方向的迁移都使用此连接角色。
  启动时验证双向认证，每次迁移重新读取证书并建立新的 TLS 1.3 连接。
  证书缺失、过期、身份不匹配、数据损坏或截断都会导致启动或迁移失败，不回退到明文。
- 历史 KV、增量补丁、最终同步、层和槽位元数据以及确认消息共用认证加密流。
  关闭在线迁移时，整层 KV 也使用此通道。KV 通过 CPU 分块中转，每块最多 16 MiB。
  只有接收完整的在线补丁后才会应用，事务完成后才切换分层。日志中的字节数按 KV 原始大小统计。
- 生产环境应使用该部署独享的 CA。两端分别挂载 `ca.crt` 和自己的 PEM 证书与私钥。
  PP0 使用 `pp0.crt`、`pp0.key`，要求 DNS SAN 为 `molink-pp-0`，用途为 `clientAuth`。
  PP1 使用 `pp1.crt`、`pp1.key`，要求 DNS SAN 为 `molink-pp-1`，用途为 `serverAuth`。
  通过可信渠道分发，只允许运行账户读取私钥，勿将 CA 私钥或对端私钥复制到节点上。
  跨主机时两端配置相同的 PP1 可达 IPv4 地址，仅允许 PP0 连接该端口。
- **此开关只保护 MoLink KV 迁移。** 推理时的 PP 隐藏状态、采样结果、PyTorch Distributed、
  管理接口、客户端 HTTP、第三方 KV connector 和落盘日志均不在此开关的保护范围内。
  连接元数据如流量大小和时间仍可见，网络中断仍能影响可用性。
  `scripts/serve.sh` 默认使用本机双卡。跨主机时还须通过受保护的专网或加密隧道隔离其余内部通道，
  为外部 API 单独配置认证及 HTTPS，勿向公网开放开发控制接口。
  参见 [vLLM 网络安全建议](../usage/security.md#inter-node-communication)
  和 [TLS 1.3 记录层](https://www.rfc-editor.org/rfc/rfc8446.html#section-5)。

### 两端分别启动

以下示例使用手动迁移。先让两端的 PyTorch、NCCL、消息队列等内部通信只能经已保护的网络互通。
示例地址须替换为该网络中两端的实际地址。两端使用相同的本地模型路径和配置，分别挂载本端凭据。
本机文件快照无法直接跨主机共享，因此示例关闭资源采样，使用 `/molink/monitor` 的直接查询。

```bash
# 两端执行
export PP0=192.0.2.10 PP1=192.0.2.11
export CUDA_VISIBLE_DEVICES=0 VLLM_PP_LAYER_PARTITION=16,16
export MOLINK_MODE=manual MOLINK_RESOURCE_MONITOR=0
export VLLM_PP_RECONFIGURE_KV_TRANSPORT=mtls
export VLLM_PP_RECONFIGURE_KV_TLS_DIR=/run/molink/kv-tls
export VLLM_PP_RECONFIGURE_KV_HOST="$PP1" VLLM_PP_RECONFIGURE_KV_PORT=16443
args=(/path/to/llama --nnodes 2 --master-addr "$PP0" --master-port 29500
      --max-model-len 512 --max-num-seqs 8 --max-num-batched-tokens 128
      --num-gpu-blocks-override 128 --gpu-memory-utilization 0.8)

# 仅在 PP0 执行
VLLM_HOST_IP="$PP0" bash scripts/serve.sh "${args[@]}" --node-rank 0

# 仅在 PP1 执行
VLLM_HOST_IP="$PP1" bash scripts/serve.sh "${args[@]}" --node-rank 1 --headless
```

两端同时启动，在 PP0 本地访问 API。固定的 `16443` 仅供本例的迁移流使用。
明文在线迁移使用同一地址交换控制消息，KV 仍走原有的 NCCL 通道，限在受信任网络使用。

## Profiling 与自动调度

可先在空闲设备上标定单机 NCCL 链路，保持 GPU 顺序和 NCCL 环境与服务一致。

```bash
mkdir -p runtime/profile
VLLM_BATCH_INVARIANT=1 CUDA_VISIBLE_DEVICES=0,1 \
  .venv/bin/python -m torch.distributed.run --nproc-per-node 2 \
  -m vllm.distributed.pp_reconfigure.network_profile \
  --output runtime/profile/network.json
```

使用 Manual 模式启动专用标定服务。默认标定计划需要至少 `--max-num-seqs 12`、
`--max-model-len 1088` 以及可容纳选定批次的 KV 容量。建议将
`HETVLLM_RESOURCE_TIMING_STRIDE=1` 和 `HETVLLM_RESOURCE_MONITOR_INTERVAL=0.5`
用于标定。用 `--config` 可指定与服务容量和工作负载相符的代表点。

```json
{
  "boundaries": [12, 16, 20],
  "min_samples": 8,
  "max_rounds": 12,
  "workloads": [
    {"phase": "prefill", "batch": 4, "context": 256},
    {"phase": "decode", "batch": 4, "context": 256, "output": 48},
    {"phase": "decode", "batch": 12, "context": 1024, "output": 64},
    {"phase": "mixed", "batch": 6, "context": 256, "output": 48,
     "prefill_batch": 2, "prefill_context": 512}
  ]
}
```

```bash
.venv/bin/python -m vllm.distributed.pp_reconfigure.profile \
  --model /path/to/llama --stack 2 --out runtime/profile --config /path/to/plan.json
```

`context` 是请求的 prompt token 数。`output` 是 Decode 或 Mixed 中解码请求的生成长度。
Mixed 会在解码请求开始输出后插入指定数量和长度的 Prefill 请求，实际 P/D 比例由运行时
按 token 记录。每组代表负载均要求两个 stage 的至少一个实际 Bucket 达到样本数，
并记录各组的 KV 峰值和样本数。标定遍历指定的 workload 和代表分界，结束后恢复初始切分。
匹配的文件默认复用，`--force` 重采。Schema 2 要求模型权重与配置、GPU 顺序与驱动、
软件版本、Attention、调度和 KV 配置匹配。升级前生成的 Profile 需重新标定。

完成后停止标定服务，保持模型、初始分界和 serving 参数一致，使用
`MOLINK_MODE=adaptive` 和 `VLLM_PP_ADAPTIVE_PROFILE="$PWD/runtime/profile/profile.json"` 启动。
决策窗口按 Batch Size、Context Length、Prefill Tokens、Decode Tokens 分桶，再按步数
汇总预测。饱和窗口的实测输出速率用于标定；供给不足时用观测速率限制可实现吞吐。
在线耗时和误差使用 `ewma_max_age` 配置有效期，默认 60 秒，过期后回退到分级或离线估计。
资源监控通过本机快照发布，分界、KV 容量或迁移窗口改变后只接受当期快照和样本。
`decision.log` 记录候选吞吐、实测输出速率误差、有效批次、Preemption 概率、迁移分项成本、
净输出 token、回本时间与拒绝原因。Gate 期间的预计输出损失与请求排队时长分别记录。

| `VLLM_PP_ADAPTIVE_MODE` | 决策依据 |
| --- | --- |
| `static` | 保持初始切分。可读取滑窗统计并手动迁移 |
| `compute-only` | 按阶段算力瓶颈选切分，保留当前权重和活跃 KV 的物理约束 |
| `compute-kv` | 加入 KV 需求、可承载的有效批次和 Preemption 重算时间 |
| `cost-aware` | 加入流水线重叠、通信、迁移时间、暂停及后台干扰，以净输出 token 决策 |
| `full` | 在 Cost-aware 上加入 Admission Gate 回收时间和该时段的输出损失 |
| `oracle-replay` | 按 `VLLM_PP_ADAPTIVE_REPLAY` 指定的 JSON 计划迁移 |

Replay 文件示例为 `[{"at_seconds":20,"boundary":18},{"at_seconds":60,"boundary":16}]`。
时间从调度器启动计算，按决策间隔检查并按计划顺序执行。允许关闭资源监控或省略 profile。

可在 `VLLM_PP_ADAPTIVE_CONFIG` 分别设置 `auto_schedule:false`、`migration_enabled:false`、
`admission_control:false` 或 `ewma:false`。其中 `migration_enabled:false` 保留候选预测和日志，
也适用于 Replay。设置 `VLLM_PP_RECONFIGURE_ENABLED=0` 关闭动态 PP 扩展，启动脚本交由 vLLM
选择编译、CUDA Graph 与 Attention 后端。

管理接口：`GET /molink/monitor`、`/resource_status`、`/adaptive/status`、
`/migration_capacity?boundary=18`、`/admission`；
`POST /molink/reconfigure`、`/resize_kv`、`/admission`。
Admission Gate 使用有期限的租约，限制新请求进入而让已运行请求排空。

## Runtime 开销

每个 Layer Group 将多个逻辑 block 紧凑地存入同一个 slab，以逻辑 block ID 查询物理地址。
RTX 3090 Ti 上的默认 PyTorch CUDA 分配器从共享的 20 MiB segment 分配小于 10 MiB 的大池请求。
对于 512 KiB 和 128 KiB 的 stack payload，独立小块在 Layer Group 退休后仍可能与活跃数据共用
segment。10 MiB slab 允许整块回收。缩容在已排空的 worker 上填补物理空洞，更新地址表后释放尾部
slab。KV 容量模型按每个 Layer Group 的整 slab 计费。迁移预检同时扣除入站权重与传输缓冲区，
并分别使用设备空闲显存、分配器可回收缓存和 KV slab 尺寸。地址表属于运行时元数据。

稳态 PP 通信保留原生异步 handles。开始迁移前，Engine 执行 keep pause 并排空 batch 队列，
两个 worker 分别清空已提交的 PP 通信，随后启动迁移通信与后台线程。最终 keep pause 等待
迁移通信结束并清除 pending event，提交后恢复推理。Scheduler 在事务开始时向两端发送完整
Generation 快照，并按分配变化发送带事务编号和版本的增量。迁移源端用 Scheduler 的物理 slot
范围和 CoW 目的 block 更新 Dirty Bitmap。

Native Matched 可分别测量 Batch Invariant 和 FlashInfer Sampler。Batch Invariant 为带载迁移提供
固定的计算路径。MRv2 仅在无 per-request seed、无需处理后 logprobs、且 batch 内没有 greedy
请求时使用 FlashInfer 的 Top-K/Top-P 分支。在线运行使用 Batch Invariant 和 MRv2 默认采样路径。

CUDA Graph 需要在 drain 后停止 replay，完成权重、层范围及地址表更新后重新 capture。
捕获涉及输入与输出缓冲区和 GPU allocator graph pool；其时间和显存峰值应计入迁移成本。
FlashAttention 使用连续的 KV 基址、布局和 block 索引；Layer Group slab 当前通过
Triton 的地址表传入 KV 读写路径。

### 正式性能矩阵

在独立 Python 3.12 环境安装同版本的原生 CUDA 12.9 wheel。使用同一份依赖锁文件，
并以充足的共享内存启动对照，例如容器的 `--shm-size=1g`。

```bash
uv venv --python 3.12 runtime/native-venv
uv pip install --python runtime/native-venv/bin/python --no-deps \
  -r requirements/runtime-cu129.txt
uv pip install --python runtime/native-venv/bin/python --no-deps \
  'https://github.com/vllm-project/vllm/releases/download/v0.29.0/vllm-0.29.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl'
uv pip check --python runtime/native-venv/bin/python
```

对每个模型，在 Manual 模式按两种容量策略各生成一个 Profile。标定与矩阵都使用
`--block-size 16 --max-model-len 4096 --max-num-seqs 64 --max-num-batched-tokens 2048
--gpu-memory-utilization 0.8 --no-enable-prefix-caching`。Fixed Blocks 另加
`--num-gpu-blocks-override 3072`。启动 Manual 服务后，用上面的 Profiling 命令
分别保存两个模型的 `fixed-blocks/profile.json` 和 `fixed-budget/profile.json`。

```bash
export CUDA_VISIBLE_DEVICES=0,1 VLLM_PP_LAYER_PARTITION=16,16
RUN=runtime/overhead-formal
mkdir -p runtime
.venv/bin/python benchmarks/overheads/molink_matrix.py \
  --model-profile /path/to/llama7b runtime/profile/llama7b/fixed-blocks/profile.json \
    runtime/profile/llama7b/fixed-budget/profile.json \
  --model-profile /path/to/llama31 runtime/profile/llama31/fixed-blocks/profile.json \
    runtime/profile/llama31/fixed-budget/profile.json \
  --original-python runtime/native-venv/bin/python --out "$RUN" \
  --fixed-blocks 3072 --slo-ttft-ms 1500 --slo-tpot-ms 100 \
  >"$RUN.log" 2>&1 &
printf '%s\n' "$!" >"$RUN.pid"

# 查看、停止、汇总
tail -f "$RUN.log"
kill -TERM "$(cat "$RUN.pid")"
.venv/bin/python benchmarks/overheads/molink_summary.py "$RUN"
```

默认矩阵使用 128/2048 输入、256 输出、8/32/64 并发、30 秒预热、120 秒测量和三次重复。
每组以固定数量的客户端闭环供给；吞吐只计测量窗口内的流式输出，延迟统计覆盖窗口内提交的
请求及其排空结果。原始 JSON 记录完成数、窗口结束时在途数、延迟分位数、Goodput、GPU
利用率、时钟、温度、KV 容量、请求队列和 Preemption。汇总比例以输出吞吐的重复试验均值计算。
原生 KV 物理值按连续 tensor 的 storage 大小计算，MoLink 使用 worker 记录的 slab 大小。

详细计数建议单独短测。矩阵加 `--diagnostics` 可在测量前后采集 MoLink 和
Native Matched 的计数与 Scheduler Step Time。NCCL kernel 时间使用与主测一致的 serving 配置和独立短测，
启动时加入 `--profiler-config '{"profiler":"torch","torch_profiler_dir":"runtime/nccl-trace"}'`，
依次调用 `POST /start_profile`、运行 `molink_serving.py`、调用 `POST /stop_profile`，然后执行
`.venv/bin/python benchmarks/overheads/molink_summary.py runtime/nccl-trace --nccl-traces`。
报告中每个 trace 的 NCCL 时间为该 rank GPU kernel 时长之和。

Attention 微基准使用两种 KV head 配置、请求批次 1/8/16/32/64，以及
128/1024/2048/4096 token 的上下文。Prefill 采用 128-token chunk，Mixed 批次混合该 chunk
与单 token Decode。通过 `.venv/bin/python benchmarks/attention_benchmarks/molink_addressed.py
--out runtime/attention.jsonl` 执行。与 BF16 Batch Invariant 运行匹配时设置
`VLLM_BATCH_INVARIANT=1`。

Manual 服务可用以下命令验证扩缩容、两种迁移方向、KV digest 和迁移前后的 greedy token。
需要校验稳态计数时，在服务端开启 `VLLM_PP_RECONFIGURE_DIAGNOSTICS=1`。

```bash
.venv/bin/python benchmarks/overheads/molink_migration_check.py \
  --url http://127.0.0.1:8000 --model /path/to/llama --gate --diagnostics
```

## 目录

- `vllm/distributed/pp_reconfigure/`：迁移、KV 管理、准入、监控、校准与控制命令。
- `vllm/distributed/pp_reconfigure/adaptive/`：成本模型、优化器、在线调度、TEE 接口。
- `vllm/entrypoints/serve/dev/molink/`：管理 API 与调度器生命周期。
- `vllm/v1/`、`vllm/model_executor/`：推理引擎和模型集成。
- `scripts/serve.sh`：统一启动入口。
- `requirements/`、`csrc/`、`cmake/`、`rust/`、`tools/`：依赖和上游构建支持。

运行数据写入被 Git 忽略的 `runtime/`；模型权重、日志和校准产物不属于发布源码。
许可证为 Apache-2.0，见 `LICENSE`。
