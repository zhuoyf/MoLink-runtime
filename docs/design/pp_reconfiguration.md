# MoLink Runtime

基于 **vLLM 0.29.0+molink.cu129** 的动态 Pipeline Parallel 推理运行时。
当前动态调度和 Profiling 面向本地 Llama-2-7B、PP=2、TP=1、V2 Model Runner、
BF16、eager 和 Triton Attention。CUDA 内核使用同版本预编译 wheel。

保留异构 GPU 状态采集、Profiling、在线成本更新与切分点选择；
权重迁移、非连续 Attention、Layer Stacking、KV Shrink/Expand、历史 KV、
Dirty Bitmap、增量 Patch、安全 Commit，以及显存预检、Admission Gate 和恢复机制。
TEE 只保留扩展接口，运行时安全模式为 `off`。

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
| `observe` | 开启监控与只读接口。提供 Profile 时计算候选分层与收益 |
| `manual` | 开启监控，使用管理接口发起迁移与标定 |
| `adaptive` | 加载 Profile 并按策略自动迁移，也可配置 Oracle Replay |

省略 `MOLINK_MODE` 时沿用各环境变量配置。开发控制接口默认只监听本机。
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
| `VLLM_PP_RECONFIGURE_LOG_DIR` | 迁移事务日志，默认 `runtime/migrations` |
| `HETVLLM_RESOURCE_MONITOR=0` | 关闭资源监控和计时采样 |
| `HETVLLM_RESOURCE_MONITOR_INTERVAL=2` | worker 资源采样间隔（秒） |
| `HETVLLM_RESOURCE_MONITOR_LOG` | 可选节点监控日志目录 |
| `VLLM_PP_ADAPTIVE_PROFILE` | 预测调度使用的离线 Profiling 文件 |
| `VLLM_PP_ADAPTIVE_MODE` | 调度模式，提供 profile 时默认为 `full` |
| `VLLM_PP_ADAPTIVE_CONFIG` | JSON 策略参数，如 `{"horizon":60,"cooldown":30,"min_gain":0.05,"confirm_windows":2}` |
| `VLLM_PP_ADAPTIVE_WINDOW=15` | Scheduler 负载观测窗口（秒） |
| `VLLM_PP_ADAPTIVE_INTERVAL=5` | 自动决策间隔（秒） |
| `VLLM_PP_ADAPTIVE_LOG_DIR` | 调度日志，默认 `runtime/adaptive` |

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

## 目录

- `vllm/distributed/pp_reconfigure/`：迁移、KV 管理、准入、监控、校准与控制命令。
- `vllm/distributed/pp_reconfigure/adaptive/`：成本模型、优化器、在线调度、TEE 接口。
- `vllm/entrypoints/serve/dev/molink/`：管理 API 与调度器生命周期。
- `vllm/v1/`、`vllm/model_executor/`：推理引擎和模型集成。
- `scripts/serve.sh`：统一启动入口。
- `requirements/`、`csrc/`、`cmake/`、`rust/`、`tools/`：依赖和上游构建支持。

运行数据写入被 Git 忽略的 `runtime/`；模型权重、日志和校准产物不属于发布源码。
许可证为 Apache-2.0，见 `LICENSE`。
