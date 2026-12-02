# MoLink Runtime

基于 **vLLM 0.29.0+molink.cu129** 的动态 Pipeline Parallel 推理运行时。
当前动态重配置路径支持本地 Llama、PP=2、TP=1、V2 Model Runner、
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
CUDA_VISIBLE_DEVICES=0,1 bash scripts/serve.sh /path/to/llama \
  --max-model-len 512 --max-num-seqs 8 --max-num-batched-tokens 128 \
  --num-gpu-blocks-override 128 --gpu-memory-utilization 0.8
```

默认监听 `127.0.0.1:8000`，启动脚本将其余参数透传给 `vllm serve`。
在线迁移使用 V2、eager、Triton Attention 和 Batch Invariant，启动后可以手动迁移。
关闭动态 PP 扩展时，启动脚本使用原生的 Attention 和编译配置。
服务启用开发控制接口；仅向受信任的管理网络开放。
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

先在空闲设备上校准通信，使用与服务相同的 GPU 顺序和 NCCL 环境：

```bash
mkdir -p runtime/profile
.venv/bin/python -m torch.distributed.run --nproc-per-node 2 \
  -m vllm.distributed.pp_reconfigure.network_profile \
  --output runtime/profile/network.json
```

然后启动专用于校准的服务（暂不设置 `VLLM_PP_ADAPTIVE_PROFILE`），运行：

```bash
.venv/bin/python -m vllm.distributed.pp_reconfigure.profile \
  --model /path/to/llama --stack 2 --out runtime/profile
```

校准选择初始切分与最多三个代表性切分，采集纯 Prefill、纯 Decode、混合批次和双向
迁移时间，随后恢复初始切分。匹配的文件默认复用，`--force` 重采。
完成后停止校准服务，以相同配置重启并设置
`VLLM_PP_ADAPTIVE_PROFILE="$PWD/runtime/profile/profile.json"`。
模型配置、dtype、stack、Batch Invariant 和 GPU 顺序须匹配。在线 EWMA 在进程内
校准阶段耗时、流水线重叠和迁移开销。候选吞吐、预计迁移期间输出、Gate 损失、净收益、
回本时间和拒绝原因记录在 `decision.log` 中。

| `VLLM_PP_ADAPTIVE_MODE` | 决策依据 |
| --- | --- |
| `static` | 保持初始切分。可读取滑窗统计并手动迁移 |
| `compute-only` | 按阶段算力瓶颈选切分，保留当前权重和活跃 KV 的物理约束 |
| `compute-kv` | 加入窗口 KV 峰值与增长预测 |
| `cost-aware` | 加入流水线重叠、通信、迁移时间、暂停及后台干扰，以净输出 token 决策 |
| `full` | 在 Cost-aware 上加入 Admission Gate 的回收等待和排队损失 |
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
