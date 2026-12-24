# MoLink 的普通推理与 SCX 端云推理

在启动时设置 `MOLINK_SECURITY`。每个服务只运行一种模式，调用方不能在请求里关闭安全检查。
两种模式使用相同的 OpenAI 接口。启动后用 `curl -fsS http://127.0.0.1:8000/molink/security` 确认模式。

| 选项 | 运行方式 |
| --- | --- |
| `plain`（默认） | 沿用原有的 [MoLink PP2](pp_reconfiguration.md)。KV 迁移可以独立配置 mTLS。 |
| `scx` | 可信边端运行 vLLM，独立的云端 GPU 处理编码后的注意力和 KV。双方通过 TLS 1.3 双向认证。 |

## 信任边界和代价

假设边端主机、GPU、本地客户端、模型和密钥可信，网络和云端均不可信。
**不要将云主机作为 vLLM 的 PP、TP 或 Ray 节点加入边端。**
边端 API 和 PP 进程间通信限于本机。云端只开放 SCX 端口，不需要模型目录。
外地客户端如需访问边端 API，应另行建立经过认证的加密通道，避免转发明文 HTTP。

1. 边端完成分词、嵌入、打乱行顺序后的 QKV 投影、行顺序恢复及 RoPE。
   每个请求在每个全局层使用独立的通道置换。两个本地 PP 进程共享会话密钥，
   重新分层时可继续读取同一编码的 KV。请求结束或被抢占时释放对应的置换。
2. 云端收到布局、公开会话标识、层范围、查询长度、上下文长度、逻辑页号和编码后的 Q/K/V。
   云端按全局层号维护分页 KV，执行 Triton 因果注意力并返回编码结果。
   消息不带提示词、token ID、请求 ID、原始残差、置换密钥、权重或 logits。
3. 边端独立计算编码注意力，核对响应序号、层号和每个返回值的全部位。
   校验通过后使用云端结果，逆置换并完成输出投影、FFN、采样。边端预先确定返回张量大小，
   不反序列化云端 Python 对象。证书、链路、顺序或结果校验失败会中止推理，
   不自动改用 `plain`。运行时错误可能使引擎退出，需检查两端后重启边端。

**SCX 通道置换有保密性边界。** TLS 保护传输，云端作为 TLS 终点能看到编码值、
长度、访问模式和时间信息。置换保留数值与部分相关性，不能提供针对任意恶意云端的密码学机密性保证。
这套实现也无法阻止云端保存这些观测或拒绝服务。若业务要求云端无法推断任何输入信息，
应将计算留在可信环境。

**边端仍需容纳全部模型和本地编码 KV，并重算每层注意力。**
这样可以拒绝主动篡改的结果，同时会增加网络往返、显存和计算开销。
每层都有一次端云往返，不能据此假设获得论文中的性能收益。
逐位检查要求两端的 GPU 和算子数值行为一致，建议使用相同型号 GPU、同一版本代码、CUDA、PyTorch 和 Triton。
若不同硬件产生舍入差异，服务同样会拒绝结果。

## 两卡快速验证

先按 [运行时安装说明](pp_reconfiguration.md#安装) 准备环境。在仓库根目录操作。
以下示例在一台可信测试机上用两张 GPU 模拟两个节点。将 `MODEL` 替换成本地模型路径，
在各终端设置同样的变量。

```bash
export MODEL=/path/to/llama
export TLS_ROOT="$PWD/runtime/scx-test"
```

在边端生成一套七天有效的本地测试证书。脚本要求目标目录尚不存在，使用 OpenSSL 生成两套独立 CA，
并删除 CA 私钥。

```bash
bash scripts/create_molink_scx_certs.sh "$TLS_ROOT"
```

| 目录 | 允许的部署位置 | 文件 |
| --- | --- | --- |
| `edge/` | 可信边端 | `ca.crt`、`pp0.crt`、`pp0.key` |
| `cloud/` | 云端 | `ca.crt`、`pp1.crt`、`pp1.key` |
| `edge-pp/` | 仅可信边端 PP2 迁移 | 独立的 `ca.crt` 和本机两个 PP 身份 |

实际分机部署时，仅向云端安全分发 `cloud/`，禁止复制整个证书目录或挂载边端工作区。
每个部署使用专属 CA，客户端证书需要 `clientAuth` 和 DNS SAN `molink-pp-0`，
服务端需要 `serverAuth` 和 DNS SAN `molink-pp-1`。身份按角色验证，独立于传输地址。
本地 PP 迁移和 SCX 不能共用 CA。测试证书仅用于验证。

### 1. 启动云端注意力服务

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD" .venv/bin/python \
  -m vllm.distributed.pp_reconfigure.scx \
  --host 127.0.0.1 --port 16444 --tls-dir "$TLS_ROOT/cloud" --max-kv-mib 16384
```

分机时将 `--host` 改为云端实际监听的 IPv4 地址，指定云机上的 GPU 和证书目录。
一个服务同时接入一个边端引擎，最多两个本地 PP 身份。`--max-kv-mib` 限制云端 KV slab
预算，不包含 CUDA 上下文、激活值及工作区。若预算不足，减小边端块上限或增加云端预算。

### 2. 启动可信边端

```bash
CUDA_VISIBLE_DEVICES=0 MOLINK_SECURITY=scx \
MOLINK_SCX_HOST=127.0.0.1 MOLINK_SCX_PORT=16444 MOLINK_SCX_TLS_DIR="$TLS_ROOT/edge" \
  bash scripts/serve.sh "$MODEL" \
  --max-model-len 512 --max-num-seqs 8 --max-num-batched-tokens 128 \
  --num-gpu-blocks-override 128 --gpu-memory-utilization 0.8
```

分机时将 `MOLINK_SCX_HOST` 改为上一步的云端地址。边端单卡使用 `native-matched`。
服务就绪后在边端的另一终端验证。

```bash
curl -fsS http://127.0.0.1:8000/molink/security
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"prompt\":\"The capital of France is\",\"max_tokens\":16,\"temperature\":0}"
```

`/molink/security` 返回的 `mode` 应为 `scx`，`transport` 为 `mtls-tls1.3`，
`verification` 为 `bitwise`。该接口显示配置，实际握手和计算校验发生在引擎中。

### 3. 切回普通模式

停止上一个边端后启动普通 PP2 服务。普通模式不需要云端进程或证书。
下面显式关闭前缀缓存并使用相同的算子，方便逐 token 对照。

```bash
CUDA_VISIBLE_DEVICES=0,1 MOLINK_SECURITY=plain MOLINK_MODE=manual \
VLLM_PP_LAYER_PARTITION=16,16 \
  bash scripts/serve.sh "$MODEL" --no-enable-prefix-caching \
  --max-model-len 512 --max-num-seqs 8 --max-num-batched-tokens 128 \
  --num-gpu-blocks-override 128 --gpu-memory-utilization 0.8
```

## SCX 与动态 PP2 一起使用

需要两张可信边端 GPU，另配一张云端 GPU。在边端用下面的启动命令替换单卡命令。
示例适用于 32 层 Llama。若云端在另一台机器上，设置 `MOLINK_SCX_HOST`。
本机 PP 迁移只传输编码 KV，沿用独立的 mTLS 数据通道。云端 KV 以全局层号索引，
改变 PP 分界时无需移动云端缓存。

```bash
CUDA_VISIBLE_DEVICES=0,1 MOLINK_SECURITY=scx MOLINK_SCX_EDGE_PP=2 MOLINK_MODE=manual \
MOLINK_SCX_TLS_DIR="$TLS_ROOT/edge" VLLM_PP_RECONFIGURE_KV_TLS_DIR="$TLS_ROOT/edge-pp" \
VLLM_PP_LAYER_PARTITION=16,16 VLLM_PP_RECONFIGURE_DIAGNOSTICS=1 \
  bash scripts/serve.sh "$MODEL" \
  --max-model-len 512 --max-num-seqs 8 --max-num-batched-tokens 128 \
  --num-gpu-blocks-override 128 --gpu-memory-utilization 0.8
```

从另一终端运行迁移检查。该检查实际改变层分配和 KV 容量，限测试实例使用。

```bash
PYTHONPATH="$PWD" .venv/bin/python benchmarks/overheads/molink_migration_check.py \
  --url http://127.0.0.1:8000 --model "$MODEL" --expect-kv-transport mtls \
  --gate --diagnostics
```

`MOLINK_SCX_EDGE_PP=2` 省略 `MOLINK_MODE` 时默认为 `molink-static`。
使用 `native-matched` 时没有动态迁移，不需要 `edge-pp/`。进行自适应调度前，
在相同的模式和硬件、链路条件下重新 [标定](pp_reconfiguration.md)。
新生成的 SCX Profile 包含模式和置换策略，切勿套用普通推理的性能数据。

## 支持范围和复现

- 原生因果 `LlamaForCausalLM` 和 `Qwen2ForCausalLM`，动态迁移限 Llama。
  支持统一的全注意力 KV、MHA/GQA、BF16 或 FP16。默认脚本为 BF16。
- 可信边端使用 V2 Model Runner、eager、`TRITON_ATTN`、Batch Invariant、TP=DP=CP=1。
  不能启用前缀缓存、外部 KV 连接器、量化、LoRA、推测解码、滑动窗口、QK 归一化或自定义远程模型代码。
- 每层传输上限 512 MiB，单次套接字操作超时 60 秒。云端无需加入任何分布式进程组。
  边端只允许本机回环 API，客户端不能用请求参数打开明文回退。

使用固定的 8 个公开测试输入，包含中英文、代码、单 token、重复和分块预填充。
先在普通模式记录，再重启为 SCX 模式比较。对照文件必须是新路径。
脚本会检查服务模式、生成长度、有限 logprob 和逐个 token ID，并报告最大 logprob 差值。

```bash
.venv/bin/python benchmarks/overheads/molink_scx_check.py \
  --model "$MODEL" --record runtime/plain.json
# 切换到 SCX 模式后运行
.venv/bin/python benchmarks/overheads/molink_scx_check.py \
  --model "$MODEL" --compare runtime/plain.json
# 运行协议、编码、故障、GPU 分页注意力及原有 MoLink 回归测试
PYTHONPATH="$PWD" .venv/bin/python -m pytest -q tests/v1/engine/test_molink_*.py tests/test_envs.py
```

## 上游来源与实现差异

本分支移植了 [SCX（SIGCOMM 2025）](https://doi.org/10.1145/3718958.3750509)
开源仓库中 [Llama](https://github.com/yuanmu97/scx/blob/b88f621d8d1b222c1aeaf186d2f35cda52a2f94c/scx-vllm/scx/models/llama_scx.py)
和 [Qwen2](https://github.com/yuanmu97/scx/blob/b88f621d8d1b222c1aeaf186d2f35cda52a2f94c/scx-vllm/scx/models/qwen2_scx.py)
的行置换、RoPE 后头内通道置换、编码 KV 和输出逆置换路径。
原始代码版权归 Mu Yuan（袁牧）所有，见 [MIT 许可](../../vllm/distributed/pp_reconfigure/scx/LICENSE-SCX)。
这里将可信计算放到边端，将置换按请求和层隔离，接入现有 MoLink 分页 KV、动态 PP、
独立云端协议与边端校验。覆盖的是公开的 SCX-vLLM 注意力路径，论文中的其他调度和性能优化未在此复现。

| `MOLINK_SCX_PERMUTATION` | 行为 |
| --- | --- |
| `aligned`（默认） | Q 和 K 共享每 8 个通道内的置换，V 在整个头内独立置换。缩小 Q/K 的置换范围以保留实测 Ampere 低精度点积的累加分组。 |
| `reference` | 按上游方式，在整个头内对 Q、K、V 使用同一置换。低精度浮点求和次序可能改变，进而改变接近并列时的贪心选择。 |

两种策略都逐位校验云端和边端的**同一编码注意力**。
这个校验与对比普通推理的生成结果是两项独立检查。

## 本次集成验证

使用同一台主机上的两张 RTX 3090 Ti 和独立进程，模型为 BF16。单卡边端和云端各用一张卡。
测试本地 PP2 时，云端进程与第二个 PP 进程共享一张卡，使用独立的 TLS 连接。
该环境验证了协议和运行时行为，未测量跨物理主机或公网部署的性能。

| 检查 | 实测结果 |
| --- | --- |
| Llama-2-7B、Llama-3.1-8B，默认 `aligned` | 给上面的记录与比较命令都加上 `--output-len 64`。单卡边端每个模型各比较 3 轮，共 3,072 个生成 token，ID 全部相同，最大 logprob 差值为 0。 |
| 32 层 Llama 的 PP2 在线迁移 | 对两款模型各验证 16 个流式请求、KV 缩容与恢复、空闲和带负载移动分界。迁移前后输出一致，和普通模式的 token 摘要相同。 |
| Llama-2-7B 聊天 | 中文输入的贪心、固定种子采样和流式输出与普通模式一致。 |
| Qwen2 | 使用随机初始化的 4 层小模型做接口和数值测试，256 个生成 token 对齐。未评估预训练 Qwen2 的质量。 |
| 带有效证书的错误响应 | 测试云端在正常请求后将一个返回值翻转一位。边端拒绝该响应，HTTP 返回 500，没有生成内容。 |

测试结果只覆盖上述输入、硬件和算子。启用 `reference` 时，在 8B 上实际观察到部分贪心 token
与普通模式不同，复现实验应记录所用的置换方式。
