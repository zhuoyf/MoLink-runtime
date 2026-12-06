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
