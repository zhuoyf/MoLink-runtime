# MoLink 双卡动态流水线实验

这里的代码测量 GPU 被其他进程部分占用时，在线调整 Llama 3.1 8B 层分界能否挽回
实际交付的输出。研究问题、时长、对照、选择规则和主检验见 [实验方案](PROTOCOL.md)。
主比较使用本仓库原生 full 调度器和独立标定选出的固定分界。只用标定数据选参数。

## 环境

从仓库根目录运行。使用本仓库的可用 CUDA 构建、Python 3.12 虚拟环境
`.venv`、两个空闲 GPU 和本地的 32 层 Llama 3.1 8B 权重。需要
`torch`、`aiohttp`、`numpy`、`prometheus-client`、`nvidia-ml-py`、Bash 和 curl。
程序选物理卡 0 和 1，使用本机端口 27410，可通过 `MOLINK_PORT` 指定其他空闲端口。
请使用干净的环境，清除其他实验遗留的 VLLM、MoLink、HETVLLM 和 NCCL 覆盖参数。
请为长时间独占双卡、原生共享内存和散热预留条件。不要在共享生产服务上运行。

按实验方案版本 2，每 50 ms 外部 CUDA 进程在两卡各提交 11 次 360 万周期等待。
额外竞争阶段，再向一侧提交 4 个包含矩阵乘法、双向拷贝及等待的单元。
没有设置机器功耗上限、风扇、
全局时钟或 MPS。时隙调度在客户端进程独立线程执行，使用单调时钟，不以推理完成
速度为准。温控触发、跳过和迟到都有记录。换硬件后先做新的负载和散热预实验。
[NVML 的利用率定义](https://docs.nvidia.com/deploy/archive/R550/nvml-api/structnvmlUtilization__t.html)
描述采样窗口内的活动时间，无法直接读出某个进程能获得的算力份额。

## 复现

先为本机生成模型和网络 Profile、96 条参考输出的 SHA-256、全部分界容量预检和
KV 迁移检查记录。模型指纹、GPU 和初始分层必须与服务匹配。该命令新建
`$OUT/profile`，已有同名目录会退出。下列路径按本机安装位置替换。

```bash
export MODEL=/workspace/model/Llama-3.1-8B
export OUT=runtime/reproduction
export PYTHONPATH="$PWD"
bash benchmarks/overheads/molink_pp/prepare.sh "$MODEL" "$OUT"
```

正式测量分两步。第一步运行 30 次独立的分界标定。第二步按组依次运行主实验、
匹配到达的开环验证、稳定与快速变化对照、单侧竞争对照。若主实验已经使用 16/16，
会自动省去重复的均分对照。省略阶段参数可按顺序执行全部步骤。每次调用均在前台运行。

```bash
bash benchmarks/overheads/molink_pp/study.sh "$MODEL" "$OUT" grid
bash benchmarks/overheads/molink_pp/study.sh "$MODEL" "$OUT" main open steady rapid edge even
```

每一阶段开始前都在 `manifest.json` 中保存运行参数和负载强度。希望一次冻结所有阶段时，先完成 grid，
然后执行下面的命令。已冻结的计划会由 study.sh 复用，不能用新结果覆盖。

```bash
for part in main open steady rapid edge; do
  .venv/bin/python -m benchmarks.overheads.molink_pp.campaign freeze "$part" --root "$OUT"
done
```

每轮启动独立进程，先测健康、空闲和起始分界。持续预热后不清空队列，正式期结束停止
新到达并等所有在途请求完成，检查健康、队列、通信、调度器和退出状态。失败会停止
后续采集。再次运行同一阶段会校验并跳过已完整记录的轮次。经检查确定为外部中断、
输入错误或冻结条件不满足时，才能用下列方式保留旧现场并重试。重试后重新执行该阶段
的 study.sh 做审计。服务自身失败需要计入结论并单独报告修复前后版本。

```bash
.venv/bin/python -m benchmarks.overheads.molink_pp.campaign run main \
  --root "$OUT" --model "$MODEL" --retry "$RUN_ID" "$DOCUMENTED_REASON"
```

## 统计与核对

仅读日志和 CSV 不需要启动 GPU 服务。将 `OUT` 指向含有 profile、grid 和目标阶段
目录的原始数据根目录，再运行分析。命令会核对文件摘要、执行顺序、请求编号和输出、
开环时间戳、每秒后台任务、迁移回执和窗口 token 边界。在摘要或轨迹不匹配时出错退出。

```bash
.venv/bin/python -m benchmarks.overheads.molink_pp.analyze main \
  --root "$OUT" --output "$OUT/tables/main"
.venv/bin/python -m pytest -q tests/benchmarks/test_molink_pp.py
```

| 文件 | 内容 |
| --- | --- |
| `profile/network.json` 和 `profile/profile.json` | NCCL 与算子标定，含模型和设备的运行条件 |
| `grid/selection.json` | 每个共同可行分界实测的三种稳态速率、加权固定分界及逐状态选择 |
| `<阶段>/manifest.json` | 顺序、种子、参数、代码提交和输入摘要 |
| `<阶段>/<轮次>/events.jsonl` | 请求结果与摘要、时间、每秒 GPU 记录、计数、健康与排空 |
| `<阶段>/<轮次>/lifecycle.json` 和 `server.log` | 启动、服务环境、退出与原始日志 |
| `<阶段>/<轮次>/adaptive/` 和 `migrations/` | 调度决策、结果与各阶段事务计时，按方法生成 |
| `<阶段>/<轮次>/portfolio.jsonl` | 外部候选集对照的观测、判断和切换 |
| `tables/<阶段>/runs.csv` | 每轮一行，包括完成率、吞吐、延迟、达标速率、温度和降频 |
| `phases.csv`、`moves.csv`、`seconds.csv` | 分段速率、实际迁移和每秒交付量，无迁移时省略 moves |
| `summary.json` | 配对估计、区间、方向、符号检验、主判据和未完成尝试 |

所有阶段均以 `[0, duration)` 计窗口。吞吐分母为秒数，分子为实际到达客户端的
输出 token 数。预热请求跨界续发部分计入，排空期续发部分排除。`inclusive_tps`
包含预热、正式期和排空的全部交付。`completed` 包含预热，`arrivals` 和延迟仅取
正式期到达请求，包括其排空尾部。开环 TTFT 从计划到达算至首 token，TPOT 为
首末 token 时间差除以输出数减一。流式最大间隔按相邻非空数据块统计。
`goodput_1500_100` 为每秒满足 1,500 ms TTFT 和 100 ms TPOT 且在窗口内完成的请求数。
CSV 中延迟为 ms，时间为秒，比例为 0 到 1，利用率与风扇为 0 到 100。
`resource_conflicts` 只接受配置在采样中改变时的资源快照 503，推理 API 的非 200
返回均按错误处理。

`summary.json` 的 `exposure_balance` 给出各策略分卡的额外任务执行比例、
各区组内所有策略间的最大比例差和分卡最大差。全部时隙数为按计划给定的分母，
未执行的工作计入缺口。仅对称背景的阶段没有该差值。

`migrations` 统计与正式窗口相交的成功事务，`all_moves` 也计预热和排空事务。
`total_ms` 覆盖后台传输与清理，`pause_ms` 仅量化最终提交前暂停至恢复的区间，
`enter_pause_ms` 另列进入在线迁移时的暂停调用。三者不能相加。双卡同机模拟的
结论仅适用于实测配置，不能代表跨机迁移、节点整机退出或信任边界变化。

## 单独复核连续竞争

`sustained` 是探索性补充，默认不会运行。它使用首版的竞争强度和首版
`$OUT/v1/grid/selection.json` 下的两列受压速率，两个方向等权重新选固定分界。
当前设备的标定表已包含在实测记录包中。更换硬件时，使用提交
`7478a2b35c` 的 `study.sh` 及同一份 Profile 在单独的 `$OUT/v1` 下仅执行
`grid`，再切回当前代码。先验证持续负载的热稳定性，避免在运行中的服务上执行。
在该场景的独立时间窗里，负载从一侧切换至另一侧，不插入对称背景段。

```bash
bash benchmarks/overheads/molink_pp/study.sh "$MODEL" "$OUT" sustained
```

复核已有记录时只需使用分析模块。带有已冻结运行计划的目录应使用其
`manifest.json` 中记录的代码提交继续采集。不同版本的测量代码摘要会触发检查。

## 同一强度下的持续竞争

以下两项为单列的探索性验证，均使用新版测量设置和 `$OUT/grid/selection.json`。
都要求每卡每时隙 11 次共同等待，受压侧另加 4 个工作单元。

- `alternating` 采用 6 个新种子和 5 段各 240 秒的连续竞争。按当轮两侧受压
  时长选最优固定分界。相邻两个区组的运行顺序和受压方向互换。
- `sustained_v2` 复用 `sustained` 的种子、两段各 90 秒的竞争位置和方法顺序，
  使用新版强度及新版受压列等权选出的固定分界。各批保留独立记录，不合并检验。

```bash
bash benchmarks/overheads/molink_pp/study.sh "$MODEL" "$OUT" alternating sustained_v2
```
