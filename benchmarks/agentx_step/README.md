# 如何复核在线并行度切换

## 实验总览

- [逐项结果和审阅入口](RESULTS.md) 包括三种批量、两个方向的恢复时间、迁移与全窗发送、单卡峰值和增量。
- [108 个工况](matrix.csv) 与 [102 组比较](comparisons.csv) 可直接下载分析。各阶段的 [逐卡及逐请求数据](results/) 保留配对、异常和对照标识。
- 只复核历史数据可在 Python 3.12 虚拟环境中执行 `.venv/bin/python -B benchmarks/agentx_step/summary.py --check`。

审阅时可沿主线从 [#6](https://github.com/weierkeji/dynamic-vllm-v1/pull/6) 读至 [#18](https://github.com/weierkeji/dynamic-vllm-v1/pull/18)，再读 [#20](https://github.com/weierkeji/dynamic-vllm-v1/pull/20) 至 [#23](https://github.com/weierkeji/dynamic-vllm-v1/pull/23)。[#19](https://github.com/weierkeji/dynamic-vllm-v1/pull/19) 从 #18 独立分出，只作整批延后清理的对照。

## 不使用 GPU 的复核

在要审阅的分支根目录运行以下命令。需要 Python 3.12，离线核算只用标准库。

```bash
uv venv --python 3.12 .venv
.venv/bin/python -B benchmarks/agentx_step/verify.py
```

`results/S*/` 每个目录对应一项实验。用 `sample,label,batch,source` 连接三个 CSV。

- `runs.csv` 包含逐轮耗时、通信和显存。主表只取 `sample=main`。其他标签单列，用于配对或补测。各列独立取中位数。原始驱动的 stage 编号和展示顺序可能不同。
- `cards.csv` 保留 8 个物理 rank 的 MiB 计数。按整机合计发送量，避免收发重复计数。`move_gib` 取安全检查结束到缓存发布的权重和缓存两段 TX，包含这段区间的控制流量。`full_gib` 从放行前采样到请求恢复前最后一次采样，包含排空期正常推理。两者均不含 CPU 到 GPU 的 PCIe 载入，不代表跨机网络流量。追平时的 TX 另见 `progress_tx_mib`。
- `peak_gib` 是窗口内 NVML 采样到的最高单卡整卡占用，含常驻工作区和两个 KV 池。`delta_mib` 是每张卡相对本卡切换起点的峰值增量再取最大值。采样可能漏掉瞬时峰值，最大间隔见 `max_gap_ms`。
- `requests.csv` 只保留请求索引、输入长度和对目标布局原生参照的比较。统计生成首 token 与参照首选相同、进入参照前五及八 token 全等的次数。相同输入反复出现，命中不能证明任意请求都能正确迁移。
- `elapsed_ms` 从控制器放行切点到所有目标副本确认恢复，包含区间内的计数器读取，排除事前启动、预热和首轮之前的准备。权重阶段含布局重排、修复及必要解绑。`first_step_ms` 和 `complete_ms` 从相同起点计到目标首步完成和整批输出完成。恢复确认并不等同于已经生成一个 token。

## 在线实验的运行条件

历史实验使用三台各有八张 H200 的机器，各自固定 B8、B16、B32。一台机器内同时预置一个 PCP8+DCP8 引擎与两个 PCP4+DCP4 引擎及通信组，一次只由一侧执行模型。正向从 P8 拆为两组 P4，反向合并回来。没有跨机 Decode 消费者。每批取 AgentX 142K 正式轨迹的前 N 个长请求，输入实长 44,780～57,403 token，切点 27,648，每请求生成 8 token。142K 是负载配置上限。

实验从历史驱动拆分。运行时、控制器和算子分别位于
[`vllm/v1/dynamic_cp`](../../vllm/v1/dynamic_cp/)、[`scripts`](scripts/) 和 [`kernels`](kernels/)。
`main` 内含 vLLM 0.32.0 源码和 GLM 适配，35 个模块的校验值与实测快照相同。
GPU 数值取自历史实验，未在拆分版本上重跑。模型、私有轨迹、运行日志和原生二进制不随仓库分发。

在线推理要从相应分支在本地构建可编辑安装。准备匹配 CUDA、PyTorch 和原生扩展的开发环境后，
在仓库根目录使用下列命令。源码导入保留了 v0.32.0 文件树，构建时显式指定版本。

```bash
VLLM_VERSION_OVERRIDE=0.32.0 uv pip install --python .venv/bin/python -e .
```

需要 H200 对等访问、CUDA 12、NCCL、NIXL、DeepEP、DeepGEMM、可用 NVML 计数器和足够的锁页主存。
两套权重的 CPU 映像合计约 1.02 TiB。

仅限可信、一次性、独占的八卡容器。开发模式会提供本地集体 RPC，禁止对外暴露端口或共享命名空间。请保留 Python 断言。脚本按设备 UUID 校验八张卡，依次启动 18140、18141 和 18180 三个本地端点，预热两种布局并执行一次正反向往返。先按本机环境设置好 RDMA 相关变量。工作目录请选短路径，以免超出 Unix 套接字地址长度。

```bash
# 事先指向有权使用的模型和本地输入。
export MODEL="$(realpath "$MODEL_DIR")"
export WORK="$(mktemp -d)"
install -m 600 "$PROMPTS" "$WORK/agentx-tokens.json"
bash benchmarks/agentx_step/scripts/bootstrap.sh
```

输入是由 8、16 或 32 个整数数组构成的 JSON，按模型词表预先分词，每条长度须超过切点加 512 并留出生成空间。更换负载时应单独标明来源。使用非计时校验时可设置 `CHECK_WEIGHTS=1`，不要混入计时记录。启动前请确保没有其他任务占用这些端口。运行结束或异常时销毁专用容器并回收临时卷，脚本中的服务进程会保留供本机排查。请勿提交工作目录、权重、地址记录、请求内容或输出。

## 安全边界

配置仅覆盖固定纯 Prefill 批、已知切点、受控独占源池。目标前缀和读者状态核验完成前，源端禁止接收其他工作。两侧权重和缓存可能共享物理页，暂停一个引擎不会自动提供通用的并发互斥。实验未验证故障回滚、在线抢占、混合解码批、外部异步信号或跨主机切换。
