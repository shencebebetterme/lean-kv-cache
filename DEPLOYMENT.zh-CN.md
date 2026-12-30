# 验证权重发布前后的分页缓存

[English](DEPLOYMENT.md) · [安装锁定版本](README.zh-CN.md#从实际实现重新采集) · [上层记录格式](FORMAT.md) · [实时采集器](scripts/hf_monitor.py) · [工作进程权重接入](scripts/capture_deployment.py)

从第一次分配前的空池开始采集，保留完整事件历史。切换权重前先等待所有活跃请求结束。正常升级可以重置缓存，也可以驱逐闲置页。新权重挂载后先做一次冷启动，再让另一个请求在首个请求仍存活时复用前缀。策略允许旧页闲置，拒绝跨版本命中，即使所有已观测的分数都相同。

## 按可获得的证据选择接口

| [验证命令](scripts/verify_external.py)的输入 | 通过时证明的内容 | `Replay` 命名空间下的结论 |
|---|---|---|
| `cache.json audit.json` | 有界 v2 记录中的 K/V、载入和前向读数、参考分数，物理页安全性，两个来源的逐事件对应 | `good : KVCache.Isolated sample audit` 或否定命题 `bad` |
| `--physical audit.json` | 内存池、请求、分配代次、转移地址、版本与适配器隔离 | `safe : audit.Safe` 或 `poolRefuted` |
| `--physical audit.json --bindings bindings.json` | 物理页安全，并且每个请求在选定层上实际读到的权重身份与对应挂载一致 | `bound : KVCache.Deployed audit bindings` 或 `unbound` |

离线只需 Lean 4.35.0 和 Python 3.11 以上版本的标准库。

```sh
lake build
out=$(mktemp -d)
d=examples/deployment/large
python3 -S scripts/verify_external.py --physical "$d/audit.json" --bindings "$d/bindings.json" --write "$out/Pool.lean"
python3 -S scripts/verify_external.py --physical "$d/audit.json" --bindings "$d/bindings.json" --verify "$out/Pool.lean"

# 此处返回 1，并生成内核可复验的反例
d=examples/external/aba
python3 -S scripts/verify_external.py "$d/cache.json" "$d/audit.json" --write "$out/Expired.lean"
```

只有退出码 0 表示通过。1 表示已证明违反策略。2 表示输入、证书或工具出错，不能据此放行。证书头对每个输入文件的原始字节计算 SHA-256。`--write` 只创建新文件，`--verify` 逐字节比较证书并只运行重新生成的 Lean 源码。配对模式中的 `result` 和 `refuted` 保留原先 v2 的语义，联合结论看 `good` 或 `bad`。如果三个文件都有，可对同一份 `audit.json` 分别验证两个组合。

## 从工作进程的真实参数重放

按 README 安装 CPU 环境。下面的脚本生成本地合成样例，包含训练端和四个 rank 的独立 safetensors 快照。实际使用时替换成已有的 [WeightSync 发布清单](https://github.com/shencebebetterme/lean-weight-sync)。本程序从工作进程快照恢复投影参数。请另用 WeightSync 核验训练来源、工作进程逐字比对、发布标签、切换时序和探针结果。

```sh
out=$(mktemp -d)
.venv/bin/python scripts/fixture_release.py "$out/files"
.venv/bin/python scripts/capture_deployment.py "$out/files/release.json" --out "$out/run"
python3 -S scripts/verify_external.py --physical "$out/run/audit.json" --bindings "$out/run/bindings.json"

# 单独重采集 14,336 × 4,096 的 BF16 大矩阵样例
.venv/bin/python tests/live.py --large
```

默认样例有两个选定的 F16 层，每层的 gate、up 投影均为 384 × 128。[生成脚本](scripts/fixture_release.py)的 `--large` 选项改为一个选定的 BF16 层，两个版本共有 234,881,024 个投影参数，训练和工作端快照合计约 896 MiB，运行建议预留数 GiB 内存。两个样例都使用版本 41 和 55、合成提示词、实际的两层 Llama，按行平均切分为四份。未选定的参数由固定种子初始化。单个 CPU 模型重组并使用这些分片，未运行分布式推理集群。

[接入脚本](scripts/capture_deployment.py)检查工作进程文件的相对路径与 SHA-256、可选的 `weight_sync` 元数据、各 rank 确认的版本、形状、类型和复制后的逐字节读数。清单采用 `format = weight-sync-release-v1`，含 `world`、按层号排序的 `layers` 和发布顺序的 `releases`。层记录为 `id,width,intermediate,dtype`。每次发布的 `version` 对应一组 `workers`，各项含 `rank,ack,weights`。其中 `weights` 指定 `layout` 和 `files`，文件项含 `path,sha256`。`split` 读取 `model.layers.L.mlp.{gate,up}_proj.weight` 两项。`gate_up` 与 `up_gate` 都读取 `model.layers.L.mlp.gate_up_proj.weight`，分别按 gate 在前和 up 在前拆分。按 rank 升序拼接连续且行数相等的分片。

合成验证程序最多接入 11 次发布、32 个 rank、前八层中的若干层。选定矩阵形状及类型须一致，可用 BF16、F16 或 F32，输入宽度为 2 至 8,192 之间的偶数，中间高度为 1 至 32,768 且能按 rank 均分。每次发布每个 rank 最多 16 个文件、合计 512 MiB。合成模型的注意力及 MLP 矩阵元素数上限为 768 × 2²⁰。已有模型可直接使用下方进程内接口。

| [实测部署样例](examples/deployment) | 物理页检查 | 挂载与前向身份检查 |
|---|---|---|
| `good`、`large` | 两次冷启动，两次后续四 token 命中 | 全部选定矩阵与分片通过 |
| `bad` | 最后一次切换漏掉重置，请求 102 在版本 55 命中版本 41 的块 7 | 通过 |
| `drift` | 与正常记录完全相同 | 版本 55 挂载后、请求 103 命中前，最后一个 up 参数被改写，定位到第 1 层的分片 3 |

只在隔离的合成样例中使用 `--case bad` 或 `--case drift` 复现故障。`--pseudonymize` 演示在单次采集中对请求、token 和适配器编号重新编码。

## 完整记录小模型推理

```sh
out=$(mktemp -d)
.venv/bin/python scripts/capture_external.py --releases examples/external/releases.json --out "$out/cases" --case all
d="$out/cases/good"
python3 -S scripts/verify_external.py "$d/cache.json" "$d/audit.json"
python3 -S scripts/verify_external.py --physical "$d/audit.json" --bindings "$d/bindings.json"
```

[紧凑目录](examples/external/releases.json)要求 `projectionRows=8`、`projectionCols=4`，`releases` 恰有两个版本号严格递增的条目。每项包含 `version` 以及按行展开的 `gate`、`up`，每张矩阵 32 个无符号 16 位 BF16 编码字，数值须有限且结果符合 [v2 范围](FORMAT.md)。可改用 `--trainer PATH` 读取同形状的两个训练端版本，要求第 0 层、split 布局、每版最多两个文件。联验时可从实测推理分片恢复矩阵交给 `--releases`，再与独立验证的发布证据比对。

请求 10 写入五个 token。请求 11 从它分叉，复制私有尾页并追加第六个 token。两者释放后挂载下一版。请求 12 处理五个 token，请求 13 在 12 仍活跃时复用前四个。完整执行核对 48 个最终位置的 logits，参考为同输入的无缓存执行。模型以 float64 无损承载 BF16 参数，算子入口再读回。以下故障由调用方或提交路径有意注入。

| [配对样例](examples/external) | 现场读数 |
|---|---|
| `good`、`evict` | 排空后重置或驱逐，84 行物理读取、48 行写入、一次整块复制 |
| `pending` | 释放请求 12 后停止。局部历史合法，没有请求 13 的证据 |
| `bad` | 漏掉重置，请求 12 在版本 8 下命中版本 7 的块 7，所有记录的分数仍与参考值相同 |
| `stale` | 重置成功后，第 0 层 up 的零基坐标 [4, 1] 从 15944 回滚为 16072。此例需要两个版本的该坐标不同 |
| `alias` | 请求 11 在第 1 层的 V 读取中访问父请求的第 108 行，本应读取私有副本的第 92 行。刚复制的两行内容相同 |
| `aba` | 请求 13 复用了第 1 代准备的前缀。相同地址已重新分配给第 8 代，所有物理下标仍相同 |

`aba` 和 `alias` 的上层文件都与 `good` 逐字节相同。[Lean 对照证明](tests/physical.lean.in)给出只看上层记录、删去排队代次、只看挂载快照这三种方案各自无法判定安全性的反例。

## 在已有 HF eager 进程中采集

选用隔离的验证进程或串行维护窗口。[采集器](scripts/hf_monitor.py)在单个缓存实例上临时包装方法，在调用线程观测 ATen 提交。[参数采集器](scripts/mount_observer.py)挂载时和线性算子实际执行前都读取选定层完整的 gate、up。读数可能引入同步和明显延迟。现有实测环境为 CPU。捕获每份快照和执行每次前向期间保持参数不变。

把 `scripts` 加入 `PYTHONPATH`。下面假定 `cache` 是 Transformers 5.24.1 的空 `PagedAttentionCache`，`model` 是已装载首版的 eager Llama，`call` 见[单请求完整实现](scripts/capture_deployment.py)。应用提供 `install_next_release`、数字版本号，以及含相同整页前缀和不同后缀的两个合法提示词。

```python
from hf_monitor import Monitor
from mount_observer import Recorder
from capture_deployment import call
import torch

layers = {i: layer.mlp for i, layer in enumerate(model.model.layers)}
weights = Recorder(layers, world=4)
with torch.inference_mode(), Monitor(cache, first, model=model, pseudonymize=True) as pool:
    weights.mounted(first)
    call(model, cache, pool, weights, first, "old", prompt_a)
    with pool.capture():
        cache.free_blocks("old")
    with pool.capture():
        cache.reset()
    install_next_release()
    weights.mounted(second)
    pool.loaded(second)
    call(model, cache, pool, weights, second, "cold", prompt_a)
    call(model, cache, pool, weights, second, "hit", prompt_b)
    for req in ("cold", "hit"):
        with pool.capture():
            cache.free_blocks(req)
audit, bindings = pool.export(), weights.export()
```

自行接入调度循环时，需要保留以下边界。

1. 每次完整操作用独立的 `with pool.capture()`。新请求先调用 `cache.search_prefix_match`，即使未命中也保留记录。分配、计算下标和本次前向在同一操作内完成。续写活跃请求不再探测。
2. 下标准备后立刻把不可变的 `ticket = pool.ticket(request_id, read[0], write[0])` 附到待执行任务。若等到执行前再构造，会掩盖已过期的代次。用 `read, write = pool.launch(ticket, all_tokens, version, adapter)` 的结果提交前向。传入 `model=model` 时，入口钩子还核对实际的输入后缀、位置和所用缓存。
3. 用 `with weights.forward(ticket.request, version)` 包住模型调用，退出缓存操作前登记新完成的页。分叉与复制必须在同一个独立操作内完成。释放、重置、驱逐各用单独的操作。安装新权重后在这些操作之外调用 `weights.mounted(v)` 和 `pool.loaded(v)`。中断的采集不可导出。
4. 把返回的两个字典保存为 UTF-8 JSON，以可信路径传输。启用 `pseudonymize=True` 后，请求字符串、token 和适配器分别按首次出现顺序映射为整数，退出后清空映射。相等关系、长度、版本、物理行号、分片和权重摘要仍可见，应按敏感数据管理。配对验证要求两份文件使用同一套标签。

当前支持一组全注意力层，每次前向一个请求，允许多个请求同时存活，串行调度，整页前缀复用，分叉时立即复制尾页，预填充也完整读取 K/V。跳过读取的快速路径、多序列合批、登记时合并重复页、自定义内核、绕过缓存直接释放和采集窗口外的池修改，需要单独适配和建模。

## 外部证据格式

字段严格匹配。事件和 K/V 通道从零编号。各文件须为不超过 4 MiB 的普通 UTF-8 JSON 文件，拒绝重复键、未知字段、冒充整数的布尔值、浮点与非有限值。标签与块号在 0 至 2³¹−1，物理行号在 0 至 2⁶³−1。输入超预算或 Lean 复验失败不会产生可接受的结论。

### [hf-pool-v1](examples/external/good/audit.json)

根字段为 `schema,geometry,initial,steps`。`initial` 是起始版本。`geometry` 中的 `page,layers` 均为 1 至 128，`first,count` 给出可分配块号的非空区间。`steps` 按顺序保存 1 至 64 次操作，至少一次前向。

| 字段 | 采集内容 |
|---|---|
| `event` | 含 `op`。`run` 另有 `request,version,adapter,tokens,past,table`。`fork` 另有 `source,target,table,copies`。`free` 带 `request`，`load` 带 `version`，`reset` 和 `evict` 无附加字段。表项为 `[block,born]`。新授权代次是实际分配所在步骤的序号加一，重置不清零逻辑时钟 |
| `granted,returned` | 池实际发放和回收的块号。重置使所有未回收授权失效。回收列表可换序 |
| `acquired,lookup` | 共享账本实际取得的块号和前缀探测返回值。未命中为 `[]`，未探测为 `null` |
| `copies` | 字节视图上实际执行的 `[source,target]` 复制对。分叉事件中另记计划 |
| `ticket` | 准备下标时保留的代次表，非推理步骤为空 |
| `lanes` | 按 K0、V0、K1、V1 顺序保存 `reads,writes`，非推理步骤为空。块 b、通道 j、页内位置 t 的行号为 `(b * (2 * layers) + j) * page + t`。实测包含视图偏移。读取完整上下文，只写入后缀 |
| `snapshot` | 操作后的 `live` 是请求号与有序块表的配对，`registered` 为已登记整页，`cached` 为闲置整页，`shared` 为块号与大于一的读者数。外层允许换序，保留重数 |

[解析器](scripts/pool_model.py)限制每次前向 1 至 256 个 token、最多 256 个通道、每个方向最多 256 行、最多 64 个活跃请求、每份块号或配对列表最多 128 项、合计 32,768 个观测单元。内存池、共享账本、ATen 的 `index_copy_` 与 `index_select` 分开采集。进程指针仅用于本地识别缓存存储。

### [hf-mount-v1](examples/deployment/good/bindings.json)

根字段为 `schema,mounts,forwards`。每次挂载都有 `version,layers`，从 `initial` 开始，之后对应每次 load。前向另记 `request`，依次对应所有 run，包括重复请求。每次都要测量同一份非空的升序层集合。每层有 `layer,dtype,width,intermediate,gateSha256,upSha256,digest,shards`。分片项含 `rank,gateSha256,upSha256`，rank 从零连续编号。[解析器](scripts/binding_model.py)限制挂载与前向各最多 64 项、每份记录最多 128 层、每层最多 128 个 rank，层和分片总数不超过 4,096。

矩阵及分片摘要是连续行主序、小端 BF16、F16 或 F32 原始字节的 SHA-256 小写十六进制。组合摘要与 WeightSync 一致。

```python
digest = sha256(
    b"weight-sync-layer-v1\0" + dtype.encode("ascii") + b"\0" +
    struct.pack("<QQ", intermediate, width) +
    bytes.fromhex(gateSha256) + bytes.fromhex(upSha256)
).hexdigest()
```

采集时按约 4 MiB 的行组传输。这里的 rank 来自对本地完整矩阵的逻辑切片。联验须把 `bindings.coverage` 依挂载和层顺序与发布端完整覆盖记录比对，核实版本、层号、维度、类型、矩阵摘要、工作进程摘要、分片数和各 rank 的读数。还需独立检查所要求的请求是否实际执行。Lean 以大端十六进制自然数字面量表示摘要。

## 结论与信任边界

[策略与检查器等价性](KVCache/Audit.lean)覆盖任意历史切分点。[分配来源](KVCache/Grants.lean)和[生命周期](KVCache/Lifetime.lean)证明提交的命中页授权在整个区间内存活，晚于同地址每次先前回收，并且与其他活跃请求共享时只能复用整页。[交付定理](KVCache/Delivery.lean)追溯先前写入者，证明新增写入不覆盖历史读取地址，并对照写入者与读取者的算子入口身份。[故障证据](KVCache/Signals.lean)提供内核可复验的统计与具体矛盾。

信任完整采集、版本和适配器标记、顺序、初始状态、参数快照、摘要与 JSON 到 Lean 的转换。若两个来源共同漏记、版本始终标错、只改了未测参数或未执行预期后续请求，本地检查仍可能通过。证明不涉及摘要计算或单射性、浮点精度、隐藏访存、GPU 竞争、整个模型身份、掩码计算或整套服务行为。发布来源和请求计划需分别验收。
