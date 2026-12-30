# Lean KV Cache · 分页缓存验证

新请求读到的前缀由哪个模型版本写入？在 CPU 上重放 Transformers 的分页注意力，用 Lean 4 核对物理块、分叉复制和前缀复用。

[English](README.md) · [部署接入](DEPLOYMENT.zh-CN.md) · [实测采集器](scripts/capture.py) · [安全性定理](KVCache/Replay.lean) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-kv-cache)

> **换权重后，新请求复用了上一版的 4 个词元。全部 36 个 logit 和 256 个 K/V 读数都与重置缓存的对照组相同。只把首个词元从 1 换成 8，末次推理的 12 个 logit 就全部出现差异。**

两份反例在**调用方**故意省略了缓存失效操作。第三份反例先重置缓存、加载新权重，随后把旧的 up 投影写回模型。实验对 Hugging Face Transformers 5.24.1 的实际分页缓存应用严格的版本隔离策略，未推断线上服务也会这样切换权重。

## 离线重放

在仓库根目录使用[锁定的 Lean 4.35.0](lean-toolchain) 和 Python 3.11 以上版本的标准库运行以下命令。

```sh
lake build
python3 -S scripts/verify.py examples/good.json
python3 -S scripts/verify.py examples/alternate.json

# 三个反例在内核成功复验后均返回 1
python3 -S scripts/verify.py examples/bad.json
python3 -S scripts/verify.py examples/drift.json
python3 -S scripts/verify.py examples/stale.json
```

每份记录包含 3 次前向计算，每次保留最后一个查询词元在 12 个候选上的分数。模型计算完成后，把 K/V 和 logit 按 10⁻⁵ 的单位舍入。下表将每次分数与不使用缓存、从头执行完整序列的独立结果比较。

| 记录 | 末次请求 | 复用词元数 | 分数变化 | 退出码 |
|---|---|---:|---:|---:|
| [基线](examples/baseline.json) | 沿用 v7，首词元 1 | 4 | 0 / 36 | 0 |
| [重置](examples/good.json) | 重置后加载 v8，首词元 1 | 0 | 0 / 36 | 0 |
| [旧缓存](examples/bad.json) | 直接加载 v8，首词元 1 | 4 | 0 / 36 | 1 |
| [驱逐](examples/alternate.json) | 驱逐后加载 v8，首词元 8 | 0 | 0 / 36 | 0 |
| [显性偏差](examples/drift.json) | 直接加载 v8，首词元 8 | 4 | 12 / 36 | 1 |
| [旧权重](examples/stale.json) | 重置、加载 v8 后写回 v7 的 up 投影，首词元 1 | 0 | 0 / 36 | 1 |

六份记录的贪心选择都与各自的无缓存参考相同。[对照证明](tests/observations.lean.in)说明仅凭加载快照、前向投影矩阵、请求身份、输入词元、实际读取下标、返回的张量和分数，无法完整判定这项策略。需要结合写入、复制和缓存失效的先后顺序。

## 重置缓存后仍可读到旧权重

在[旧权重反例](examples/stale.json)中，调用方重置缓存、加载 v8 并回读确认，之后才把旧的 up 投影复制回分页模型。请求 12 从头计算全部词元，36 个分数仍与独立加载预期权重的无缓存参考模型相同。检查器在事件 7 报告 `projection_words`。坐标 `up[4,1]` 在安装时为 `15944`，执行算子时变成了 `16072`。Lean 证明这**一个数**是整份记录与[重置对照](examples/good.json)的唯一差异，也证明去掉前向权重读数后，任何规则都无法准确判定所有记录。

采集器在安装时回读两个投影，并用 PyTorch 的前向预钩子，在第 0 层的 gate、up 线性算子每次执行前，分别读取实际的 8 行 4 列权重。模型以 float64 运行，导出 16 位编码前会确认这些权重能在 float64 与 BF16 之间无损往返。另一个模型负责无缓存参考推理，采集器也逐次校验该模型的投影与已加载版本一致。两个输出向量都须覆盖声明的完整词表，同时截短两个向量也会触发拒绝。

## 定位第一次过期读取

在[数值不变的反例](examples/bad.json)中，检查器报告 `reason = "version_reuse"`，`firstBad = 6`，`detail.block = 7`，`detail.stored = 7`，`detail.requested = 8`。第 12 号请求的第 0 个逻辑页使用了物理块 7。每页容纳 4 个词元，2 层各有 K、V 两组，因此它在各层视图中的相对读址是 112–115，起点为 7 × 4 × 2 × 2 = 112。第 0 层的 K 和 V、第 1 层的 K 和 V 分别再加 0、4、8、12 的偏移。

| 事件，从 0 开始 | 实际操作 |
|---|---|
| 0 | 请求 10 把 5 个词元写入物理块 7 和 6。两块的分配代次都是 1。 |
| 1 | 请求 11 分叉，复用完整块 7，把尚未写满的块 6 复制到私有块 5。 |
| 2 | 子请求在下标 81 追加词元，并读取私有尾页的 80、81。 |
| 3、4 | 两个请求先后结束。完整块 7 仍可供前缀匹配复用。 |
| 5 | 调用方加载第 0 层 gate、up 投影的 v8 权重，省略缓存清空。 |
| 6 | 前缀查找命中 v7 写入的 4 个词元。请求 12 只在重新分配的块 6 写入新词元，地址为 96。 |
| 7 | 请求 12 结束。 |

在[重置对照](examples/good.json)中，调用方加载 v8 前先重置缓存。第 12 号请求使用了**完全相同的块号和读取下标**，分配代次和写入历史却不同。对这类单池部署，可等待所有在途请求结束后调用 `reset()`，也可以在请求清空后驱逐所有驻留块。切换版本后重新计算前缀。

### 数值为什么能完全一致

[采集器](scripts/capture.py)实际运行两层 `LlamaForCausalLM`。隐藏层宽度为 4，MLP 中间层宽度为 8，采用单头注意力和 12 个词元的词表，权重由脚本在本地确定性构造。两个版本分别只修改 gate 和 up 矩阵的 [4, 1] 坐标。记录中的 BF16 投影与 [lean-weight-sync](https://github.com/shencebebetterme/lean-weight-sync) 两个训练端快照逐项一致，两项实验分别执行。

词元 1–7 的嵌入与第 0 层注意力的输出投影让 MLP 输入的第 1 个坐标恒为零，因此这次权重更新在原提示上没有影响。换成词元 8 后，该坐标被激活。显性反例末次输出的第一个分数是 0.77940，对照值为 0.77724。Lean 核验的是采集的整数记录和缓存历史。上述差异成因还依赖模型构造和 CPU 执行。

## 签发与验证

```sh
out=$(mktemp -d)
python3 -S scripts/verify.py examples/baseline.json --write "$out/Baseline.lean"
python3 -S scripts/verify.py examples/baseline.json --verify "$out/Baseline.lean"
# 两次反例命令都应返回 1
python3 -S scripts/verify.py examples/bad.json --write "$out/Stale.lean"
python3 -S scripts/verify.py examples/bad.json --verify "$out/Stale.lean"
```

退出码 0 表示记录通过检查，1 表示 Lean 已证实违例，2 表示输入、证书或工具错误。报告中的 `verified: true` 表示复验完成，正反例都可成立。`--write` 需要新文件。[验证器](scripts/verify.py)把原始输入字节的摘要写入证书，逐字节比对重新生成的文件，只将本地新生成的程序送入 `lean --trust=0`。输入只改一个空格也不能沿用旧证书。这项外部绑定不认证采集方身份。

## Lean 实际证明了什么

[主定理](KVCache/Replay.lean)将检查结果与 `Valid` 证明为等价。后者要求在事件序列的**任意切分位置**，下一步操作都符合此前历史所确定的策略。正例调用 `KVCache.sound`，反例借助 `KVCache.complete` 否定同一命题。跨版本的反例还会从具体的过期读取独立推导第二份否定证明。

| 源码 | 结论 |
|---|---|
| [模型](KVCache/Model.lean)与[策略](KVCache/Policy.lean) | 共享页的版本、适配器、完整因果前缀和 K/V 读数必须一致。还核对私有尾页、分配代次、块数和块号唯一性、读写下标与无缓存参考分数。 |
| [重放](KVCache/Replay.lean) | `Valid.first_write` 证明新块此前空闲，分配代次为当前事件号加一。`Valid.forward` 把实际前向读数与版本目录对应起来。`Valid.vocabulary` 对词表中的每个坐标证明两边均有分数且相等。 |
| [来源](KVCache/Provenance.lean) | `Valid.writer_weights` 可沿复制历史追溯到先前写入该页的一次计算，且双方的 gate、up 矩阵连同行列形状完全一致。`Valid.cold_after_load` 从缓存池的不变量推出严格升级后的紧邻一次推理必须从零开始，不要求脚本使用某个特定的失效操作。 |
| [地址](KVCache/Address.lean) | `Layout.Table.no_alias` 证明逻辑位置和不同层 K/V 区域的物理寻址具有单射性。`Valid.history_disjoint` 证明新增写入与历史读取的地址不相交。 |
| [实测](KVCache/Measurements.lean) | `Valid.isolation` 排除复用页的来源版本与请求版本矛盾。`Valid.integrity` 排除安装时与算子执行前的投影读数冲突。两类矛盾都能独立否定有效性。统计覆盖全部帧，包含首个错误之后的帧。 |

模型限定为一组全注意力层、单个缓存池、串行事件、整页前缀复用和分叉时立即复制私有尾页。假定采集、JSON 解码、事件顺序、初始空池、版本与适配器身份、快照和无缓存参考可信。未证明浮点计算、模型质量、标签真实性、未观测的访存、GPU 竞争、滑窗、量化 KV、推测解码回滚或整个调度器正确。实测使用适配器编号 0，适配器隔离另有合成变体测试。

版本目录允许包含窗口内没有实际使用的条目。如果加载快照和前向回读都指向同一份标错版本的权重，本地检查仍可通过。跨项目联验还需对照训练端，核对实际使用的版本顺序、投影形状和目录中的权重。第 0 层两个投影只覆盖模型的一部分。

## 从实际实现重新采集

CPU 实验在 Linux x86-64 和 Python 3.13 上运行。实际调用上游的[分页缓存](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/generation/continuous_batching/cache.py)、[全注意力分配器](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/generation/continuous_batching/cache_allocators/full_attention.py)和 [Llama](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/llama/modeling_llama.py)。包装器记录每层 `PagedAttentionCache.update` 的实际输入和返回值。前缀匹配、分叉规划、缓存复制、分配、释放、驱逐、重置都由上游方法执行。调用脚本指定请求顺序和因果掩码，不启动服务器、不训练模型、不下载权重。

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
out=$(mktemp -d)
.venv/bin/python scripts/capture.py "$out/traces"

# 离线证明、命令行、异常输入与反例测试
./scripts/check.sh
# 额外重采集六份原始记录、七组双通道记录和混合布局部署样例
PYTHON=.venv/bin/python ./scripts/check.sh --framework
```

也可以按[记录格式](FORMAT.md)采集其他执行过程，再用同一命令检查。采集窗口须包含所有相关操作。若初始已有缓存，还需提供此前的写入历史。

## 检查实际部署中的缓存复用

[部署接入指南](DEPLOYMENT.zh-CN.md)介绍两种选择。小模型可同时导出完整的 K/V 数值和物理访问记录。在已有的 HF eager 模型中，也可只采集物理记录和指定层的权重摘要，无需导出参数原文、K/V 数值和 logits。两种证据都能离线复验。

```sh
lake build
d=examples/external/good
python3 -S scripts/verify_external.py "$d/cache.json" "$d/audit.json"
d=examples/deployment/large
python3 -S scripts/verify_external.py --physical "$d/audit.json" --bindings "$d/bindings.json"
```

**上层记录完全相同，也可能发生错误读取。** [读错尾页](examples/external/alias)时，请求 11 的 V 从仍在运行的父请求读取第 108 行，本应读取私有副本的第 92 行。[地址重用](examples/external/aba)时，请求 13 提交旧队列里第 1 代的块，该地址实际已经重新分配到第 8 代。两份 `cache.json` 都与正常执行逐字节相同。[ATen 和分配器采集器](scripts/hf_monitor.py)可区分这些执行。[Lean 反例](tests/physical.lean.in)证明只看上层记录无法判定联合性质。

[原精度 CPU 验证程序](scripts/capture_deployment.py)直接加载 `weight-sync-release-v1` 的分片，支持独立和融合布局。大矩阵样例实跑两个版本、一个选定层的两张 14,336 × 4,096 BF16 矩阵，按行分为四份。[算子入口](scripts/mount_observer.py)逐次读回选定的完整矩阵。[`Deployed.reuse`](KVCache/Delivery.lean)证明命中页具有先前写入者，双方的版本、适配器和投影身份记录相同。[同版本漂移](examples/deployment/drift)中，缓存历史和挂载记录都不变，检查仍定位到 up 投影的一个分片。证明依赖采集器与摘要计算，训练来源和工作进程的发布结果需另行验证。
