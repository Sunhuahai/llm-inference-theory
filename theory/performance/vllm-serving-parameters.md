# vLLM 服务参数如何影响推理上限

**版本为 vLLM v0.32.0。** 如果只想判断“下一个参数该调什么”，从眼前的现象进入下面八组实验。如果需要核对启动命令，打开可搜索的索引。索引含官方 `vllm serve` 页 **18 组、316 个参数条目、428 种不同的选项拼写**，每项均有中文用途、同一条目的别名及反向开关、官方定位链接。[316 项参数索引（TSV）](vllm-serve-v0.32.0.tsv) · [原报告的总指标与算例](inference-performance-ceilings.md) · [v0.32.0 命令参考](https://docs.vllm.ai/en/v0.32.0/cli/serve/)

| 观察到的现象 | 先做的一组对照 | 判断依据 |
| --- | --- | --- |
| 短请求首 token 慢，GPU 时间线有空洞 | 调前端并行度或异步调度，每轮只动一项 | 请求到调度的等待、上下两轮间隔与 TTFT 是否一起下降 |
| 长输入到来后，正在生成的回复停顿 | 固定到达轨迹，扫描每轮 token 预算 | 旧请求的 token 间隔和新请求的 TTFT 是否同时满足目标 |
| 加并发后出现抢占，吞吐停止增长 | 扫运行中请求数，再单独增加 KV 预算 | 观察 KV 占用、重算与达标请求数 |
| 同样的文档被反复提问 | 冷启动、预热后重复、无公共前缀各测一次 | 实际复用 token 数、prefill 用时及后续 decode 用时 |
| 单用户打字慢，多用户吞吐已经很高 | 分别在低、高并发下打开投机解码 | 每轮实际提交数与完整轮时能否让单位输出耗时下降 |
| 加卡后首 token 变快，总吞吐却不涨 | 固定总卡数比较 TP 副本布局 | 每卡、整组分别报告，检查集合通信与副本负载差异 |

TTFT 指从提交到首 token 的时间。TPOT 取一条成功请求首 token 后至末 token 的时间除以其余输出 token 数；单 token 输出单列。ITL 指相邻输出的时间间隔；投机和流式缓冲会让一次发送携带多个 token，因此客户端还需记录每个数据块的抵达时间与 token 数。本文用相同观察窗口内同时满足 TTFT、TPOT 目标的请求数除以窗口时长表示达标吞吐（goodput）。对照时同时保留收到、拒绝、完成、达标四个计数。[v0.32.0 指标](https://docs.vllm.ai/en/v0.32.0/usage/metrics/) · [仓库测量协议](../../docs/benchmark-protocol.md)

## 1　先锁定模型、精度和输出

同为“8B 模型”，权重格式、量化内核、模板生成的实际 token 数都可能不同。记录 checkpoint、revision、分词器、实际输入及输出长度后，才能把时间差归到引擎。

| 参数 | 改变了什么 | 代价、适用条件与验证 |
| --- | --- | --- |
| `--model`、`--revision`、`--tokenizer-revision` | 锁定权重和分词器版本 | 将解析出的 revision、词表和输入 token ID 存一份；相同文字可能分出不同长度。 |
| `--dtype` | 改浮点计算与部分张量表示；具体受模型与后端支持约束 | 对照实际 kernel dtype、显存、prefill 吞吐和质量；权重、KV、通信的字节数需分别确认。 |
| `--quantization`、`--quantization-config` | 选择权重表示、内核和逐层配置 | 带宽紧时减少权重流量可能获益，小矩阵反量化可能抵消节省。记录 checkpoint 格式、层豁免、解码延迟及同一质量集。 |
| `--max-model-len` | 限制一次请求能占的总上下文，覆盖输入和输出 | 过小会拒绝长请求。检查拒绝率、真实长度分布及可用 KV 容量；它与单轮调度预算有不同单位口径。 |
| `--generation-config`、`--override-generation-config` | 定义服务默认采样与生成设置 | 模型默认配置可能改变停词或生成长度。冻结每请求采样参数，检查输出长度分布和结束原因。 |
| `--chat-template`、`--default-chat-template-kwargs` | 渲染工具、系统提示及消息格式 | 模板会改变 prefill 工作量和可复用前缀；比较渲染后的 token ID 与相同任务质量。 |
| `--max-logprobs`、`--logprobs-mode` | 控制可返回的概率数及其语义 | 客户端实际请求 logprobs 时才有对应的额外输出。独立测采样核用时、响应字节和端到端吞吐。 |

请求体里的 `temperature`、`top_p`、`max_tokens`、`stop` 和 `logprobs` 是另一级接口。它们会动到输出长度、计算、序列化或草稿接受率。对照量化、模板或草稿策略时，质量、输出口径与可接受误差应先约定。[服务启动参考](https://docs.vllm.ai/en/v0.32.0/cli/serve/) · [请求接口](https://docs.vllm.ai/en/v0.32.0/serving/online_serving/openai_compatible_server/)

## 2　KV 的容量、复用与搬运

GPU 能给 KV 的有效空间，要扣除权重、图捕获、临时张量等占用。对标准全注意力，单请求 KV 随历史长度增长。对共享前缀按实际驻留物理块计；滑动窗口、Mamba 等层按各自状态布局计。给缓存加预算，首先改变的是**能容纳多少上下文**。只有原有容量限制了服务，吞吐才随之增长。

| 参数 | 改变了什么 | 代价、适用条件与验证 |
| --- | --- | --- |
| `--gpu-memory-utilization` | 给该实例的模型执行器设显存预算比例，影响可用于 KV 的余量 | 同卡其他进程占用会压缩余量。测峰值显存、初始化日志的可用 KV token 数和抢占次数。 |
| `--kv-cache-memory-bytes` | 显式指定每 GPU 的 KV 字节预算；设置后优先于上一项的自动 KV 预算 | 跨实验对齐容量时优先记录这个字节数；预留激活与图捕获空间，检查峰值和 OOM。 |
| `--kv-cache-dtype`、`--kv-cache-dtype-skip-layers` | 改 KV 每元素字节数，可令指定层保留较高精度 | BF16 到 FP8 使适用层 KV 载荷约减半。固定批次测单步流量，再扫并发测容量收益；单独检验长上下文质量。 |
| `--block-size` | 改物理 KV 块粒度，影响尾块浪费和块表开销 | 小块可省碎片，支持值依后端。用真实长短分布统计已分配块、有效 token 与步时。 |
| `--enable-prefix-caching` | 对相同且仍驻留的前缀复用已算 KV | 冷启动、命中、缓存逐出三个场景单测。取命中 token / 查询 token，并核对 TTFT 和 prefill 实际工作量。 |
| `--prefix-match-unit`、`--prefix-cache-retention-interval` | 前者改匹配粒度，后者改滑动窗口或 Mamba 检查点密度 | 匹配单位需符合各组块长约束。分离测命中长度、检查点显存、命中后重算 token；长前缀并不保证命中点有可恢复状态。 |
| `--kv-offloading-size`、`--kv-offloading-backend` | 增加 CPU 侧 KV 缓冲；TP>1 时大小为 TP 组总量，单位 GiB | 先比较被逐出后会再次使用的比例，再看恢复时间和互连字节。更多容量有时会转化为更多搬运。 |
| `--disable-cascade-attn` | 关闭可用的级联注意力路径 | 让相同长前缀请求同批解码，单独比较内核、HBM 流量与步时。普通前缀计算命中和批内公共 KV 读取是两种收益。 |
| `--cpu-offload-gb`、`--offload-backend` | 将部分**权重**卸到 CPU，后端决定按需访问或分组预取等机制 | 适用于模型放不下或显存另有用途。测 H2D 字节、每轮时间与空出的 KV 容量，和 KV 卸载分别核算。 |

[同版本缓存参数](https://docs.vllm.ai/en/v0.32.0/cli/serve/#cacheconfig) · [固定代码的 CacheConfig](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/cache.py)

## 3　并发、分块和排队

外部有 1,000 个请求，不代表 GPU 正在同算 1,000 条序列。一条长输入也可以拆到多轮。先区分**提交给服务、已准入、在这一轮执行**这三个数，再调上限。

| 参数 | 改变了什么 | 代价、适用条件与验证 |
| --- | --- | --- |
| `--max-num-batched-tokens` | 限制一轮处理的 token 数，给 prefill 块和 decode 分配总预算 | 小预算常缩短旧请求的 ITL，大预算常缩短新长输入的 TTFT。扫三档，联合看吞吐、TTFT、ITL。 |
| `--max-num-scheduled-tokens` | 限制调度器一轮可发出的 token 数，可低于执行预算，为投机等留余量 | 对比调度 token、实际执行 token、实际提交输出三种计数；低了可能出现空余容量。 |
| `--max-num-seqs`、`--max-num-active-seqs` | 前者影响每轮序列和 runner 形状容量，后者单设 RUNNING 准入限额且不能超过前者 | 固定前者只扫后者，可分辨批次变小和图捕获容量改变。记录实际批次、排队与 TPOT。 |
| `--enable-chunked-prefill` | 将长输入切到多轮，与 decode 混排 | 可以处理长于单轮预算的输入。观察长输入抵达前后的 token 停顿及 TTFT，按长短请求分别统计。 |
| `--long-prefill-token-threshold`、`--long-prefill-token-threshold-adaptive` | 限制有竞争时的长输入分块；自适应项根据等待和运行请求数调节下限 | 单一长请求不能代表混合负载。扫不同长短比例，记录每次获分配的 token 和队首等待。 |
| `--scheduler-reserve-full-isl`、`--watermark` | 前者准入前检查完整输入的空间，后者给运行中请求留空闲 KV 块 | 能降低反复抢占，代价是少准入或多排队。用相同到达序列看抢占、TTFT 尾部与达标请求数。 |
| `--async-scheduling` | 让部分 CPU 调度与 GPU 执行重叠 | 当时间线上有可遮蔽的 host 间隙才可能获益；保持相同形状比较 GPU 空闲间隔、调度耗时和端到端表现。 |
| `--max-num-queued-reqs`、`--max-num-queued-tokens` | 限制 API 进程看到的在途请求或 prefill 积压；过限会返回 503 | 单看成功请求的 P99 会漏掉被拒请求。固定到达率，同时报告 503、完成比例和 goodput。 |
| `--scheduling-policy` | 选择 FCFS 或按优先级调度 | 提高高优请求体验可能让低优请求等待更久。按优先级分别查看 TTFT 尾部和完成率。 |
| `--stream-interval` | 缓冲若干生成 token 再流式发送，降低前端发送频率 | 可降低 host 开销，也会改变用户看见的停顿。配对记录引擎步时、客户端数据块间隔与输出 token/s。 |

[固定版本调度器配置](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/scheduler.py) · [vLLM 调优指南](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)

## 4　并行与跨池传输

先写清物理 GPU 总数、每节点卡数、并行组和每条瓶颈链路，再决定“除以几”。TP、DCP 可以复用已有 GPU；启用 DCP 后再乘一遍总卡数会重复计算资源。

| 参数 | 改变了什么 | 代价、适用条件与验证 |
| --- | --- | --- |
| `--tensor-parallel-size` | 对单模型实例的张量运算分片，影响权重、KV 的 rank 布局与 collective | 同卡数比较诸如四个 TP2 副本与一个 TP8 实例。记录单请求延迟、整组吞吐、KV 副本与通信耗时。 |
| `--pipeline-parallel-size` | 按层划分流水线阶段 | 可缓解每卡权重容量或跨节点通信压力；低并发时气泡明显。记录各阶段忙闲、首包与稳态吞吐。 |
| `--data-parallel-size`、`--data-parallel-size-local` | 改 DP 组数与本节点分布；MoE 会结合 TP、PCP、DP 决定专家分片 | 必须记录路由策略与总卡数。逐副本检查请求/秒、复用命中与最忙 rank；独立稠密实例也可作同卡数基线。 |
| `--decode-context-parallel-size`、`--dcp-comm-backend` | 分摊 decode KV；无 PCP 时复用 TP ranks，需额外通信 | 当 TP 超过可分 KV 头数时，主要机会来自减少副本。比较各卡 KV 字节、通信负载和长上下文步时。 |
| `--prefill-context-parallel-size` | 对长输入做上下文并行 | 需要支持该模型/布局，增加跨卡数据交换。按长度分桶测 TTFT，检查短输入退化以及固定卡数下的副本数量。 |
| `--enable-expert-parallel`、`--all2all-backend` | 将 MoE 层改为专家分片并选择分发/回收路径 | 用偏斜与均匀路由分别回放，测 dispatch、expert、combine 三段，另外看最慢 rank。 |
| `--enable-eplb`、`--eplb-config` | 调整专家均衡；可能涉及专家副本、统计与重排 | 有持续热门专家时更有价值。记录每个 rank 的 token 数、重排成本和高分位步时。 |
| `--enable-dbo`、`--dbo-decode-token-threshold`、`--dbo-prefill-token-threshold` | 在满足阈值的批次中用两个微批重叠计算与通信 | 原报告将 DBO 与 P/D 分池并列，两者控制的是不同环节。看通信被遮蔽的时段、拆分后的矩阵大小及总轮时。 |
| `--disable-custom-all-reduce` | 让 TP collective 切换实现路径；可用于判断自定义核收益 | 在相同拓扑和真实消息大小下比较耗时；同时测不同批次，避免小消息结果支配总排序。 |
| `--kv-transfer-config` | 为分布式 KV 传输选择 connector、角色等设置，是 P/D 分池的重要入口 | 还要配置相容的发送/接收两侧和网络。核对实际传输字节、重叠、两池负载，在固定总卡数下比较 goodput。 |

[上下文并行部署](https://docs.vllm.ai/en/v0.32.0/serving/context_parallel_deployment/) · [固定版本 ParallelConfig](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/parallel.py) · [KV 传输配置](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/kv_transfer.py)

## 5　投机解码

**决定速度的是每轮提交的 token 数除以整轮时间。** 给定 batch 和长度，普通一步耗时 $t_0$，投机一轮耗时 $t_r$，平均提交 $m$ 个输出。加速比近似 $m t_0/t_r$。当草稿模型与主模型争用带宽或显存时，即使提高了接受率，也可能降低高并发下的吞吐。

| 参数或子字段 | 改变了什么 | 代价、适用条件与验证 |
| --- | --- | --- |
| `--spec-method` 或 `--speculative-config.method` | 选择投机方法，如 n-gram、草稿模型或受支持的多 token 预测 | 先验证目标模型、草稿及后端能组成可运行配置。固定任务和采样，分别回放重复文本、代码、自由生成。 |
| `--spec-model` 或 `--speculative-config.model` | 指定草稿权重、EAGLE 头等 | 更强草稿可能提高接受率，也会增加权重、起草时间与显存。测草稿耗时、验证耗时和最大可服务并发。 |
| `--spec-tokens` 或 `--speculative-config.num_speculative_tokens` | 每轮提议的深度，改变可验证位置和临时 KV | 用同一负载扫深度，在轮时增加前后对比每轮实际提交数；临近 EOS 的最后一轮单列。 |
| `--speculative-config.draft_tensor_parallel_size` | 改草稿网络的 TP 布局 | 需满足方法和实现约束。不同布局改变通信与权重占用；验证草稿/目标关键路径和每卡峰值。 |
| `--speculative-config.prompt_lookup_min`、`prompt_lookup_max` | 控制 n-gram 方案匹配的窗口范围 | 输入内重复度较高时可能获得低成本候选。按负载类型报告有提议的轮次比例、接受长度和 CPU 成本。 |
| `--speculative-config.num_speculative_tokens_per_batch_size` | 允许按批量选择不同草稿深度 | 高并发与低并发最优深度可能不同。用未参与选档的到达轨迹检查跨档边界、goodput 和 TPOT。 |
| `--per-request-spec-decode-metrics` | 按请求返回摘要或细粒度接受统计，适用单序列请求 | 验证低接受率来自哪类提示词或第几个草稿位置；详细模式带来额外输出，另做关闭采集的性能对照。 |

下面是**子配置语法**示例。该示例仅说明 n-gram 参数如何传递。实际比较应加载同一目标 checkpoint，并显式固定服务端、客户端的采样和质量设定。

```bash
vllm serve "$MODEL" --speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":4}'
```

`--spec-method`、`--spec-model`、`--spec-tokens` 是该版发布页真实列出的三个快捷选项。JSON 的键名使用下划线。索引按官方独立条目计数，预测模型里则把快捷项和其对应的字段只算作一次干预。合成接受率只适合验证模拟器或隔离验证成本，业务速度须用真实接受轨迹计算。[固定版本 SpeculativeConfig](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/speculative.py) · [该版本投机方法](https://docs.vllm.ai/en/v0.32.0/features/speculative_decoding/)

## 6　编译、运行模式和内核

小批 decode 常有大量短 kernel。图重放能减少部分 launch 间隙，图覆盖范围也需要显存。按需求区分首次启动、预热中的编译、稳态三段时间，尤其要保留没有命中捕获形状的请求。

| 参数 | 改变了什么 | 代价、适用条件与验证 |
| --- | --- | --- |
| `--enforce-eager` | 强制 eager 路径，提供关闭图等机制的诊断对照 | 同样的批次、序列长度、精度分别测。该开关可能同时改变多条执行路径；通过时间线拆解 launch 和 kernel 时间。 |
| `--compilation-config` | 配置编译模式、后端、形状和优化 pass，例如 `mode`、`backend`、`cudagraph_mode` | 每轮改一个字段，保留完整解析配置。观察启动时间、首次命中、回退、数值一致性与稳态速度。 |
| `--cudagraph-capture-sizes`、`--max-cudagraph-capture-size` | 指定捕获的形状集合或上限 | 过宽会延长启动、挤占 KV；过窄会使常见形状得不到覆盖。用真实批次直方图选形状，比较图内/图外耗时和可用 KV。 |
| `--optimization-level`、`--performance-mode` | 前者改变编译优化组合，后者体现交互、均衡、吞吐的运行倾向 | 两者均可能同时改动多项策略。保留自动推导结果，在低并发与饱和区分别比较首 token、TPOT、吞吐。 |
| `--attention-backend`、`--attention-config` | 改 attention 内核及其配置；影响 KV 布局、支持的 dtype 和可用形状 | 在 prefill/decode、短/长上下文各取代表 shape，记录最终选中后端、正确性与 HBM 字节。 |
| `--linear-backend`、`--moe-backend` | 选择线性矩阵乘或专家计算实现 | 硬件、量化格式、路由负载共同限制可选集合。测真实 shape 分布的加权用时，再看端到端变化。 |
| `--enable-flashinfer-autotune` | 在预热期为支持的 FlashInfer kernel 选择实现 | 把增加的初始化时间和稳态节省分开。用典型服务寿命估算能否收回预热成本。 |

[固定版本 CompilationConfig](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/compilation.py) · [同版本内核选项](https://docs.vllm.ai/en/v0.32.0/cli/serve/#kernelconfig)

## 7　API 前端、模型加载和特殊负载

首 token 前的工作既可能在 GPU，也可能在分词、聊天模板、多模态预处理和队列。只测模型 forward，无法定位客户端 TTFT 中哪一段变了。

| 参数 | 改变了什么 | 代价、适用条件与验证 |
| --- | --- | --- |
| `--api-server-count`、`--renderer-num-workers` | 调整 API 进程和在线渲染/分词的线程池 | CPU 饱和时可能减轻排队。增加进程也会重复部分缓存、争用 CPU；分别检查 tokenization、CPU、RSS 与 GPU 空闲间隔。 |
| `--enable-prompt-tokens-details`、`--enable-per-request-metrics` | 在响应中返回 prompt 细分或每请求耗时 | 利于核对客户端看到的缓存与服务端阶段；对输出字节和总体速度做有/无观测的对照。 |
| `--tool-call-parser`、`--tool-strict-level`、`--structured-outputs-config` | 分别涉及工具结果解析、严格程度、结构化输出后端 | 用同一工具 schema、有效调用率、参数正确率比较。额外工作有时来自 token 生成约束，有时来自后处理。 |
| `--lora-modules`、`--enable-lora`、`--max-loras`、`--max-lora-rank` | 注册适配器并决定批内适配器种类和秩的容量 | 冻结真实适配器流量、租户分布与质量需求。测适配器换入、批次形状、额外显存及耗时。 |
| `--limit-mm-per-prompt`、`--mm-processor-cache-gb`、`--mm-encoder-tp-mode` | 控制模态输入数量、CPU 预处理复用以及编码器的权重分片/数据分片 | 固定图像像素、视频帧、处理器和请求比例。观察多份 CPU 缓存内存、编码器 GPU 时间、TTFT 与文本阶段的变化。 |
| `--load-format`、`--safetensors-load-strategy` | 控制权重如何从磁盘或网络文件系统读入，以及 CPU 内存的使用 | 冷启动 SLO 关心加载总时长和 RSS。稳态基准在同样预热以后计时；重复启动时标明页缓存冷热。 |

[同版本服务前端](https://docs.vllm.ai/en/v0.32.0/cli/serve/#frontend) · [模型加载选项](https://docs.vllm.ai/en/v0.32.0/cli/serve/#loadconfig)

## 8　把“可能有效”变成可复测的结果

| 参数 | 适合观察什么 | 怎样避免错误归因 |
| --- | --- | --- |
| `--kv-cache-metrics`、`--kv-cache-metrics-sample` | 抽样看块寿命、空闲时间与复用间隔 | 保持统计开启，记清采样率。块驻留统计与前缀 token 命中是不同量。 |
| `--cudagraph-metrics`、`--jit-monitor-mode` | 了解图使用和预热后仍出现的 JIT | 同时记录请求形状和时间戳。偶发编译会抬高尾延迟，而稳定后均值变化可能很小。 |
| `--enable-mfu-metrics`、`--enable-layerwise-nvtx-tracing` | 给 FLOPs 利用率和逐层时间线提供线索 | 低 MFU 也可来自带宽、通信或小批次。结合 DRAM 字节、collective 及主机间隙判断。 |
| `--collect-detailed-traces`、`--otlp-traces-endpoint`、`--profiler-config` | 追踪阶段、关键路径与内核，检查实际机制 | 在短代表窗口采样，另做相同负载、关闭重型追踪的性能运行。 |
| `--enable-log-requests`、`--enable-log-outputs`、`--max-log-len` | 记录输入输出路径上的日志工作 | 当高并发或输出很长时，字符串转换和 IO 可能出现在关键路径。保留相同采样比例，对比主机 CPU 与吞吐。 |

**一个可直接运行的诊断顺序。** 固定一个 checkpoint、一组 GPU、一份请求到达轨迹及输入/输出长度。先用冷/热两套流量取得基线并保存解析后的启动配置。随后只改一项，如把运行中请求上限减半。在相同轨迹上比较实际批量直方图、KV 占用、抢占、TTFT、TPOT 和达标请求数。如果步时下降但排队变长，说明瓶颈转移到了准入；只有达标请求率改善，这项调整才符合这次服务目标。重新测组合时沿用相同基线与停止条件。[同版本生产指标](https://docs.vllm.ai/en/v0.32.0/usage/metrics/) · [仓库基准测试协议](../../docs/benchmark-protocol.md)

## 索引范围和复核方法

| 官方分组 | 条目 | 官方分组 | 条目 | 官方分组 | 条目 |
| --- | ---: | --- | ---: | --- | ---: |
| Arguments（顶层） | 12 | Frontend | 61 | ModelConfig | 46 |
| LoadConfig | 9 | AttentionConfig | 1 | MambaConfig | 4 |
| StructuredOutputsConfig | 2 | ParallelConfig | 53 | CacheConfig | 21 |
| OffloadConfig | 7 | MultiModalConfig | 24 | LoRAConfig | 13 |
| LoggingConfig | 3 | ObservabilityConfig | 13 | SchedulerConfig | 18 |
| CompilationConfig | 2 | KernelConfig | 5 | VllmConfig | 22 |

**如何数到 316。** 从 v0.32.0 官方 `serve` 页的 Arguments 部分，取每个四级参数标题中所有行内代码名称。每个标题记一行，第一项记作主名，其余拼写放在同一行。例如 `--enable-expert-parallel`、`--no-enable-expert-parallel`、`-ep` 共计一个条目和三种拼写。316 行的所有拼写合计 428 个，去重后仍为 428 个。TSV 的最后一列用版本页面的文本定位打开对应参数，可直接在页中搜索主名。命令行可运行 `vllm serve --help=all` 或 `vllm serve --help=SchedulerConfig` 查看本机安装的版本；平台插件和后端可能进一步限制可选项。[官方 CLI 页面](https://docs.vllm.ai/en/v0.32.0/cli/serve/) · [帮助文档生成器](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/docs/mkdocs/gen_files/generate_argparse.py) · [固定版本 serve 入口](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/entrypoints/cli/serve.py)

**其余三类配置如何查。** 官方生成器跳过位置参数和帮助项；启动语法中的可选位置参数 `[model_tag]` 以及 `--help` 不进入 316 项。JSON 对象的子字段归在所属父参数下，典型入口有 `--speculative-config`、`--compilation-config`、`--kv-transfer-config`、`--structured-outputs-config` 和 `--eplb-config`；同一字段可以通过 JSON 或点号写法传递。第三方 connector 的扩展字典、环境变量和客户端请求体各有自己的接口与版本。因此这 316 项覆盖的是**固定版服务启动页的参数条目**。公式只用其中改变工作量、容量、路径或有效效率的量。[引擎参数与子配置入口](https://docs.vllm.ai/en/v0.32.0/configuration/engine_args/) · [该版本参数解析与默认值推导](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/engine/arg_utils.py)

从仓库根目录运行下列复核。它从官方 HTML 的参数标题提取名字和顺序，逐条核验主名及别名集合，再单独核对总数。需要 Python 的 `beautifulsoup4` 和访问该版本文档的网络。

```python
import csv
from urllib.request import urlopen

from bs4 import BeautifulSoup

url = "https://docs.vllm.ai/en/v0.32.0/cli/serve/"
with urlopen(url) as response:
    page = BeautifulSoup(response.read(), "html.parser")

expected = []
for heading in page.select("article h4"):
    names = [code.get_text(strip=True) for code in heading.find_all("code")]
    if names and names[0].startswith("--"):
        expected.append(names)

path = "theory/performance/vllm-serve-v0.32.0.tsv"
with open(path, encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream, delimiter="\t"))
actual = [[row["参数主名"], *row["别名及反向开关"].split()] for row in rows]
assert actual == expected
names = [name for row in actual for name in row]
assert (len(rows), len(names), len(set(names))) == (316, 428, 428)
print("18 groups, 316 entries, 428 option spellings")
```
