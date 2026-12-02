# 推理优化策略的分项公式

当一项优化号称“节省一半”，先问它省掉的是权重字节、历史 KV 的读取、一轮模型调用，还是排队时间。以 KV 量化为例，若 KV 只占一步 HBM 读取量的 20%，将其字节数减半，总读取量只减少 10%。即使该步完全受 HBM 限制、转换没有成本，本步加速也只有 $1/0.9=1.11$ 倍。[主文的 H800 算例与第 1.4 节](inference-performance-ceilings.md)

**按手上的问题跳读。** 模型或精度可变，读第一节。GPU 已经很忙，读第二节。上下文长或显存不足，读第三节。卡数增加却没有提速，读第四节。单用户生成慢，读第五节。单机测得快、上线后首字慢，读第六节。

### 读公式前只需约定一件事

**在同一个工作窗口记账。** $T$ 是秒，$F$ 是 FLOPs，$D$ 是指定存储界面的读写字节，$V$ 是指定通信链路的字节。$P$ 为 FLOP/s，$\beta$ 为 byte/s，$M_{\rm res}$ 为驻留字节。$M$ 是输入 token 数，$B$ 是同步执行的序列数，$L$ 是已有上下文 token 数，$U$ 是最终交付的输出 token 数。单步分析时 $X_{\rm out}=U/T$ 为本步输出速率。服务窗口用总输出量除墙钟时间。$G$ 为同时满足质量、首 token 时延（TTFT）和平均后续 token 时延（TPOT）要求的完成请求数除墙钟时间。$\lambda$ 是到达请求数/秒，E2E 是请求到达至最后一 token 的时间。

固定设备、工作和链路时，资源时间下界为 $T\ge\max(F/P,D/\beta_{\rm HBM},V/\beta_{\rm link},T_{\rm dep})$，其中 $T_{\rm dep}$ 是依赖路径的下界。多设备须逐卡、逐链路核算。表内 $\Delta$ 指优化后减优化前。$\simeq$ 表示省略了列中说明的开销。带有“有效”或“实测”的速率给出预测。**各行最后都要重新计算一次 $U/T$ 或 $G$。**

第一节多项会改变数值精度或模型结构。以原生 checkpoint 部署时可按其既定结构计价。若由另一 checkpoint 转换而来，记录质量对照并另列结果。其余各节默认保持模型、采样契约与必需功能。并行归约顺序等改变可能产生浮点差异。表中的公式是条件推导，论文及官方实现用来核对机制，均不作为本机加速成绩。

## 一、模型与数值表示

令 $n_w$ 为相关权重元素数，$b_w,b_k$ 为每个权重、KV 元素的字节数。$H_q,H_k,d$ 为查询头数、KV 头数、头维。以下 KV 计量先看一个全注意力层、一条序列，跨层时按真实层数求和。

| 策略 | 改哪笔账 | 哪个指标可能获益，需满足什么 |
| --- | --- | --- |
| 1. 仅量化权重（W4A16 等） | 权重字节由 $n_w b_w$ 变为 $n_w b'_w+D_{\rm scales}+D_{\rm zeros}$。 | 小批 decode 的 TPOT、装卡容量。加上解包与反量化时间，校验精度。权重能留在片上时须按真实 HBM 读取记。 |
| 2. 权重和激活共同低精度（W8A8、FP8） | 线性层计算时间约由 $F/P_{\rm old,eff}$ 变为 $F/P_{\rm low,eff}+T_{\rm cast}$，同时重算输入、输出字节。 | 大矩阵 prefill 的 TTFT 或吞吐。需要相应 Tensor Core 路径，累积类型、缩放和形状影响实效率。仅压缩存储时不能换算力峰值。 |
| 3. KV 量化 | 全精历史 $2LH_kd\,b_k$ 改为 $2H_kd[(L-r)b'_k+r b_k]+D_{\rm meta}$。$r$ 是保留的全精最近 token 数。 | 长上下文 TPOT 与可并发数。读写带宽、容量分别结算。计入缩放、打包、还原及精度变化。 |
| 4. GQA / MQA | KV 每 token 字节从 $2H_qd b_k$ 降为 $2H_kd b_k$。全注意力 decode 的主要点积仍约 $4H_qdL$ FLOPs。 | KV 容量、长上下文 TPOT。读取压缩比依赖不同查询头共享载入的 KV。修改头分组通常需相应 checkpoint。 |
| 5. 多头潜在注意力（MLA） | 按吸收投影后的实现，历史状态约 $L(d_c+d_R)b_k$。$d_c,d_R$ 是潜在向量和旋转位置部分的维数。 | 长上下文容量与 TPOT。核算额外投影和吸收后点积的实际维度。分头展开再落回 HBM 会吃掉带宽优势。 |
| 6. 局部窗口、块稀疏或动态选块 | 每头实际访问 $k$ 个历史位置时，点积约由 $4H_qdL$ 降为 $4H_qdk$，另加 $F_{\rm select}$。 | 长上下文 TTFT/TPOT。固定滑窗可释放过期页。动态选择若仍需扫描索引或保留全部 KV，要分别计读取与容量。改变既有掩码需验质量。 |
| 7. 线性注意力、SSM 与混合层 | 有界递推状态每层每请求占 $S_{\rm state}$ 字节。单步按 $F_{\rm update}$ 及状态读写计。混合模型合计 $M_{\rm res}=\sum_{\rm full}L s_{{\rm KV},j}+\sum_{\rm recurrent}S_j$。 | 长上下文 TPOT、容量。固定状态的大小和更新成本取决于架构。分叉或回滚要保留相应边界状态。 |
| 8. 稀疏激活 MoE | 每 token 线性层约 $2(n_{\rm shared}+\sum_{e\in {\rm top}\ k}n_e)$ FLOPs。一步权重流量取决于整批触及的**不同**专家集合。 | 降低每个 token 的活动计算量。存储仍需容纳所有驻留专家，注意路由开销、热专家及跨卡通信。改变 $k$ 要验质量。 |
| 9. 结构化权重稀疏与剪枝 | 对支持 2:4 的矩阵，在每四个原始权重保留两个非零值时，压缩体积约 $n_w b_w/2+D_{\rm index}$。计算时间用实际稀疏核的有效速率校准。 | 线性层的容量、TTFT 或 TPOT。稀疏峰值须与按稠密等效或按非零 FLOPs 的同一口径配对。对稠密 checkpoint 剪枝须验质量，任意稀疏掩码未必有硬件支持。 |

依据见 [AWQ](https://arxiv.org/abs/2306.00978) · [SmoothQuant](https://arxiv.org/abs/2211.10438) · [KIVI](https://arxiv.org/abs/2402.02750) · [GQA](https://arxiv.org/abs/2305.13245) · [DeepSeek-V2 的 MLA 与 MoE](https://arxiv.org/abs/2405.04434) · [Mistral 的滑窗](https://arxiv.org/abs/2310.06825) · [Mamba](https://arxiv.org/abs/2312.00752) · [NVIDIA 结构化稀疏](https://developer.nvidia.com/blog/exploiting-ampere-structured-sparsity-with-cusparselt/)

## 二、内核、访存和主机调度

这些策略主要改变 $D$、有效速率或 GPU 等待空隙。一个张量要先写回 HBM 再读回，只要两次都确实走 HBM，就有两份流量可省。

| 策略 | 改哪笔账 | 哪个指标可能获益，需满足什么 |
| --- | --- | --- |
| 10. FlashAttention 分块与在线 softmax | 若原实现把 $n$ 个分数元素写回再读回，仅这趟往返即为 $2nb$ 字节。分块可消去这项，另计分块后 Q/K/V 的重读。 | 长 prompt 的 TTFT。保持数学注意力，实际节省取决于片上容量。已有融合后端时这笔账可能已省掉。 |
| 11. 相邻算子融合 | 消去 $J$ 个不再跨 HBM 的中间张量，$\Delta D\simeq-2\sum_j m_j+D_{\rm spill}$。其中 $m_j$ 为中间张量的字节数。还可减少暴露的 launch 次数。 | TPOT 或 TTFT。核实中间值是否已有缓存，寄存器溢出或占用率下降会增加代价。 |
| 12. Tile、布局、形状特化与选后端 | $T'\simeq F_{\rm padded}/P'_{\rm eff}+T_{\rm layout}$（计算主导）。单维对齐到 $t$ 时 $n'=t\lceil n/t\rceil$。 | 大矩阵 TTFT、小矩阵 TPOT。测真实形状与尾波。若为换布局须复制，计入该复制并考虑可摊销的调用次数。 |
| 13. 单卡 split-KV 解码 | 将一条历史拆成 $s$ 段，$T'\simeq\max_j T_j+T_{\rm merge}$，适用于分段能并行。重新读写部分 softmax 状态。 | 小批长历史的 TPOT。拆分补足 GPU 并行度。短历史或已满载时合并可能更慢。 |
| 14. 去 padding、变长打包 | 对线性层，处理位置数从 $B\max_i L_i$ 降为 $\sum_iL_i$。全注意力按各请求自己的有效位置对数计。 | 长短混批时 TTFT、吞吐。需要正确的分段边界、位置编码和 mask。打包与散还结果有成本。 |
| 15. CUDA Graph 与图形状桶 | 对暴露的主机发射开销，$T_{\rm host}:k\,t_{\rm launch}\rightarrow t_{\rm replay}+T_{\rm fallback}$。另计捕获成本除复用次数。 | 小批 TPOT、波动。固定地址、形状与静态缓冲有约束。不同桶造成 padding 或显存浪费，已隐藏的开销不能再扣。 |
| 16. GPU 内双缓冲、计算与载入流水化 | $n$ 个等长 tile、独立搬运和计算时，$T'\simeq t_{\rm copy}+t_{\rm calc}+(n-1)\max(t_{\rm copy},t_{\rm calc})$。 | prefill 或内核 TPOT。需异步载入机制与足够片上缓冲。短核的启动、排空占比大。 |
| 17. 分组 GEMM 与多 LoRA 合批 | 对低秩适配器，单 token、单线性层额外 $2r(d_{\rm in}+d_{\rm out})$ FLOPs。$k$ 个小 GEMM 分组后将 $k$ 次启动压到较少次。 | 多租户 $G$、尾时延。基座权重可共享。每个请求仍需正确适配器，秩、组大小不均和权重换入会削弱收益。 |

依据见 [FlashAttention](https://arxiv.org/abs/2205.14135) · [FlashInfer](https://arxiv.org/abs/2501.01005) · [FlashInfer 的分段与合并](https://docs.flashinfer.ai/tutorials/recursive_attention.html) · [NVIDIA 矩阵乘指南](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html) · [CUDA Graph 发射开销](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/) · [S-LoRA](https://arxiv.org/abs/2311.03285) · [PackInfer（2026，变长与共享前缀）](https://arxiv.org/abs/2602.06072)

## 三、状态复用、容量与分层存储

先查命中数据位于哪一层，再问能省哪次计算或读取。两个请求即使共享完全相同的 KV 页，也依然可以各从 HBM 读一次。

| 策略 | 改哪笔账 | 哪个指标可能获益，需满足什么 |
| --- | --- | --- |
| 18. 分页 KV 与按需分配 | 页含 $p$ 个 token，每 token 状态 $s$ 字节。无共享时占用 $ps\sum_i\lceil L_i/p\rceil$。 | 容量、可并发数及 $G$。每条序列尾页最多浪费 $(p-1)s$。页表查询、离散访问与所用内核影响 TPOT。 |
| 19. 精确前缀缓存（APC、RadixAttention） | 长度为 $M$ 的 prompt 有 $h$ 个已驻留、可跳过的 token，未命中后缀 $u=M-h$。少算 $h$ 个位置的线性层，后缀仍有 $hu+u(u+1)/2$ 个因果位置对/头。 | 重复前缀的 TTFT、prefill 容量。模型、适配器、位置、词元与缓存键须相容。按完整可复用块及首个 logits 的实际生成方式计数。 |
| 20. 批内共享前缀的级联注意力 | $B$ 个 query 共享 $h$ 个历史 token，若能让每个共享块只从 HBM 载入一次，理想省 $(B-1)hs$ 字节/步。 | decode 的 TPOT。每个 query 的分数仍须计算。需要把有共享的请求合批，计入状态合并和可能的块重读。 |
| 21. 分叉共享与写时复制 | $q$ 个分支保留相同 $h$ 个 token，完整只读页理想省 $(q-1)p\lfloor h/p\rfloor s$ 字节。 | beam/并行采样的显存与吞吐。分支写入要复制部分尾页，所有候选的目标模型计算仍在。 |
| 22. KV 卸载到 CPU、远端或 SSD | 对一次恢复，比较 $T_{\rm load}=t_{\rm setup}+D_{\rm move}/\beta_{\rm tier}$ 与 $T_{\rm recompute}$。另记写出时间与占用。 | 超显存上下文、重访首字。链路拥塞、页命中和驻留时长决定盈亏。若每步都从二级载入，要按每步算。 |
| 23. 分层 KV 的压缩传输 | 压缩率 $c=D_{\rm raw}/D_{\rm wire}$，$T'=T_{\rm enc}+D_{\rm raw}/(c\beta)+T_{\rm dec}$，流水时只计暴露部分。 | 慢链路的恢复 TTFT。压缩/解压占 CPU 或 GPU。有损格式需验证质量，无损格式需测试真实压缩率。 |
| 24. 提前取回与逐层交叠 | 若无争用且可提前 $t_{\rm lead}$ 启动，一批数据暴露的等待约为 $\max(0,T_{\rm load}-t_{\rm lead})$。 | 首字或跨层等待。需知道下一次使用的页，有足够缓冲。误预取耗带宽并挤出有效页。 |
| 25. KV 驱逐、抢占与重算 | 预计保留页 $i$ 可节约 $p_i(T_{{\rm recompute},i}-T_{{\rm hit},i})$ 秒，$p_i$ 是指定窗口内再用概率。容量不足时比较每字节价值。 | 缓存 TTFT、过载时 $G$。计入被抢占请求的排队、重算与写出。驱逐后按需重算可保持语义，主动丢弃仍需参加注意力的位置会改变输出。 |
| 26. 权重卸载与按层流式载入 | 将 $W_{\rm off}$ 字节常驻主机，每次需重新载入的权重为 $D_{\rm reload}$。串行时每步增加 $D_{\rm reload}/\beta_{\rm host}$ 秒。层间预取只扣能重叠的部分。 | 让原本放不下的模型运行，也可能允许更大批量。对每次载入实际服务的所有微批摊销，并与 KV 共用链路时计入竞争。 |

依据见 [PagedAttention](https://arxiv.org/abs/2309.06180) · [SGLang / RadixAttention](https://arxiv.org/abs/2312.07104) · [Cascade Inference](https://flashinfer.ai/2024/02/02/cascade-inference.html) · [CacheGen](https://arxiv.org/abs/2310.07240) · [Mooncake](https://arxiv.org/abs/2407.00079) · [FlexGen 的分层卸载](https://proceedings.mlr.press/v202/sheng23a.html) · [TokenSimV3（2026，多节点与三级 KV）](https://arxiv.org/abs/2611.35704v1)

## 四、跨卡切分、通信与重叠

先标清设备数与拓扑。同样是“8 卡”，一个 TP8 实例和八个 TP1 实例各自能接的请求数、各层通信及权重副本数都不同。

| 策略 | 改哪笔账 | 哪个指标可能获益，需满足什么 |
| --- | --- | --- |
| 27. 张量并行（TP） | 理想均匀切分的算子每卡 $F/K$。环形 all-reduce 对 $n$ 字节张量，每 rank 发送约 $2(K-1)n/K$ 字节，按通信轮数另加启动时间。 | 大模型装卡、单请求 TPOT。用发送方向带宽与同口径字节。小消息、KV 头复制、低效率小 GEMM 会限制扩展。 |
| 28. 数据并行（DP） | $r$ 个副本的集群请求吞吐最多为 $\sum_j R_j$ 请求/s，$R_j$ 为第 $j$ 个副本单独运行时的请求容量，完整权重共占 $rW$ 字节，$W$ 是单副本权重。 | 到达率高时的 $G$。预算内 TP 与副本数一起选。分流可能打散请求批次和缓存局部性。 |
| 29. 流水线并行（PP） | $s$ 个等时 stage，各耗 $t$ 秒，$m$ 个独立微批完成用 $(s+m-1)t$ 秒，流水效率 $m/(s+m-1)$。 | 跨节点装卡、稳态吞吐。单微批的时延为 $st$。现实由最慢 stage、激活传送、气泡和 token 间依赖决定。 |
| 30. 专家并行（EP）与派发 | 每步向远端专家派发 $n_{\rm remote}$ 个 token–专家对，隐藏向量 $d$ 维，每元素 $b$ 字节。跨卡往返总有效载荷约 $2n_{\rm remote}db$。 | MoE 容量与 TPOT。实际瓶颈取最忙端口或链路。拓扑、元数据、同机聚合、回传 dtype 都可改变字节数。 |
| 31. 热专家复制与动态负载均衡 | 设备 $j$ 的专家积压为 $n_j$ 个分配，假设单个成本 $f$。尾部计算时间约 $\max_j(n_j f/P_{j,\rm eff})$。 | MoE 尾 TPOT、吞吐。复制热专家可降低最大负载，须付额外权重显存、迁移成本。应保持路由结果。 |
| 32. 上下文并行（CP） | $c$ 卡分历史时，理想每卡 KV 扫描 $Ls/c$ 字节/序列。另计局部 attention 状态归并。分块 prefill 若传 KV，则将相应逐链路 $V/\beta$ 纳入。 | 很长上下文的 TTFT/TPOT、装卡。确认 KV 真正分片、位置与归约正确。短历史通常不足以摊薄通信。 |
| 33. 拓扑映射、集合通信算法与消息聚合 | 单链路模型 $T_{\rm comm}\simeq n_{\rm rounds}\alpha+V/\beta_{\rm eff}$。把 $k$ 条小消息合并减少启动，可能增加打包等待。 | TP/EP 的 TPOT、跨节点吞吐。按最大拥塞链路看字节。小消息与大消息未必选同一算法，双向带宽须与计数方向一致。 |
| 34. 计算与通信重叠（异步集合通信、双微批） | $T'\simeq t_c+t_v-\rho\min(t_c,t_v)$，$0\le\rho\le1$。$\rho=1$ 时保留较慢的一项。 | 跨卡 TTFT/TPOT。需可并行的依赖和独立资源。通信核也会抢 SM 或 HBM，$t_c,t_v$ 应在共跑环境校准。 |

依据见 [Megatron Core 推理](https://docs.nvidia.com/megatron/mcore-inference-user-guide) · [DeepEP](https://github.com/deepseek-ai/DeepEP) · [vLLM 上下文并行](https://docs.vllm.ai/en/stable/serving/context_parallel_deployment/) · [Ring Attention](https://arxiv.org/abs/2310.01889) · [ProtoBridge（2026，互连协议与拥塞）](https://arxiv.org/abs/2611.30191)

## 五、生成与输出路径

一次验证能交付几个 token？先用 $U$ 记真正提交的 token，再把提议、验证、拒绝、采样的成本都放进 $T$。遇到 EOS、输出长度上限或取消时，只记真正交付的部分。

| 策略 | 改哪笔账 | 哪个指标可能获益，需满足什么 |
| --- | --- | --- |
| 35. 草稿模型 + 目标模型验证 | 草稿深度 $q$，条件接受率 $a_j$。忽略结束截断且含 bonus token 时，$m=1+\sum_{i=1}^q\prod_{j=1}^i a_j$。每请求吞吐约 $m/(T_{\rm draft}+T_{\rm verify}+T_{\rm other})$。 | 低批量 TPOT。要求正确的目标验证/拒绝采样以保持分布，比较同一基线的 $1/T_0$。草稿卡占用也计入预算。 |
| 36. 原生 MTP、多头或特征预测草稿 | 共享主干后将草稿时间换成 $T_{\rm heads}$ 或轻量特征模型耗时，同时实测新的 $a_j$ 和验证成本。 | 支持相应头的模型可降低 TPOT。独立预测的多头仍需验证。贪心匹配与随机采样分别检查，直接输出草稿会改变语义。 |
| 37. n-gram、prompt lookup 或后缀提议 | 用 $T_{\rm lookup}$ 替代模型草稿开销。以命中、未命中两类轮次分别累计 $\sum U/\sum T$。 | 代码、复制类等有重复片段的 TPOT。查找可很便宜，但有匹配不保证目标模型接受。索引占内存，未命中有探测开销。 |
| 38. 树形验证 | 一轮评估 $n_{\rm nodes}$ 个候选节点，交付约 $1+\mathbb E[d_{\rm chosen}]$ 个 token。$d_{\rm chosen}$ 是接受路径深度，分母用实测树验证时长。 | 好草稿且有剩余算力时的 TPOT。兄弟节点共享祖先，不能当成各自已提交。树形 mask、KV 空间、采样规则及 EOS 均要匹配。 |
| 39. 动态草稿深度与选择性投机 | 按状态 $x$ 在 $q=0,1,\ldots$ 中选择，使 $\mathbb E[U_q\mid x]/\mathbb E[T_q\mid x]$ 较高的深度。变化的 batch 和上下文都进入 $x$。 | 交互 TPOT、混合负载的吞吐。用留出流量估计接受率、误选惩罚和总墙钟。大批下多验证一个节点可能比单步更贵。 |
| 40. 约束解码、语法编译与掩码缓存 | 重复使用某语法 $n$ 次时，每请求平均成本约 $T_{\rm compile}/n+\sum_j(T_{{\rm mask},j}+T_{{\rm sample},j})$。可重叠部分按关键路径扣除。 | 必须返回结构化输出时的 TTFT/TPOT。固定语法、词表与约束语义。缓存键、掩码传输和语法状态推进仍有成本。 |

依据见 [Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html) · [Medusa](https://arxiv.org/abs/2401.10774) · [EAGLE-3](https://arxiv.org/abs/2503.01840) · [TensorRT-LLM 投机实现](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/speculative-decoding.md) · [XGrammar](https://arxiv.org/abs/2411.15100)

## 六、在线组批、路由与分池

线上有两个时钟。GPU 记录一步花了多久，用户从请求到达就开始等待。只在第一只时钟上变快的改动，可能被第二只时钟里的排队抵消。

| 策略 | 改哪笔账 | 哪个指标可能获益，需满足什么 |
| --- | --- | --- |
| 41. 连续批处理与逐轮补位 | 普通解码在第 $j$ 步有 $B_j$ 个活跃序列、各提交一枚 token 时，窗口吞吐为 $\sum_jB_j/\sum_jT_j$。 | 输出吞吐与 $G$。在步边界加入/移除请求可填补空槽。必须把 prefill 工作和等待纳入窗口，核实 TTFT。 |
| 42. 分块 prefill、混合 P/D 微批 | 把 $M$ 个输入 token 分成 $\lceil M/c\rceil$ 块。混合一步的计算量为 $F_{\rm pre}(c,h)+F_{\rm dec}(B)$，$h$ 是已处理历史。首字需等待所有输入块及调度间隙。 | 解码抖动、SLO 内 $G$。块越小越易穿插，也可能增加启动、权重重读，延后长请求首字。 |
| 43. 动态批量与等待窗口 | 主动攒批最多等 $w$ 秒，泊松到达时窗内平均新增 $\lambda w$ 条请求。比较 $U(B')/T(B')$ 与新增等待。 | 低批量、可容忍等待时的吞吐。实测 TTFT 尾部。超过内存或时延可行批量时应收紧窗口。 |
| 44. 长度分桶、短任务优先与公平调度 | 同批线性 padding 浪费为 $(B L_{\max}-\sum_i L_i) f$ FLOPs，$f$ 为每位置 FLOPs。请求完成时间为排队时间加执行时间。 | 变长请求的平均 E2E 或 $G$。已去 padding 时优势主要取决于形状、排队与批构成。输出长度估计误差会让长请求饥饿。 |
| 45. 准入、背压与截止时间 | 以预测 $T_{\rm queue}+T_{\rm service}$ 对比剩余截止时间。所有加压请求上的成功率为 $N_{\rm SLO}/N_{\rm offered}$，$G=N_{\rm SLO}/T_{\rm wall}$。 | 过载时保护尾时延。拒绝或丢弃不计成功，同时报告拒绝率，防止通过少接单虚增成功率。 |
| 46. 前缀感知、负载感知路由 | 对可选副本 $i$ 估计 $\widehat{\rm TTFT}_i=Q_i+T_{{\rm restore},i}+T_{{\rm pre},i}+T_{{\rm first},i}$，选预期完成早的节点。这几项按互不重叠区段归属。 | 重复前缀流量的 TTFT、均衡时的 $G$。优先命中可能使热副本排长队，需更新队列、驻留位置与热度。 |
| 47. Prefill / Decode 分池（PD） | 对每请求传 $v$ 字节，池能力为 $\mu_P,\mu_D$ 请求/秒，稳态完成率上界 $\min(\mu_P,\mu_D,\beta_{\rm link}/v)$。 | 有较强 P/D 干扰时的 $G$。要求同总卡数重新切分，另加首字排队与一次传输时延。$v=0$ 时移除链路约束。 |
| 48. 在线迁移与副本间重平衡 | 单请求迁移的净节时近似为 $Q_{\rm old}-Q_{\rm new}-(T_{\rm pause}+V_{\rm state}/\beta+T_{\rm resume})$，按暴露的搬运计。 | 热点或突发下的 TTFT/E2E。须预留状态空间、正确恢复 token/RNG/适配器，短请求往往来不及收回搬运开销。 |
| 49. 精确响应缓存与语义缓存 | 精确命中率 $p$ 时，平均时延约 $T_{\rm lookup}+pT_{\rm hit}+(1-p)T_{\rm miss}$，其中 hit/miss 为查找后的服务时间。 | 确定性重复查询的 E2E 与 $G$。需完整缓存键、权限隔离和时效。随机采样重复复用同一答案会改变独立性。语义近邻复用另列质量，披露命中 token 与新生成 token。 |
| 50. 输出流式刷新与前后端流水 | 每 $k$ 个输出 token 刷新一次，长度 $n$ 的响应约有 $\lceil n/k\rceil$ 次发送。固定逐 token 间隔 $\tau$ 时，组内最早 token 最多额外等 $(k-1)\tau$（定时器会改变此值）。 | 主机吞吐、客户端观察到的 TTFT/流畅度。单独处理首 token 可避免首包等待，记录帧中 token 数和客户端时钟。引擎内部 TPOT 可能不变。 |

依据见 [Orca 的迭代级调度](https://www.usenix.org/system/files/osdi22-yu.pdf) · [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) · [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) · [SGLang](https://arxiv.org/abs/2312.07104) · [Mooncake](https://arxiv.org/abs/2407.00079)

### 如何用这张表做一次判断

假设同一请求在副本 A 命中前缀，可省 40 ms 的 prefill，但 A 比副本 B 多排队 60 ms。两边其余时间相同，且 A 的缓存已经在 HBM。按第 46 项，送 A 的首字会晚 $60-40=20$ ms。如果另需从主机取回状态，把第 22 项的暴露搬运时间也加到 A。这给出可检验的判断：在相同到达轨迹上同时记录路由前的队列、复用 token 数和客户端 TTFT，检查命中收益是否覆盖等待。

这 50 项涵盖常见文本自回归解码器的 GPU 推理路径。多模态编码器、扩散式语言模型、训练侧搜索、能耗/散热和硬件微架构各需单独的任务与计量模型。具体后端的参数名、版本和默认值见主文。对显存、流量、并行度与复用的组合改变，需重算一次共同关键路径。[优化耦合](../optimization/coupling.md) · [测量协议](../../docs/benchmark-protocol.md)
