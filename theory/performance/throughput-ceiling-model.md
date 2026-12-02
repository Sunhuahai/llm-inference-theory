# 大语言模型推理服务吞吐量的理论上限

**工作报告　｜　计算方法、硬件测算与服务验证　｜　2026 年 12 月**

本项工作评估固定硬件和业务负载下，一套推理服务每秒最多能交付多少个输出 token。以每个有效输出为单位，分别核算计算量、显存读写量和跨卡通信量，再用各项资源每秒可提供的能力除以相应消耗。最先耗尽的资源决定当前方案的吞吐上界。在同一质量标准下比较可行部署，可以判断优化空间以及下一步应投入的环节。

$$
X_{\mathrm{out}}^\star \ \le\ U^\star
=\sup_{\theta\in\mathcal F}\ U(\theta),
\qquad U(\theta)=\min_{r:\,d_r(\theta)>0}\frac{C_r(\theta)}{d_r(\theta)} .
$$

这里，$\theta$ 是一套完整的部署方案，$\mathcal F$ 是符合约定条件的方案集合。$C_r$ 是资源 $r$ 每秒可提供的能力上界，$d_r$ 是该方案每个有效输出 token 在这项资源上的必要工作量下界。可选方案有限时，取其中最大的 $U(\theta)$ 即可。整机算力、带宽和卡间通信共用同一套部署配置。

**八卡算例。** 在 Qwen3-8B、每条请求输入 2,048 个 token、输出 512 个 token、每批 64 条序列的条件下，无前缀复用时算力分项约为 **18.38 万输出 token/s**。若每条请求实际复用 1,536 个前缀 token，在每轮理想提交 4 个 token 的设定下，算力分项上升到 **44.49 万**，解码显存读带宽分项为 **35.97 万**。在所核算的两项资源中，限制因素由计算转为显存读取。两组数字均为模型测算。面向 **30 万输出 token/s** 这一示例目标，正文进一步给出可在 H800 上逐项核对的资源预算。

**本阶段结果与后续安排**

| 工作事项 | 结果与用途 |
| --- | --- |
| 统一计算口径 | 建立整机输出吞吐总式，将批处理、前缀缓存、投机解码和多卡部署的收益换算到同一单位；同时保留首 token 时延、后续生成时延和达标请求数。 |
| 核验历史数据 | 复算八卡 H800 算例，并用公开 A800 的 1,027 对算子计时记录核对局部模型。原报告 H20 的两个端点与所列倍率使用的分母尚待确认。 |
| 下一阶段工作 | 在同一八卡负载上记录前缀实际复用长度、每轮最终提交数、每个输出的 HBM 读写字节，再用时延与成功率约束确定线上容量。 |

## 1　从硬件资源到服务指标

### 1.1　工作负载、交付单位与部署边界

token 是模型分词器使用的文本单位，本报告以服务最终交付的生成 token 计数。一次请求先完成预填充（prefill），处理输入并形成注意力机制所需的键值缓存（KV）；随后在解码阶段（decode）逐步生成后续内容。HBM 指 GPU 的高带宽显存。固定模型版本、精度及允许的质量误差、采样与停止条件、GPU 型号和数量。工作负载保留到达间隔、输入长度 $M$、实际输出长度 $N$、可复用前缀及请求类型的联合分布。这样，长请求较易超时、相同前缀在不同时刻到达等因素能保留在核算中。不同方案回放同一批请求，并执行相同的成功率与分组质量要求。

| 量 | 含义及取得方式 |
| --- | --- |
| $C_r$ | 每个设备或每条共享链路的能力，如稠密 FP8 FLOP/s、HBM 读写 byte/s、定向链路 byte/s。按实际执行精度、拓扑和流量方向取值。 |
| $d_r$ | 资源工作量除以交付的输出 token 数，单位为 FLOP/token、byte/token、CPU 核秒/token 等。预填充、解码、通信与调度均按相同分母分摊。 |
| $\theta$ | 精度与内核、批量与调度策略、前缀与 KV 缓存方式、投机深度、并行布局和各资源池卡数。动态批量按实际组批策略及其负载工作点核算。 |
| $\mathcal F$ | 满足模型语义、质量和硬件预算的配置。逐卡用显存约束筛选可驻留的批量；线上方案另叠加成功率及延迟目标。 |

### 1.2　上限公式的推导

在长度为 $T$ 秒的稳态窗口内，完成 $J$ 个请求，共交付 $O=\sum_i N_i$ 个输出 token。记资源 $r$ 为这批交付完成的工作量为 $D_r$。一端由必要工作量给出 $O\,d_r\le D_r$，另一端由硬件能力给出 $D_r\le C_r T$。两边除以 $T\,d_r$，即得 $X_{\mathrm{out}}=O/T\le C_r/d_r$。对所有资源同时取约束便得到首页主式。实际回放可用完整批次的首末时间；持续流量用长稳态窗口消除首尾在途请求的影响。该推导把 Roofline 的算力和带宽约束扩展到一次服务交付经过的各项资源。[Roofline 原始技术报告](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)

**变长与共享。** 设 $w_r$ 为每个成功请求分摊的平均资源工作量，则对应的单位输出工作量为 $w_r/\overline N$。实践中直接以总工作量除以总输出，保留长短请求的自然权重。一个批次共同读取的权重计一次，草稿拒绝、重算、抢占和失败重试产生的消耗也进入分子。将实际计数器读数代入可得到该次运行的资源强度；采用现有内核测得的有效速率，则得到该软件栈的工程预测。

**容量与在途并发。** 对每张卡 $g$、每个时刻 $t$，要求权重、驻留 KV、工作区和其他常驻分配之和不超过可用显存 $V_g$。若系统最多同时占用 $K$ 个请求槽，且每条成功请求平均至少占用 $h_{\min}$ 秒，$J$ 条请求的总占槽时间满足 $Jh_{\min}\le KT$，额外给出 $X_{\mathrm{out}}\le K\overline N/h_{\min}$。排队、运行和资源释放的起止边界须与槽位定义一致。多个微批形成流水线时，资源的长期占用决定稳态吞吐，单请求关键路径用于计算时延。[Little，排队系统中的平均在途数关系](https://doi.org/10.1287/opre.9.3.383)

**阶段改善与整机收益。** 若某阶段的峰值利用率为 28%，其耗时占基线不可重叠墙钟时间的 40%，且其余工作不变，将该阶段提升至峰值后，总耗时至少为原来的 $0.60+0.40\times0.28=0.712$。在这组假设下，整项任务最高可提速约 1.40 倍。工程上可先据此估计某个热点对全局的影响，再决定优化顺序。[Amdahl 原论文](https://doi.org/10.1145/1465482.1465560)

### 1.3　总吞吐、时延与达标吞吐

对同一批成功请求，客户端发送、收到首个有效输出和收到末个有效输出的时刻分别为 $a_i,f_i,z_i$。同一份记录可同时给出整机处理能力、用户等待时长和满足服务质量目标（SLO）的请求数量。[NVIDIA AIPerf 指标定义](https://docs.nvidia.com/aiperf/v0.13.0/reference/ai-perf-metrics-reference)

| 指标 | 统一公式 |
| --- | --- |
| 请求吞吐 $R$ | $J/T$，单位为请求/s。 |
| 输出吞吐 $X_{\mathrm{out}}$ | $\sum_iN_i/T=R\overline N$，单位为输出 token/s，是本报告的主指标。 |
| 总 token 吞吐 $X_{\mathrm{total}}$ | $\sum_i(M_i+N_i)/T=R(\overline M+\overline N)$，保留缓存命中的逻辑输入。 |
| 首 token 时延与后续生成时延 | $\mathrm{TTFT}_i=f_i-a_i$；当 $N_i>1$，$\mathrm{TPOT}_i=(z_i-f_i)/(N_i-1)$。 |
| 端到端生成时延 | $\mathrm{E2E}_i=z_i-a_i$；多 token 请求满足 $\mathrm{E2E}_i=\mathrm{TTFT}_i+(N_i-1)\mathrm{TPOT}_i$。 |
| 达标吞吐 | 令 $I_i$ 表示请求成功且同时满足适用的质量、时延门槛。达标请求吞吐为 $\sum_i I_i/T$，达标输出吞吐为 $\sum_i N_i I_i/T$。 |

**线上容量。** 给定目标达标率 $q$，以固定到达分布逐步提高到达率 $\lambda$。系统能稳定处理、同时满足联合达标率 $q$ 的最大到达率记为 $\lambda_{\mathrm{SLO}}$。达标率对所有到达请求统计；单 token 请求只评价适用的时延条件。各请求先计算时延，再报告 p50、p95 等分位数。第 2 节的固定长度负载下，每条输出 512 个 token，30 万输出 token/s 对应约 586 请求/s、150 万总 token/s；线上能承载的请求率由上述服务条件确定。[DistServe，OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

**时延预测。** 单请求的首 token 时延由接入、排队、首轮执行和返回四段互不重叠的时间组成。其后每次输出间隔记为 $\delta_{i,j}$，则 $\mathrm{E2E}_i=\mathrm{TTFT}_i+\sum_{j=2}^{N_i}\delta_{i,j}$。每段任务的开工时刻取任务就绪、所需资源空闲和前序任务完工三者的最晚值。沿执行时间线推至首个和末个有效输出，即可估计各项时延。一次流式返回可能包含多个 token，此时客户端按数据块记录抵达时刻及大小。

**同一批请求的指标核算。** 两条同时到达的请求分别输入 8、4 个 token，输出 3、2 个。第一条在 0.10 秒收到首 token，0.30 秒收完；第二条对应 0.20 秒和 0.50 秒。以 0.50 秒为窗口，请求吞吐为 4 请求/s，输出吞吐为 10 token/s，总吞吐为 34 token/s。两条请求的 TPOT 分别为 0.10 秒和 0.30 秒。若约定 TTFT 至多 0.15 秒且 TPOT 至多 0.20 秒，仅第一条达标，达标吞吐为 2 请求/s。

### 1.4　主要优化策略的分项计算

**计算与前缀复用。** 对标准稠密因果 Transformer，记层数为 $L$，查询头数为 $h_q$，头维为 $d$，每位置参与线性变换的权重元素数为 $P_{\mathrm{lin}}$，乘加按 2 FLOP 计。输入的已复用前缀长为 $H$，尚需处理 $u=M-H$ 个新位置。每个新位置需读取前缀及其之前的新位置。预填充 FLOP 数和普通解码一个新位置的 FLOP 数近似为

$$
F_P(H,u)\simeq 2P_{\mathrm{lin}}u+4Lh_qd\left(Hu+\frac{u(u+1)}2\right),
\qquad f_D(\ell)\simeq 2P_{\mathrm{lin}}+4Lh_qd\,\ell .
$$

$\ell$ 为本次注意力覆盖的位置数。若预填充生成首 token，剩余 $N-1$ 次普通解码的成本逐步求和，单请求得到 $F_P+\sum_{j=1}^{N-1} f_D(\ell_j)$，再除以输出长度即可计入主式。滑动窗口逐层替换覆盖位置，MoE 按实际激活专家计算，词表投影、归一化、采样等按所用内核补入。对变长流量先逐请求计算，再对全批汇总。[Transformer 推理分区与成本模型](https://arxiv.org/abs/2211.05102)

例如输入共 1,024 个 token，实际复用前 512 个。剩余线性投影工作量约为原来的一半；后 512 个位置仍须对已缓存的前缀做注意力计算。按有效查询—键配对数核算，注意力计算量仅减少约 25%。因此，同一个前缀命中比例会给计算的不同部分带来不同收益。

**显存带宽、批量与 KV。** 令 $s=2Lh_{\mathrm{kv}}db_{\mathrm{kv}}$ 为每个历史 token 的 KV 净字节数，其中 $b_{\mathrm{kv}}$ 是每个元素的字节数。一轮有 $B$ 条等长序列，独立扫描各自历史 KV，权重的 HBM 读取量为 $W_{\mathrm{rd}}$，每条平均提交 $m$ 个输出 token。若这批 KV 能在一轮内各读取一次，该轮每个有效输出分摊的流量为

$$
d_{\mathrm{HBM,round}}=
\frac{W_{\mathrm{rd}}+B\ell s+D_{\mathrm{extra}}}{Bm}.
$$

$D_{\mathrm{extra}}$ 包含本轮 KV 新写入、激活及其他显存读写。整机服务还需加入预填充流量，并计入跨批存留、量化尺度、页块和草稿器的影响。共享前缀可能同时节省计算、容量和读取，三者分别用实际复用位置、唯一物理块、HBM 字节核算。动态批量按各轮总字节除以各轮提交总数。[PagedAttention](https://arxiv.org/abs/2309.06180) · [Hydragen](https://arxiv.org/abs/2402.05099)

**投机解码。** 线性草稿深度为 $k$，$p_j$ 为前 $j-1$ 个均通过时第 $j$ 个也通过的条件概率。带额外目标 token 的验证方案在输出结束前，理想平均提交数为 $m=1+\sum_{j=1}^k\prod_{a=1}^jp_a$。验证、起草和回滚的计算与流量计入本轮；收益取决于每个最终提交 token 分摊的总成本。同一批量和长度下，若普通轮时为 $t_0$，投机轮时为 $t_s$，则该解码阶段的速度比为 $m t_0/t_s$。实际服务按提交数处理序列结束与批量变化。[投机解码原论文](https://proceedings.mlr.press/v202/leviathan23a.html)

例如草稿深度取 3，各位置条件接受率均取 0.6，平均每轮可提交 $1+0.6+0.6^2+0.6^3=2.176$ 个 token。若普通单轮用时 5 ms，投机轮用时 8 ms，该解码阶段的速度比为 1.36。轮时达到 10.88 ms 时，两种方案的单位输出耗时相同。

**多卡并行与预填充／解码分离。** 张量并行逐卡核算计算、逐链路核算集合通信。例如 $k$ 张卡做环形 all-reduce，每张卡的原始张量为 $A$ 字节，则每张卡发送 $2(k-1)A/k$ 字节。按实际调用次数和物理路由累加，得到各链路的单位输出流量。专家并行还要核对负载最高的卡。数据并行可汇总独立副本的吞吐，共享网络与 CPU 仍使用整个集群的流量。[NCCL 集合通信计量定义](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)

预填充池（P）与解码池（D）分设时，设 P 池容量为 $R_P$ 请求/s，瓶颈链路单向带宽为 $\beta$，每请求实际交接 $v$ 字节，D 池每秒处理 $X_D$ 个后续 token。首 token 由 P 交付时，

$$
R_{\mathrm{PD}}\le\min\left(R_P,\frac{\beta}{v},\frac{X_D}{\overline{N-1}}\right),
\qquad X_{\mathrm{out}}=R_{\mathrm{PD}}\overline N .
$$

三项均为请求/s，总卡数固定为 $K_P+K_D$。选择卡数分配时，对每种分配重算这三项。P 和 D 共置时，将同一资源上的两阶段工作量相加。KV 在首 token 发出前或发出后交接，其暴露时间分别进入 TTFT 或后续输出间隔。[DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

**分池算例。** 设 P 池可承载 100 请求/s，D 池可生成 24,000 个后续 token/s，每条共输出 401 个 token，首 token 由 P 交付。则 D 池容量为 $24{,}000/400=60$ 请求/s。每请求需搬运 100 MB，链路带宽为 5 GB/s，对应 50 请求/s。三者取小，整机每秒至多交付 $50\times401=20{,}050$ 个输出 token。若 D 端已有一半所需 KV，链路容量提高到 100 请求/s，此时 D 池的 60 请求/s 成为新的限制。

| 其余主要策略 | 在公式中更新的量 |
| --- | --- |
| 权重／KV 量化、分层缓存与卸载 | 重算元素字节、尺度、工作区、重取字节、转换算子和所用精度峰值。显存释放后按新容量重算可行批量。 |
| Attention 内核、融合与 CUDA Graph | 更新中间张量的 HBM 读写、每轮启动及同步时间。融合影响流量；图捕获的收益由暴露在关键路径上的主机开销决定。 |
| 连续批处理、分块预填充与路由 | 重算实际批量、队列、缓存命中和在途时间。相同峰值下，更均衡的批次与更少的阻塞可改变线上达标容量。 |
| 流水并行与通信重叠 | 各流水段按单位交付的资源占用取瓶颈。对同一请求，以依赖图的完工时刻计算时延，重叠区间计一次。 |

第 4 章按六类机制列出 50 项策略的分项公式、适用条件和收益指标。第 5 章将这些机制落实到 vLLM 的服务配置与测量方法。

## 2　八卡 H800 的吞吐测算与目标反推

### 2.1　共同条件与单位成本

以 8 张 H800 SXM 80 GB 运行 Qwen3-8B 为例。模型有 36 层、32 个查询头、8 个 KV 头，头维 128。取稠密 FP8 峰值每卡 1,979 TFLOP/s、HBM 带宽 3.35 TB/s，8 卡均匀分片时合计 **15.832 PFLOP/s、26.8 TB/s**。FP8 KV 每个历史 token 占 **73,728 B**。GB、TB 采用十进制。案例沿用原稿的权重 8.2 GB、平均解码上下文 2,304、每轮 3 个草稿位置全部通过的理想设定。批量固定为 64；两种配置采用相同的请求条件，前缀复用以每条实际省去的输入位置数计。[Qwen3-8B 固定版本配置](https://huggingface.co/Qwen/Qwen3-8B/blob/e8bbd8252970581ea5b08b6a5b3e668adaf3161a/config.json) · [NVIDIA H800 规格与稀疏算力脚注](https://servermall.com/upload/iblock/d78/4zfhbbs49vx592uxwp1yeuhuhxye9444/NVIDIA_H800_GPU_Datasheet.pdf)

**计算分项。** 沿用原稿的长输出近似，以 $P_{\mathrm{lin}}\simeq8.2\times10^9$ 估算每位置线性计算，按每个草稿位置另计目标位置的 $1/36$，则每个输出分摊的验证与起草计算为 $f_D(2304)(1+3/(4\times36))=18.129$ GFLOP。以 $F_P(H,2048-H)/512$ 加上该项，得到下表的单位计算量。精确回放使用第 1.4 节的首 token 归属与末轮实际提交数。

**带宽分项。** 采用每轮权重读取一次、每条序列独立扫描历史 KV 一次的实现假设。64 条序列的历史 KV 合计占用 10.87 GB；按每个有效输出分摊，权重读取为 $8.2\,\mathrm{GB}/(64\times4)=32.03$ MB，历史 KV 读取为 $2304\times73728/4=42.47$ MB，合计 **74.50 MB**。这两项构成解码读取预算；其余显存流量在第 2.2 节按目标吞吐单独列账。

| 相同输入输出与批量 | 无可复用前缀 | 每条复用 1,536 个前缀 token |
| --- | ---: | ---: |
| 每个输出分摊的预填充计算 | 68.017 GFLOP | 17.457 GFLOP |
| 加上验证与起草后的总计算 | 86.146 GFLOP | 35.586 GFLOP |
| 算力分项（万输出 token/s） | **18.38** | **44.49** |
| 解码权重与历史 KV 的带宽分项（同单位） | 35.97 | 35.97 |
| 两项取小（同单位） | **18.38，计算受限** | **35.97，读取受限** |

前缀复用降低了预填充计算。两个场景沿用相同的解码扫描方式，因而带宽分项相同。若部署支持同批共享前缀读取，还可进一步降低这项流量。原稿满批 3,154 条时的 **62.16 万**对应同一解码带宽分项在更大批量下的测算；它与本表的 35.97 万采用不同批量。两种批量及原报告数值的对照见第 3.1 节。

![八卡 H800 上，随复用前缀增多，计算分项上升，与解码读取分项相交。](../../visualizations/diagrams/h800-prefix-throughput-ceiling.svg)

**图 1　前缀复用长度与吞吐上限。** 实线取两项资源约束的较小值。沿用本节假设，复用长度达到 1,024 个 token 时，模型上界跨过 30 万输出 token/s；达到 1,286 个时，解码读取成为更紧的约束。

### 2.2　将 30 万输出 token/s 换算为工程指标

设目标输出吞吐为 $x$，每项资源允许的单位消耗就是 $C_r/x$。取 $x=300{,}000$ 输出 token/s。它是用于检验方案的目标值，两项关键预算如下。

| 预算 | 由目标倒推的结果 | 核对要点 |
| --- | --- | --- |
| 算力 | 最多 **52.77 GFLOP/输出**。保持上述模型与提交数，解 $F_P(H,2048-H)/512+18.129\ {\rm GFLOP}\le52.773\ {\rm GFLOP}$，最小整数解为 **$H=1024$**（用未舍入值求解）。 | 无复用时的 86.146 已超过预算。复用 1,536 个位置时为 35.586，可把实际命中位置及验证开销与该预算对照。 |
| HBM | 8 卡合计最多 **89.33 MB/输出**。扣除解码权重及历史 KV 的 74.50 MB，余下 **14.83 MB/输出**。 | 剩余额度由预填充、激活、KV 新写入及草稿器等共享。每卡读写字节除以同窗整机输出后，与单卡预算 11.17 MB/输出核对。 |

同一目标还要求理想每轮平均提交数至少为 $(8.2\,\mathrm{GB}/64+2304\times73728\,\mathrm B)/(89.33\,\mathrm{MB})\approx3.34$。在本例的解码扫描方式下，若记录到的实际提交数低于此值，单是权重与历史 KV 就已用完预算。若该项达标，下一步应核对剩余 HBM 流量、最忙链路和时延达标率。由此可以在上机前明确采哪些数据，也可以在测试后解释吞吐差额出现在哪一项。

## 3　算例复核、实测证据与适用范围

第 2 章固定每批 64 条请求，考察复用前缀能否达到指定的输出吞吐。本章核查另一种工作点，即原始报告中按显存容量最大化的批量，并说明已有算子测试、服务仿真和内部部署记录各能验证哪一级结论。[原始技术报告，第 4–13 页](../../upload/调研报告_推理性能理论上限.pdf)

### 3.1　八卡 H800 在最大批量处的复算

继续使用 Qwen3-8B、8 张 H800 SXM 80 GB、FP8 权重与 KV、2,048 输入和 512 输出。每个历史 token 的 KV 净载荷为 $s=2\times36\times8\times128=73{,}728$ 字节。每条序列按中段历史长度 $\ell=2{,}304$ 计，KV 共占 $169{,}869{,}312$ 字节，即 162 MiB。假设 8 卡均匀分片，每条序列独占 KV，每卡可用显存按十进制容量的 85% 计算，权重净占用近似为 8.2 GB。[Qwen3-8B 固定配置](https://huggingface.co/Qwen/Qwen3-8B/blob/e8bbd8252970581ea5b08b6a5b3e668adaf3161a/config.json) · [NVIDIA H800 规格与稀疏算力脚注](https://servermall.com/upload/iblock/d78/4zfhbbs49vx592uxwp1yeuhuhxye9444/NVIDIA_H800_GPU_Datasheet.pdf)

| 项目 | 公式及结果 |
| --- | --- |
| 可分给 KV 的容量 | $8\times0.85\times80-8.2=535.8$ GB。忽略工作区、草稿器、块碎片与量化元数据。 |
| 等长序列的最大同时驻留数 | $B_{\max}=\lfloor535.8\times10^9/169{,}869{,}312\rfloor=3{,}154$。这属于所设容量模型的可行点。 |
| 一次理想验证 | 每条每轮交付 4 个 token，共交付 $3{,}154\times4=12{,}616$ 个。权重读一次、各序列历史 KV 读一次，合计约 543.97 GB。 |
| 单轮 HBM 读取时间与输出分项 | $543.97/(8\times3{,}350)=0.02030$ s，因此 $12{,}616/0.02030\approx62.16$ 万输出 token/s。 |
| 与 61.2 万的差别 | 每卡改取 3.30 TB/s，相同计算得到 61.23 万。原始计算未列足以确认所用带宽的中间值，此处仅检验对输入参数的敏感性。 |

![两种缓存条件下，随活跃序列数增加的计算与显存带宽分项包络](../../visualizations/diagrams/h800-ceiling-batch.svg)

**图 2　批量从 1 增至 3,154 时的双资源估计。** 无可复用前缀时，每交付一个输出的计算量约为 86.15 GFLOP，按八卡稠密 FP8 峰值折合约 **18.38 万输出 token/s**。理想全命中端点沿用逐序列独立读取历史 KV 的假设，在最大批量处得到 **62.16 万**的带宽分项。若同批共享前缀还能共享物理页或读取，容量与流量应分别重算。投机接受率、草稿器成本、卡间通信、预填充搬运和全部读写均影响实际吞吐。原始报告的 61.2 万与 18.4 万之比约为 3.33，这是两个情景的估值之比。原报告中的单卡约 6,400 输出 token/s 与后列的 6,252 单点不提供同一八卡工作点的实测基线。

### 3.2　八卡 H20 的可复核范围

原始报告对 Qwen3.8 给出两个端点，前缀理想全命中为 **18.0 万**、无可复用前缀为 **2.6 万**输出 token/s，另列“前缀缓存最高 4.9 倍”。若两个端点使用相同基线和输出口径，直接相除为 $18.0/2.6\approx6.92$。以 18.0 万为分子，要得到 4.9 倍，分母应约为 3.67 万。报告未列出这个分母对应的运行条件，因此三项结果应分别保留。

原始资料给出 96 GB 卡、FP8 权重约 124.6 GB，另有资源范围待核的 3,000 token/s 单点。H20 有多个显存规格，Qwen3.8 包含多个 checkpoint。要重建工作量，需指定 checkpoint 版本、全注意力与其他层的配置、活动及常驻专家、P/D 分池卡数、缓存命中和草稿条件。每种方案再按同一输出分母核算计算、HBM 和链路约束。仅凭显存容量可以检查模型如何放置，无法反推集合通信或服务吞吐。[NVIDIA H20 型号表](https://docs.nvidia.com/ai-enterprise/release-8/latest/infra-software/vgpu/reference/hopper.html) · [Qwen3.8 官方模型列表](https://github.com/QwenLM/Qwen3.8)

### 3.3　A800 算子评测的独立回放

固定 Uni3Sim 提交 `ec4c797`，从上游读取其公开 A800 计时记录，在 CPU 上重新运行 forward 预测和评分。共配对 **1,027** 个算例，参考值为上游采集的 Nsight Systems 计时中位数。本次在 CPU 上复现了原始报告第 10 页图 1 的误差统计。[Uni3Sim 固定版本、数据及运行说明](https://github.com/thu-nics/uni3sim/blob/ec4c797f3009f918b21df66555118e39430b8e46/README.md)

| 统计对象 | 结果 | 可支持的判断 |
| --- | --- | --- |
| 全部算例等权 | MAPE 7.95%，中位 5.67%，P90 为 16.47%，最大 53.94% | 回答一个测试形状相对参考时长会偏离多少，保留尾部误差。 |
| 按参考时长加权 | $\sum_i\lvert\widehat t_i-t_i\rvert/\sum_i t_i=3.24\%$ | 长算子占较大权重。目标服务中各形状的发生次数仍需由实际时间线取得。 |
| 分算子族的 MAPE | GEMM 221 例，6.34%。MoE 176 例，6.50%。注意力 334 例，5.94%。向量与逐元素 296 例，12.30%。 | 使用模型前，可先核对目标工作负载的主导算子族及形状是否在验证范围内。 |

在该提交完成依赖配置并取得 Git LFS 数据后，可用下列命令回放。统计值位于生成的 `result.visualization.json` 的 `kernel_overview.metrics.forward`。覆盖范围另计 638 个部分支持和 1,692 个仅有聚合计时的内部 kernel 条目，其计数粒度与 1,027 个算例不同。

```bash
python scripts/evaluation/kernel/run_kernel_evaluation.py \
  --hardware-id nvidia_a800 --mode forward --jobs 3 --interactive-report
```

**服务级时间线。** 原始报告第 10 页图 2 的两条请求共模拟了 18.064 ms，由此得到 $2/0.018064=110.72$ 请求/s。图示平均 TTFT 为 4.542 ms、平均 TPOT 为 4.508 ms，调度器 CPU 未计时。这组数验证输出指标的生成流程。若要估计真实服务误差，应在相同到达轨迹、输出长度和配置下配对真机与仿真记录。

**通信与端到端误差。** ProtoBridge 论文在 H200 NVLink4 和 C500 MetaXLink 上分别报告 17.8% 和 10.3% 的通信时延平均误差。通信与算子的百分比不能直接相加得到服务误差。串行段需按真实耗时加权，并行段取决于关键路径，排队还会放大运行时间的变化。原始报告估计的端到端 10%–20% 仍需独立服务级回放验证。[ProtoBridge](https://arxiv.org/html/2611.30191v1) · [Vidur 服务仿真](https://proceedings.mlsys.org/paper_files/paper/2024/file/b74a8de47d2b3c928360e0a011f48351-Paper-Conference.pdf)

### 3.4　内部标定与公开工具的证据层级

内部推演平台报告 18 个配置点的平均误差 3.7%，其中 H800 为 2.7%、H20 为 7.0%。现有材料可追溯到汇总值。要独立验证，需要逐点的预测、实测、指标定义、硬件与配置、计权方式和校准／留出划分。对待优化集群，更有判别力的问题是同一留出负载下，候选配置的排序能否保持，以及误差是否随到达率接近容量而增大。

| 工具或评测 | 可核对的结果 | 对部署判断的用途 |
| --- | --- | --- |
| LLM-Viewer、InferSim | LLM-Viewer 用 Roofline 分析形状与资源。InferSim 官方 H20/Qwen3-8B-FP8 decode 预测 2,581、实测 2,682 token/s/GPU，低 3.8%。原报告 H800 单点预测约 2,530、实测 6,252，低 59.5%。 | 适合先识别限制项。两个点的设备与负载不同，单点偏差无法单独确定模型失准的原因。[LLM-Viewer](https://github.com/hahnyuan/LLM-Viewer/blob/1893e4b5705de4cec267562fdce5f6e5b9229ba2/README.md) · [InferSim 原始对照](https://github.com/alibaba/InferSim/blob/d12ec47f83d5896efd77007ad5d5f2ad044c2876/README.md) |
| AIConfigurator、Vidur | AIConfigurator 在 H100 SXM 聚合部署上报告总体 TPOT MAPE 7.8%，三组 TTFT MAPE 为 16.9%–22.1%，后者剔除超过 1 秒的 TTFT。Vidur 在论文测试范围内报告推理延迟误差低于 9%。 | 工具可给出上机候选。应再按本地到达过程与服务门槛检查排序。对长尾 TTFT 尤其要保留超标点。[AIConfigurator §5.1](https://arxiv.org/html/2601.06288v1#S5.SS1) · [Vidur](https://arxiv.org/abs/2405.05465) |
| Uni3Sim、LLMServingSim 2.0、rLLM | Uni3Sim 的 A800 结果见 3.3 节。LLMServingSim 2.0 的 0.95% 汇总了论文测试部署中的性能、显存及功耗等指标。rLLM 将实际服务栈纳入硬件方案评估。 | 若要比较绝对精度，须在同一留出负载上分别计算 TTFT、TPOT 和吞吐误差。不能用跨指标平均数为算子与服务模拟器排名。[LLMServingSim 2.0](https://arxiv.org/html/2602.23036v2) · [rLLM](https://doi.org/10.1145/3845814.3850087) |
| 上游内核微基准与多轮服务仿真 | DeepGEMM 公布 H800 FP8 特定 GEMM 最高 1,550 TFLOP/s，约为本报告所用稠密峰值的 78%。TokenSimV3 在 GB200/GB300 多节点 Agent 负载上报告吞吐误差 7.1%–9.9%。 | 前者用于估计相应精度、形状的计算效率。后者提示缓存命中还需区分 GPU、主机和远端存储的取回时间。[DeepGEMM 项目记录](https://github.com/deepseek-ai/DeepGEMM) · [TokenSimV3](https://arxiv.org/abs/2611.35704v1) |

比较外部性能结果时一并记录模型、GPU 数量、质量、缓存状态、输入输出分布、压测窗口和延迟分位数。对于 MLPerf Inference 成绩，还要对齐指定轮次、场景、质量门槛与查询规则。例如其 LLM 规则允许同一请求内使用 KV，要求完整计算每条输入查询。业务场景可按真实命中率复用前缀，据此测得的吞吐单独列报。Server 场景可测试多个到达率。正式审计指南的 2% 是复跑差异的判断惯例。[MLPerf Inference 规则 §§4、5、9.4](https://github.com/mlcommons/inference_policies/blob/d3eba2f21026d868ad65cdcad2bb81e4a17ce3d3/inference_rules.adoc) · [审计指南 §2.2.3](https://github.com/mlcommons/inference_policies/blob/d3eba2f21026d868ad65cdcad2bb81e4a17ce3d3/MLPerf_Audit_Guidelines.adoc)

## 4　推理优化策略的分项核算

第 1.4 节给出了从计算、搬运和提交数推导吞吐的方法。本章列出 50 种策略，供确定瓶颈后逐项核算。比较时固定工作负载与资源预算，先写出变化的资源项，再把所有分项代回同一个部署方案。调整精度、结构或采样语义时，另行检验任务质量。

若 KV 读取占一步显存流量的 20%，将其字节减半，总流量下降 10%。假设整步受 HBM 带宽限制且转换无成本，相应加速为 $1/0.9=1.11$ 倍。其他资源先饱和时，收益更小。

以下各表中，$F$、$D$、$V$ 分别为同一工作窗口内的计算量、指定存储界面的读写字节和指定链路的通信字节。$P$ 为算力，$\beta$ 为带宽，$M_{\rm res}$ 为驻留字节。$M$ 为输入长度，$\ell$ 为注意力覆盖长度，$B$ 为活跃序列数，$O$ 为实际交付的输出 token 数。$X_{\rm out}=O/T$ 为输出吞吐，$G$ 表示达标请求吞吐。带有有效速率、命中率或队列估计的公式需要目标工作点数据。

### 4.1　模型结构与数值表示

令 $n_w$ 为相关权重元素数，$b_w,b_{\rm kv}$ 为每个权重、KV 元素的字节数。$h_q,h_{\rm kv},d$ 为查询头数、KV 头数、头维。以下 KV 计量先看一个全注意力层、一条序列，跨层时按真实层数求和。

| 策略 | 工作量或时间变化 | 指标、条件与代价 |
| --- | --- | --- |
| 1. 仅量化权重（W4A16 等） | 权重字节由 $n_w b_w$ 变为 $n_w b'_w+D_{\rm scales}+D_{\rm zeros}$。 | 小批 decode 的 TPOT、装卡容量。加上解包与反量化时间，校验精度。权重能留在片上时须按真实 HBM 读取记。 |
| 2. 权重和激活共同低精度（W8A8、FP8） | 线性层计算时间约由 $F/P_{\rm old,eff}$ 变为 $F/P_{\rm low,eff}+T_{\rm cast}$，同时重算输入、输出字节。 | 大矩阵 prefill 的 TTFT 或吞吐。需要相应 Tensor Core 路径，累积类型、缩放和形状影响实效率。仅压缩存储时不能换算力峰值。 |
| 3. KV 量化 | 全精历史 $2\ell h_{\rm kv}d\,b_{\rm kv}$ 改为 $2h_{\rm kv}d[(\ell-r)b'_{\rm kv}+r b_{\rm kv}]+D_{\rm meta}$。$r$ 是保留的全精最近 token 数。 | 长上下文 TPOT 与可并发数。读写带宽、容量分别结算。计入缩放、打包、还原及精度变化。 |
| 4. GQA / MQA | KV 每 token 字节从 $2h_qd b_{\rm kv}$ 降为 $2h_{\rm kv}d b_{\rm kv}$。全注意力 decode 的主要点积仍约 $4h_qd\,\ell$ FLOP。 | KV 容量、长上下文 TPOT。读取压缩比依赖不同查询头共享载入的 KV。修改头分组通常需相应 checkpoint。 |
| 5. 多头潜在注意力（MLA） | 按吸收投影后的实现，历史状态约 $\ell(d_c+d_R)b_{\rm kv}$。$d_c,d_R$ 是潜在向量和旋转位置部分的维数。 | 长上下文容量与 TPOT。核算额外投影和吸收后点积的实际维度。分头展开再落回 HBM 会减少带宽收益。 |
| 6. 局部窗口、块稀疏或动态选块 | 每头实际访问 $k$ 个历史位置时，点积约由 $4h_qd\,\ell$ 降为 $4h_qdk$，另加 $F_{\rm select}$。 | 长上下文 TTFT/TPOT。固定滑窗可释放过期页。动态选择若仍需扫描索引或保留全部 KV，要分别计读取与容量。改变既有掩码需验质量。 |
| 7. 线性注意力、SSM 与混合层 | 有界递推状态每层每请求占 $S_{\rm state}$ 字节。单步按 $F_{\rm update}$ 及状态读写计。混合模型合计 $M_{\rm res}=\sum_{\rm full}\ell s_{{\rm KV},j}+\sum_{\rm recurrent}S_j$。 | 长上下文 TPOT、容量。固定状态的大小和更新成本取决于架构。分叉或回滚要保留相应边界状态。 |
| 8. 稀疏激活 MoE | 每 token 线性层约 $2(n_{\rm shared}+\sum_{e\in {\rm top}\ k}n_e)$ FLOP。一步权重流量取决于整批触及的**不同**专家集合。 | 降低每个 token 的活动计算量。存储仍需容纳所有驻留专家，注意路由开销、热专家及跨卡通信。改变 $k$ 要验质量。 |
| 9. 结构化权重稀疏与剪枝 | 对支持 2:4 的矩阵，在每四个原始权重保留两个非零值时，压缩体积约 $n_w b_w/2+D_{\rm index}$。计算时间用实际稀疏核的有效速率校准。 | 线性层的容量、TTFT 或 TPOT。稀疏峰值须与按稠密等效或按非零 FLOPs 的同一口径配对。对稠密 checkpoint 剪枝须验质量，任意稀疏掩码未必有硬件支持。 |

资料来源　[AWQ](https://arxiv.org/abs/2306.00978) · [SmoothQuant](https://arxiv.org/abs/2211.10438) · [KIVI](https://arxiv.org/abs/2402.02750) · [GQA](https://arxiv.org/abs/2305.13245) · [DeepSeek-V2 的 MLA 与 MoE](https://arxiv.org/abs/2405.04434) · [Mistral 的滑窗](https://arxiv.org/abs/2310.06825) · [Mamba](https://arxiv.org/abs/2312.00752) · [NVIDIA 结构化稀疏](https://developer.nvidia.com/blog/exploiting-ampere-structured-sparsity-with-cusparselt/)

### 4.2　内核、访存与执行开销

内核优化会改变显存流量、有效计算速率或主机开销。若中间张量先写回 HBM 再读回，消除该中间张量可节省两次传输。

| 策略 | 工作量或时间变化 | 指标、条件与代价 |
| --- | --- | --- |
| 10. FlashAttention 分块与在线 softmax | 若原实现把 $n$ 个分数元素写回再读回，仅这趟往返即为 $2nb$ 字节。分块可消去这项，另计分块后 Q/K/V 的重读。 | 长 prompt 的 TTFT。保持数学注意力，实际节省取决于片上容量。已有融合后端时这部分流量可能已消除。 |
| 11. 相邻算子融合 | 消去 $J$ 个不再跨 HBM 的中间张量，$\Delta D\simeq-2\sum_j m_j+D_{\rm spill}$。其中 $m_j$ 为中间张量的字节数。还可减少暴露的 launch 次数。 | TPOT 或 TTFT。核实中间值是否已有缓存，寄存器溢出或占用率下降会增加代价。 |
| 12. Tile、布局、形状特化与选后端 | $T'\simeq F_{\rm padded}/P'_{\rm eff}+T_{\rm layout}$（计算主导）。单维对齐到 $t$ 时 $n'=t\lceil n/t\rceil$。 | 大矩阵 TTFT、小矩阵 TPOT。测真实形状与尾波。若为换布局须复制，计入该复制并考虑可摊销的调用次数。 |
| 13. 单卡 split-KV 解码 | 将一条历史拆成 $s$ 段，$T'\simeq\max_j T_j+T_{\rm merge}$，适用于分段能并行。重新读写部分 softmax 状态。 | 小批长历史的 TPOT。拆分补足 GPU 并行度。短历史或已满载时合并可能更慢。 |
| 14. 去 padding、变长打包 | 对线性层，处理位置数从 $B\max_i \ell_i$ 降为 $\sum_i\ell_i$。全注意力按各请求自己的有效位置对数计。 | 长短混批时 TTFT、吞吐。需要正确的分段边界、位置编码和 mask。打包与恢复原请求顺序有成本。 |
| 15. CUDA Graph 与图形状桶 | 对暴露的主机发射开销，$T_{\rm host}:k\,t_{\rm launch}\rightarrow t_{\rm replay}+T_{\rm fallback}$。另计捕获成本除复用次数。 | 小批 TPOT、波动。固定地址、形状与静态缓冲有约束。不同桶造成 padding 或显存浪费，已隐藏的开销不能再扣。 |
| 16. GPU 内双缓冲、计算与载入流水化 | $n$ 个等长 tile、独立搬运和计算时，$T'\simeq t_{\rm copy}+t_{\rm calc}+(n-1)\max(t_{\rm copy},t_{\rm calc})$。 | prefill 或内核 TPOT。需异步载入机制与足够片上缓冲。短核的启动、排空占比大。 |
| 17. 分组 GEMM 与多 LoRA 合批 | 对低秩适配器，单 token、单线性层额外 $2r(d_{\rm in}+d_{\rm out})$ FLOP。$k$ 个小 GEMM 分组后将 $k$ 次启动压到较少次。 | 多租户 $G$、尾时延。基座权重可共享。每个请求仍需正确适配器，秩、组大小不均和权重换入会削弱收益。 |

资料来源　[FlashAttention](https://arxiv.org/abs/2205.14135) · [FlashInfer](https://arxiv.org/abs/2501.01005) · [FlashInfer 的分段与合并](https://docs.flashinfer.ai/tutorials/recursive_attention.html) · [NVIDIA 矩阵乘指南](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html) · [CUDA Graph 发射开销](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/) · [S-LoRA](https://arxiv.org/abs/2311.03285) · [PackInfer（2026，变长与共享前缀）](https://arxiv.org/abs/2602.06072)

### 4.3　状态复用、显存容量与分层存储

缓存按驻留位置、实际跳过的计算、实际消除的读取分别计量。两个请求共享同一物理页时，内核仍可能分别从 HBM 读取该页。

| 策略 | 工作量或时间变化 | 指标、条件与代价 |
| --- | --- | --- |
| 18. 分页 KV 与按需分配 | 页含 $p$ 个 token，每 token 状态 $s$ 字节。无共享时占用 $ps\sum_i\lceil \ell_i/p\rceil$。 | 容量、可并发数及 $G$。每条序列尾页最多浪费 $(p-1)s$。页表查询、离散访问与所用内核影响 TPOT。 |
| 19. 精确前缀缓存（APC、RadixAttention） | 长度为 $M$ 的 prompt 有 $h$ 个已驻留、可跳过的 token，未命中后缀 $u=M-h$。少算 $h$ 个位置的线性层，后缀仍有 $hu+u(u+1)/2$ 个因果位置对/头。 | 重复前缀的 TTFT、prefill 容量。模型、适配器、位置、词元与缓存键须相容。按完整可复用块及首个 logits 的实际生成方式计数。 |
| 20. 批内共享前缀的级联注意力 | $B$ 个 query 共享 $h$ 个历史 token，若能让每个共享块只从 HBM 载入一次，理想省 $(B-1)hs$ 字节/步。 | decode 的 TPOT。每个 query 的分数仍须计算。需要把有共享的请求合批，计入状态合并和可能的块重读。 |
| 21. 分叉共享与写时复制 | $q$ 个分支保留相同 $h$ 个 token，完整只读页理想省 $(q-1)p\lfloor h/p\rfloor s$ 字节。 | beam/并行采样的显存与吞吐。分支写入要复制部分尾页，所有候选的目标模型计算仍在。 |
| 22. KV 卸载到 CPU、远端或 SSD | 对一次恢复，比较 $T_{\rm load}=t_{\rm setup}+D_{\rm move}/\beta_{\rm tier}$ 与 $T_{\rm recompute}$。另记写出时间与占用。 | 超显存上下文、重访时的首 token 时延。链路拥塞、页命中和驻留时长决定盈亏。若每步都从二级载入，要按每步算。 |
| 23. 分层 KV 的压缩传输 | 压缩率 $c=D_{\rm raw}/D_{\rm wire}$，$T'=T_{\rm enc}+D_{\rm raw}/(c\beta)+T_{\rm dec}$，流水时只计暴露部分。 | 慢链路的恢复 TTFT。压缩/解压占 CPU 或 GPU。有损格式需验证质量，无损格式需测试真实压缩率。 |
| 24. 提前取回与逐层交叠 | 若无争用且可提前 $t_{\rm lead}$ 启动，一批数据暴露的等待约为 $\max(0,T_{\rm load}-t_{\rm lead})$。 | 首 token 时延或跨层等待。需知道下一次使用的页，有足够缓冲。误预取耗带宽并挤出有效页。 |
| 25. KV 驱逐、抢占与重算 | 预计保留页 $i$ 可节约 $p_i(T_{{\rm recompute},i}-T_{{\rm hit},i})$ 秒，$p_i$ 是指定窗口内再用概率。容量不足时比较每字节价值。 | 缓存 TTFT、过载时 $G$。计入被抢占请求的排队、重算与写出。驱逐后按需重算可保持语义，主动丢弃仍需参加注意力的位置会改变输出。 |
| 26. 权重卸载与按层流式载入 | 将 $W_{\rm off}$ 字节常驻主机，每次需重新载入的权重为 $D_{\rm reload}$。串行时每步增加 $D_{\rm reload}/\beta_{\rm host}$ 秒。层间预取只扣能重叠的部分。 | 让原本放不下的模型运行，也可能允许更大批量。对每次载入实际服务的所有微批摊销，并与 KV 共用链路时计入竞争。 |

资料来源　[PagedAttention](https://arxiv.org/abs/2309.06180) · [SGLang / RadixAttention](https://arxiv.org/abs/2312.07104) · [Cascade Inference](https://flashinfer.ai/2024/02/02/cascade-inference.html) · [CacheGen](https://arxiv.org/abs/2310.07240) · [Mooncake](https://arxiv.org/abs/2407.00079) · [FlexGen 的分层卸载](https://proceedings.mlr.press/v202/sheng23a.html) · [TokenSimV3（2026，多节点与三级 KV）](https://arxiv.org/abs/2611.35704v1)

### 4.4　跨卡切分、通信与重叠

相同的 8 张卡可以组成一个 TP8 实例，也可以组成八个单卡副本。两种方式的权重副本数、通信量和可分配并发不同。

| 策略 | 工作量或时间变化 | 指标、条件与代价 |
| --- | --- | --- |
| 27. 张量并行（TP） | 理想均匀切分的算子每卡 $F/K$。环形 all-reduce 对 $n$ 字节张量，每 rank 发送约 $2(K-1)n/K$ 字节，按通信轮数另加启动时间。 | 大模型装卡、单请求 TPOT。用发送方向带宽与同口径字节。小消息、KV 头复制、低效率小 GEMM 会限制扩展。 |
| 28. 数据并行（DP） | $r$ 个副本的集群请求吞吐最多为 $\sum_j R_j$ 请求/s，$R_j$ 为第 $j$ 个副本单独运行时的请求容量，完整权重共占 $rW$ 字节，$W$ 是单副本权重。 | 到达率高时的 $G$。预算内 TP 与副本数一起选。分流可能打散请求批次和缓存局部性。 |
| 29. 流水线并行（PP） | $s$ 个等时 stage，各耗 $t$ 秒，$m$ 个独立微批完成用 $(s+m-1)t$ 秒，流水效率 $m/(s+m-1)$。 | 跨节点装卡、稳态吞吐。单微批的时延为 $st$。现实由最慢 stage、激活传送、气泡和 token 间依赖决定。 |
| 30. 专家并行（EP）与派发 | 每步向远端专家派发 $n_{\rm remote}$ 个 token–专家对，隐藏向量 $d$ 维，每元素 $b$ 字节。跨卡往返总有效载荷约 $2n_{\rm remote}db$。 | MoE 容量与 TPOT。实际瓶颈取最忙端口或链路。拓扑、元数据、同机聚合、回传 dtype 都可改变字节数。 |
| 31. 热专家复制与动态负载均衡 | 设备 $j$ 的专家积压为 $n_j$ 个分配，假设单个成本 $f$。尾部计算时间约 $\max_j(n_j f/P_{j,\rm eff})$。 | MoE 尾 TPOT、吞吐。复制热专家可降低最大负载，须付额外权重显存、迁移成本。应保持路由结果。 |
| 32. 上下文并行（CP） | $c$ 卡分历史时，理想每卡 KV 扫描 $\ell s/c$ 字节/序列。另计局部 attention 状态归并。分块 prefill 若传 KV，则将相应逐链路 $V/\beta$ 纳入。 | 很长上下文的 TTFT/TPOT、装卡。确认 KV 真正分片、位置与归约正确。短历史通常不足以摊薄通信。 |
| 33. 拓扑映射、集合通信算法与消息聚合 | 单链路模型 $T_{\rm comm}\simeq n_{\rm rounds}\alpha+V/\beta_{\rm eff}$。把 $k$ 条小消息合并减少启动，可能增加打包等待。 | TP/EP 的 TPOT、跨节点吞吐。按最大拥塞链路看字节。小消息与大消息未必选同一算法，双向带宽须与计数方向一致。 |
| 34. 计算与通信重叠（异步集合通信、双微批） | $T'\simeq t_c+t_v-\rho\min(t_c,t_v)$，$0\le\rho\le1$。$\rho=1$ 时保留较慢的一项。 | 跨卡 TTFT/TPOT。需可并行的依赖和独立资源。通信核也会抢 SM 或 HBM，$t_c,t_v$ 应在共跑环境校准。 |

资料来源　[Megatron Core 推理](https://docs.nvidia.com/megatron/mcore-inference-user-guide) · [DeepEP](https://github.com/deepseek-ai/DeepEP) · [vLLM 上下文并行](https://docs.vllm.ai/en/stable/serving/context_parallel_deployment/) · [Ring Attention](https://arxiv.org/abs/2310.01889) · [ProtoBridge（2026，互连协议与拥塞）](https://arxiv.org/abs/2611.30191)

### 4.5　投机生成与输出约束

分子取最终交付的 token 数，分母计入提议、验证、拒绝和采样的实际时间。在 EOS、输出长度上限或请求取消处截断产出。

| 策略 | 工作量或时间变化 | 指标、条件与代价 |
| --- | --- | --- |
| 35. 草稿模型 + 目标模型验证 | 草稿深度 $q$，条件接受率 $a_j$。忽略结束截断且含 bonus token 时，$m=1+\sum_{i=1}^q\prod_{j=1}^i a_j$。每请求吞吐约 $m/(T_{\rm draft}+T_{\rm verify}+T_{\rm other})$。 | 低批量 TPOT。要求正确的目标验证/拒绝采样以保持分布，比较同一基线的 $1/T_0$。草稿卡占用也计入预算。 |
| 36. 原生 MTP、多头或特征预测草稿 | 共享主干后将草稿时间换成 $T_{\rm heads}$ 或轻量特征模型耗时，同时实测新的 $a_j$ 和验证成本。 | 支持相应头的模型可降低 TPOT。独立预测的多头仍需验证。贪心匹配与随机采样分别检查，直接输出草稿会改变语义。 |
| 37. n-gram、prompt lookup 或后缀提议 | 用 $T_{\rm lookup}$ 替代模型草稿开销。以命中、未命中两类轮次分别累计 $\sum O/\sum T$。 | 代码、复制类等有重复片段的 TPOT。查找可很便宜，但有匹配不保证目标模型接受。索引占内存，未命中有探测开销。 |
| 38. 树形验证 | 一轮评估 $n_{\rm nodes}$ 个候选节点，交付约 $1+\mathbb E[d_{\rm chosen}]$ 个 token。$d_{\rm chosen}$ 是接受路径深度，分母用实测树验证时长。 | 好草稿且有剩余算力时的 TPOT。兄弟节点共享祖先，不能当成各自已提交。树形 mask、KV 空间、采样规则及 EOS 均要匹配。 |
| 39. 动态草稿深度与选择性投机 | 按状态 $x$ 在 $q=0,1,\ldots$ 中选择，使 $\mathbb E[O_q\mid x]/\mathbb E[T_q\mid x]$ 较高的深度。变化的 batch 和上下文都进入 $x$。 | 交互 TPOT、混合负载的吞吐。用留出流量估计接受率、误选惩罚和总墙钟。大批下多验证一个节点可能比单步更贵。 |
| 40. 约束解码、语法编译与掩码缓存 | 重复使用某语法 $n$ 次时，每请求平均成本约 $T_{\rm compile}/n+\sum_j(T_{{\rm mask},j}+T_{{\rm sample},j})$。可重叠部分按关键路径扣除。 | 必须返回结构化输出时的 TTFT/TPOT。固定语法、词表与约束语义。缓存键、掩码传输和语法状态推进仍有成本。 |

资料来源　[Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html) · [Medusa](https://arxiv.org/abs/2401.10774) · [EAGLE-3](https://arxiv.org/abs/2503.01840) · [TensorRT-LLM 投机实现](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/speculative-decoding.md) · [XGrammar](https://arxiv.org/abs/2411.15100)

### 4.6　在线组批、路由与分池

在线系统同时记录 GPU 步时和客户端延迟。将执行时间缩短的收益计入服务指标时，还需计入请求的排队与输出返回时间。

| 策略 | 工作量或时间变化 | 指标、条件与代价 |
| --- | --- | --- |
| 41. 连续批处理与逐轮补位 | 普通解码在第 $j$ 步有 $B_j$ 个活跃序列、各提交一枚 token 时，窗口吞吐为 $\sum_jB_j/\sum_jT_j$。 | 输出吞吐与 $G$。在步边界加入/移除请求可填补空槽。必须把 prefill 工作和等待纳入窗口，核实 TTFT。 |
| 42. 分块 prefill、混合 P/D 微批 | 把 $M$ 个输入 token 分成 $\lceil M/c\rceil$ 块。混合一步的计算量为 $F_P(h,c)+\sum_{i=1}^{B} f_D(\ell_i)$，$h$ 是已处理历史。产生首 token 需等待所有输入块及调度间隙。 | 解码抖动、SLO 内 $G$。块越小越易穿插，也可能增加启动、权重重读，延后长请求首 token。 |
| 43. 动态批量与等待窗口 | 主动攒批最多等 $w$ 秒，泊松到达时窗内平均新增 $\lambda w$ 条请求。比较 $O(B')/T(B')$ 与新增等待。 | 低批量、可容忍等待时的吞吐。实测 TTFT 尾部。超过内存或时延可行批量时应收紧窗口。 |
| 44. 长度分桶、短任务优先与公平调度 | 同批线性 padding 浪费为 $(B \ell_{\max}-\sum_i \ell_i) f$ FLOP，$f$ 为每位置 FLOP。请求完成时间为排队时间加执行时间。 | 变长请求的平均 E2E 或 $G$。已去 padding 时优势主要取决于形状、排队与批构成。输出长度估计误差会让长请求饥饿。 |
| 45. 准入、背压与截止时间 | 以预测 $T_{\rm queue}+T_{\rm service}$ 对比剩余截止时间。全部到达请求中同时满足质量与适用时延条件的比例（联合达标率）为 $J_{\rm SLO}/J_{\rm offered}$，$G=J_{\rm SLO}/T_{\rm wall}$。 | 过载时保护尾时延。拒绝或丢弃不计成功，同时报告拒绝率，防止通过少接单虚增成功率。 |
| 46. 前缀感知、负载感知路由 | 对可选副本 $i$ 估计 $\widehat{\rm TTFT}_i=Q_i+T_{{\rm restore},i}+T_{{\rm pre},i}+T_{{\rm first},i}$，选预期完成早的节点。这几项按互不重叠区段归属。 | 重复前缀流量的 TTFT、均衡时的 $G$。优先命中可能使热副本排长队，需更新队列、驻留位置与热度。 |
| 47. Prefill / Decode 分池（PD） | 对每请求传 $v$ 字节，池能力为 $\mu_P,\mu_D$ 请求/秒，稳态完成率上界 $\min(\mu_P,\mu_D,\beta_{\rm link}/v)$。 | 有较强 P/D 干扰时的 $G$。要求同总卡数重新切分，另加首 token 的排队与一次传输时延。$v=0$ 时移除链路约束。 |
| 48. 在线迁移与副本间重平衡 | 单请求迁移的净节时近似为 $Q_{\rm old}-Q_{\rm new}-(T_{\rm pause}+V_{\rm state}/\beta+T_{\rm resume})$，按暴露的搬运计。 | 热点或突发下的 TTFT/E2E。须预留状态空间、正确恢复 token/RNG/适配器，短请求往往来不及收回搬运开销。 |
| 49. 精确响应缓存与语义缓存 | 精确命中率 $p$ 时，平均时延约 $T_{\rm lookup}+pT_{\rm hit}+(1-p)T_{\rm miss}$，其中 hit/miss 为查找后的服务时间。 | 确定性重复查询的 E2E 与 $G$。需完整缓存键、权限隔离和时效。随机采样重复复用同一答案会改变独立性。语义近邻复用另列质量，披露命中 token 与新生成 token。 |
| 50. 输出流式刷新与前后端流水 | 每 $k$ 个输出 token 刷新一次，长度 $n$ 的响应约有 $\lceil n/k\rceil$ 次发送。固定逐 token 间隔 $\tau$ 时，组内最早 token 最多额外等 $(k-1)\tau$（定时器会改变此值）。 | 主机吞吐、客户端观察到的 TTFT/流畅度。单独处理首 token 可避免首包等待，记录帧中 token 数和客户端时钟。引擎内部 TPOT 可能不变。 |

资料来源　[Orca 的迭代级调度](https://www.usenix.org/system/files/osdi22-yu.pdf) · [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) · [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) · [SGLang](https://arxiv.org/abs/2312.07104) · [Mooncake](https://arxiv.org/abs/2407.00079)

**路由算例。**

假设同一请求在副本 A 命中前缀，可省 40 ms 的 prefill，但 A 比副本 B 多排队 60 ms。两边其余时间相同，且 A 的缓存已经在 HBM。按第 46 项，送 A 的首 token 将晚 $60-40=20$ ms。如果另需从主机取回状态，把第 22 项的暴露搬运时间也加到 A。在同一到达轨迹上记录队列、复用 token 数和客户端 TTFT，即可检验该项收益。

这 50 项涵盖常见文本自回归解码器的 GPU 推理路径。多模态编码器、扩散式语言模型、训练侧搜索、能耗/散热和硬件微架构各需单独的任务与计量模型。第 5 章按固定的 vLLM 版本列出对应参数与适用条件。对显存、流量、并行度与复用的组合改变，需重算一次共同关键路径。[优化耦合](../optimization/coupling.md) · [测量协议](../../docs/benchmark-protocol.md)

## 5　vLLM 配置与调优

### 5.1　本项目的设置与试验顺序

本章采用 vLLM v0.32.0，固定源码版本为 `5df63a7`。同一项理论优化往往需要多个参数共同实现。例如，前缀复用要同时满足输入前缀相同、KV 仍然驻留和请求被路由到可命中的实例。缓存开关负责启用这条执行路径。第 5.2 节按性能问题说明参数该怎样测，第 5.3 节收录该版本服务启动页的全部 316 项参数及其用途。[官方命令参考](https://docs.vllm.ai/en/v0.32.0/cli/serve/) · [版本源码](https://github.com/vllm-project/vllm/tree/5df63a7203cdb9328d824a27b682e77c7b9928be)

| 工程问题 | 设置与对照 | 决策所需证据 |
| --- | --- | --- |
| 八卡 H800 的整机优化空间 | 固定 Qwen3-8B 的 revision、精度及 2,048 入／512 出负载，先测同一套 8 卡的持续服务基线。另测纯 decode，记录实际并发。 | 整机输出 token/s、请求/s、TTFT、TPOT、实际批量及每卡资源。两个阶段分别核算，单卡成绩单独列出。 |
| 前缀复用与扩容的收益 | 同一到达序列分别测无复用、冷缓存、有复用且已预热。先固定 KV 字节预算，再改变容量。 | 实际复用 token 数、唯一驻留块、抢占、每轮 HBM 字节和 TTFT。分别判断少算 prefill、少存状态和少读共享 KV 的贡献。 |
| 投机解码的适用负载 | 同一草稿、相同采样与答案质量，分低、高并发扫描草稿深度。 | 记录每轮最终提交的 token 数、起草至验证完成的整轮耗时、额外显存。用提交总量除以墙钟时间。 |
| 运行并发与排队 | 固定组网与卡数，依次扫描每轮 token 预算和 RUNNING 请求数。长短输入按原始到达次序混合回放。 | 同报排队、首 token、生成间隔、503、超时和达标请求率。将拒绝或超时计入提交总数。 |
| H20 部署的同条件对照 | 先补齐具体 checkpoint、卡型、精度、TP/EP 布局和到达流量。单列改精度或加草稿的候选方案。 | 核对专家常驻权重、每批触及的专家、最慢 rank、跨卡字节与任务质量。关键输入缺失时，保留条件估计。 |

对照时保存实际生效的启动配置和预热后负载，记录冷启动成本、等量硬件预算与任务质量。客户端的采样参数、生成停止条件和模板渲染后的实际 token 数也要一致。诸如 `--max-num-batched-tokens` 和 `--max-num-seqs` 的生效默认值会在初始化阶段推导，迁移部署时应重新核实。[配置解析源码](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/engine/arg_utils.py)

### 5.2　八类设置及其验证方法

下列 61 组对照涉及 100 个服务启动主参数，并列出常用投机子字段。同一模型、到达率及质量约束下，先比较表中直接受影响的量，再核对最终达标吞吐。一个开关若同时改变了内核、显存和调度，需要通过时间线或分项观测识别实际原因。

#### 模型、精度与输出

同一模型名称可以对应不同 revision、分词器和权重格式。先建立比较基线，记录真实输入、输出长度以及质量要求。

| 参数或子字段 | 作用机制 | 适用条件与验证 |
| --- | --- | --- |
| `--model`、`--revision`、`--tokenizer-revision` | 锁定权重和分词器版本 | 将解析出的 revision、词表和输入 token ID 存一份。相同文字可能分出不同长度。 |
| `--dtype` | 改浮点计算与部分张量表示。具体受模型与后端支持约束 | 对照实际 kernel dtype、显存、prefill 吞吐和质量。权重、KV、通信的字节数需分别确认。 |
| `--quantization`、`--quantization-config` | 选择权重表示、内核和逐层配置 | 带宽紧时减少权重流量可能获益，小矩阵反量化可能抵消节省。记录 checkpoint 格式、层豁免、解码延迟及同一质量集。 |
| `--max-model-len` | 限制一次请求能占的总上下文，覆盖输入和输出 | 过小会拒绝长请求。检查拒绝率、真实长度分布及可用 KV 容量。它与单轮调度预算有不同单位口径。 |
| `--generation-config`、`--override-generation-config` | 定义服务默认采样与生成设置 | 模型默认配置可能改变停词或生成长度。冻结每请求采样参数，检查输出长度分布和结束原因。 |
| `--chat-template`、`--default-chat-template-kwargs` | 渲染工具、系统提示及消息格式 | 模板会改变 prefill 工作量和可复用前缀。比较渲染后的 token ID 与相同任务质量。 |
| `--max-logprobs`、`--logprobs-mode` | 控制可返回的概率数及其语义 | 客户端实际请求 logprobs 时才有对应的额外输出。独立测采样核用时、响应字节和端到端吞吐。 |

#### KV 容量、复用与跨层搬运

标准全注意力的 KV 随上下文增长。共享前缀按唯一物理块计容量，滑动窗口和 Mamba 层则按各自状态计量。增加显存预算能否改善吞吐，取决于原有容量是否限制了并发或触发重算。

| 参数或子字段 | 作用机制 | 适用条件与验证 |
| --- | --- | --- |
| `--gpu-memory-utilization` | 给该实例的模型执行器设显存预算比例，影响可用于 KV 的余量 | 同卡其他进程占用会压缩余量。测峰值显存、初始化日志的可用 KV token 数和抢占次数。 |
| `--kv-cache-memory-bytes` | 显式指定每 GPU 的 KV 字节预算。设置后优先于上一项的自动 KV 预算 | 跨实验对齐容量时优先记录这个字节数。预留激活与图捕获空间，检查峰值和 OOM。 |
| `--kv-cache-dtype`、`--kv-cache-dtype-skip-layers` | 改 KV 每元素字节数，可令指定层保留较高精度 | BF16 到 FP8 使适用层 KV 载荷约减半。固定批次测单步流量，再扫并发测容量收益。单独检验长上下文质量。 |
| `--block-size` | 改物理 KV 块粒度，影响尾块浪费和块表开销 | 小块可省碎片，支持值依后端。用真实长短分布统计已分配块、有效 token 与步时。 |
| `--enable-prefix-caching` | 对相同且仍驻留的前缀复用已算 KV | 冷启动、命中、缓存逐出三个场景单测。取命中 token / 查询 token，并核对 TTFT 和 prefill 实际工作量。 |
| `--prefix-match-unit`、`--prefix-cache-retention-interval` | 前者改匹配粒度，后者改滑动窗口或 Mamba 检查点密度 | 匹配单位需符合各组块长约束。分离测命中长度、检查点显存、命中后重算 token。长前缀并不保证命中点有可恢复状态。 |
| `--kv-offloading-size`、`--kv-offloading-backend` | 增加 CPU 侧 KV 缓冲。TP>1 时大小为 TP 组总量，单位 GiB | 先比较被逐出后会再次使用的比例，再看恢复时间和互连字节。更多容量有时会转化为更多搬运。 |
| `--disable-cascade-attn` | 关闭可用的级联注意力路径 | 让相同长前缀请求同批解码，单独比较内核、HBM 流量与步时。普通前缀计算命中和批内公共 KV 读取是两种收益。 |
| `--cpu-offload-gb`、`--offload-backend` | 将部分**权重**卸到 CPU，后端决定按需访问或分组预取等机制 | 适用于模型放不下或显存另有用途。测 主机到设备字节、每轮时间与空出的 KV 容量，和 KV 卸载分别核算。 |

#### 调度、并发与排队

客户端已经提交、调度器已准入、GPU 当前正在执行的序列数可以相差很大。长输入还可以跨多轮处理。区分这三个计数，才能判断增加的延迟来自队列还是执行。

| 参数或子字段 | 作用机制 | 适用条件与验证 |
| --- | --- | --- |
| `--max-num-batched-tokens` | 限制一轮处理的 token 数，给 prefill 块和 decode 分配总预算 | 小预算常缩短旧请求的 ITL，大预算常缩短新长输入的 TTFT。扫三档，联合看吞吐、TTFT、ITL。 |
| `--max-num-scheduled-tokens` | 限制调度器一轮可发出的 token 数，可低于执行预算，为投机等留余量 | 对比调度 token、实际执行 token、实际提交输出三种计数。低了可能出现空余容量。 |
| `--max-num-seqs`、`--max-num-active-seqs` | 前者影响每轮序列和 runner 形状容量，后者单设 RUNNING 准入限额且不能超过前者 | 固定前者只扫后者，可分辨批次变小和图捕获容量改变。记录实际批次、排队与 TPOT。 |
| `--enable-chunked-prefill` | 将长输入切到多轮，与 decode 混排 | 可以处理长于单轮预算的输入。观察长输入抵达前后的 token 停顿及 TTFT，按长短请求分别统计。 |
| `--long-prefill-token-threshold`、`--long-prefill-token-threshold-adaptive` | 限制有竞争时的长输入分块。自适应项根据等待和运行请求数调节下限 | 单一长请求不能代表混合负载。扫不同长短比例，记录每次获分配的 token 和队首等待。 |
| `--scheduler-reserve-full-isl`、`--watermark` | 前者准入前检查完整输入的空间，后者给运行中请求留空闲 KV 块 | 能降低反复抢占，代价是少准入或多排队。用相同到达序列看抢占、TTFT 尾部与达标请求数。 |
| `--async-scheduling` | 让部分 CPU 调度与 GPU 执行重叠 | 当时间线上有可遮蔽的 host 间隙才可能获益。保持相同形状比较 GPU 空闲间隔、调度耗时和端到端表现。 |
| `--max-num-queued-reqs`、`--max-num-queued-tokens` | 限制 API 进程看到的在途请求或 prefill 积压。过限会返回 503 | 单看成功请求的 P99 会漏掉被拒请求。固定到达率，同时报告 503、完成比例和 goodput。 |
| `--scheduling-policy` | 选择 FCFS 或按优先级调度 | 提高高优请求体验可能让低优请求等待更久。按优先级分别查看 TTFT 尾部和完成率。 |
| `--stream-interval` | 缓冲若干生成 token 再流式发送，降低前端发送频率 | 可降低 host 开销，也会改变用户看见的停顿。配对记录引擎步时、客户端数据块间隔与输出 token/s。 |

#### 并行、通信与分池

在同一张拓扑图上标出物理 GPU、各并行组及通信链路。P/D 分池时还要标出 KV 的发送端、接收端与可用于传输的带宽。

| 参数或子字段 | 作用机制 | 适用条件与验证 |
| --- | --- | --- |
| `--tensor-parallel-size` | 对单模型实例的张量运算分片，影响权重、KV 的 rank 布局与 collective | 同卡数比较诸如四个 TP2 副本与一个 TP8 实例。记录单请求延迟、整组吞吐、KV 副本与通信耗时。 |
| `--pipeline-parallel-size` | 按层划分流水线阶段 | 可缓解每卡权重容量或跨节点通信压力。低并发时气泡明显。记录各阶段忙闲、首包与稳态吞吐。 |
| `--data-parallel-size`、`--data-parallel-size-local` | 改 DP 组数与本节点分布。MoE 会结合 TP、PCP、DP 决定专家分片 | 必须记录路由策略与总卡数。逐副本检查请求/秒、复用命中与最忙 rank。独立稠密实例也可作同卡数基线。 |
| `--decode-context-parallel-size`、`--dcp-comm-backend` | 分摊 decode KV。无 PCP 时复用 TP ranks，需额外通信 | 当 TP 超过可分 KV 头数时，主要机会来自减少副本。比较各卡 KV 字节、通信负载和长上下文步时。 |
| `--prefill-context-parallel-size` | 对长输入做上下文并行 | 需要支持该模型/布局，增加跨卡数据交换。按长度分桶测 TTFT，检查短输入退化以及固定卡数下的副本数量。 |
| `--enable-expert-parallel`、`--all2all-backend` | 将 MoE 层改为专家分片并选择分发/回收路径 | 用偏斜与均匀路由分别回放，测 dispatch、expert、combine 三段，另外看最慢 rank。 |
| `--enable-eplb`、`--eplb-config` | 调整专家均衡。可能涉及专家副本、统计与重排 | 有持续热门专家时更有价值。记录每个 rank 的 token 数、重排成本和高分位步时。 |
| `--enable-dbo`、`--dbo-decode-token-threshold`、`--dbo-prefill-token-threshold` | 在满足阈值的批次中用两个微批重叠计算与通信 | DBO 作用于一次执行中的微批，P/D 分池作用于部署资源。看通信被遮蔽的时段、拆分后的矩阵大小及总轮时。 |
| `--disable-custom-all-reduce` | 让 TP collective 切换实现路径。可用于判断自定义核收益 | 在相同拓扑和真实消息大小下比较耗时。同时测不同批次，避免小消息结果支配总排序。 |
| `--kv-transfer-config` | 为分布式 KV 传输选择 connector、角色等设置，是 P/D 分池的重要入口 | 还要配置相容的发送/接收两侧和网络。核对实际传输字节、重叠、两池负载，在固定总卡数下比较 goodput。 |

#### 投机解码

若普通一步耗时为 $t_0$、投机一轮耗时为 $t_r$、每轮平均提交 $m$ 个输出，则相同并发下的 decode 加速近似为 $m t_0/t_r$。实际比较还要考虑草稿占用的额外显存，以及随之变化的可服务并发。

| 参数或子字段 | 作用机制 | 适用条件与验证 |
| --- | --- | --- |
| `--spec-method` 或 `--speculative-config.method` | 选择投机方法，如 n-gram、草稿模型或受支持的多 token 预测 | 先验证目标模型、草稿及后端能组成可运行配置。固定任务和采样，分别回放重复文本、代码、自由生成。 |
| `--spec-model` 或 `--speculative-config.model` | 指定草稿权重、EAGLE 头等 | 更强草稿可能提高接受率，也会增加权重、起草时间与显存。测草稿耗时、验证耗时和最大可服务并发。 |
| `--spec-tokens` 或 `--speculative-config.num_speculative_tokens` | 每轮提议的深度，改变可验证位置和临时 KV | 用同一负载扫深度，在轮时增加前后对比每轮实际提交数。临近 EOS 的最后一轮单列。 |
| `--speculative-config.draft_tensor_parallel_size` | 改草稿网络的 TP 布局 | 需满足方法和实现约束。不同布局改变通信与权重占用。验证草稿/目标关键路径和每卡峰值。 |
| `--speculative-config.prompt_lookup_min`、`prompt_lookup_max` | 控制 n-gram 方案匹配的窗口范围 | 输入内重复度较高时可能获得低成本候选。按负载类型报告有提议的轮次比例、接受长度和 CPU 成本。 |
| `--speculative-config.num_speculative_tokens_per_batch_size` | 允许按批量选择不同草稿深度 | 高并发与低并发最优深度可能不同。用未参与选档的到达轨迹检查跨档边界、goodput 和 TPOT。 |
| `--per-request-spec-decode-metrics` | 按请求返回摘要或细粒度接受统计，适用单序列请求 | 验证低接受率来自哪类提示词或第几个草稿位置。详细模式带来额外输出，另做关闭采集的性能对照。 |

以 n-gram 方法为例，下列启动参数把草稿深度设为 3，匹配范围设为 2 至 4 个 token。实测接受长度和整轮耗时决定能否受益。

```bash
vllm serve "$MODEL" --speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":4}'
```

#### 编译、图捕获与计算内核

小批 decode 常由多个短 kernel 组成。图重放能减少 launch 间隙，图捕获也会占用部分 KV 可用显存。对照时分别计初次启动、预热和稳态成本。

| 参数或子字段 | 作用机制 | 适用条件与验证 |
| --- | --- | --- |
| `--enforce-eager` | 强制 eager 路径，提供关闭图等机制的诊断对照 | 同样的批次、序列长度、精度分别测。该开关可能同时改变多条执行路径。通过时间线拆解 launch 和 kernel 时间。 |
| `--compilation-config` | 配置编译模式、后端、形状和优化 pass，例如 `mode`、`backend`、`cudagraph_mode` | 每轮改一个字段，保留完整解析配置。观察启动时间、首次命中、回退、数值一致性与稳态速度。 |
| `--cudagraph-capture-sizes`、`--max-cudagraph-capture-size` | 指定捕获的形状集合或上限 | 过宽会延长启动、挤占 KV。过窄会使常见形状得不到覆盖。用真实批次直方图选形状，比较图内/图外耗时和可用 KV。 |
| `--optimization-level`、`--performance-mode` | 前者改变编译优化组合，后者体现交互、均衡、吞吐的运行倾向 | 两者均可能同时改动多项策略。保留自动推导结果，在低并发与饱和区分别比较首 token、TPOT、吞吐。 |
| `--attention-backend`、`--attention-config` | 改 attention 内核及其配置。影响 KV 布局、支持的 dtype 和可用形状 | 在 prefill/decode、短/长上下文各取代表 shape，记录最终选中后端、正确性与 HBM 字节。 |
| `--linear-backend`、`--moe-backend` | 选择线性矩阵乘或专家计算实现 | 硬件、量化格式、路由负载共同限制可选集合。测真实 shape 分布的加权用时，再看端到端变化。 |
| `--enable-flashinfer-autotune` | 在预热期为支持的 FlashInfer kernel 选择实现 | 把增加的初始化时间和稳态节省分开。用典型服务寿命估算能否收回预热成本。 |

#### API 前端、模型加载与特殊负载

客户端看到的首 token 时延包含分词、模板渲染、可能的多模态预处理和队列时间。对这些设置的判断需要同时保留客户端与引擎阶段计时。

| 参数或子字段 | 作用机制 | 适用条件与验证 |
| --- | --- | --- |
| `--api-server-count`、`--renderer-num-workers` | 调整 API 进程和在线渲染/分词的线程池 | CPU 饱和时可能减轻排队。增加进程也会重复部分缓存、争用 CPU。分别检查 tokenization、CPU、RSS 与 GPU 空闲间隔。 |
| `--enable-prompt-tokens-details`、`--enable-per-request-metrics` | 在响应中返回 prompt 细分或每请求耗时 | 利于核对客户端看到的缓存与服务端阶段。对输出字节和总体速度做有/无观测的对照。 |
| `--tool-call-parser`、`--tool-strict-level`、`--structured-outputs-config` | 分别涉及工具结果解析、严格程度、结构化输出后端 | 用同一工具 schema、有效调用率、参数正确率比较。额外工作有时来自 token 生成约束，有时来自后处理。 |
| `--lora-modules`、`--enable-lora`、`--max-loras`、`--max-lora-rank` | 注册适配器并决定批内适配器种类和秩的容量 | 冻结真实适配器流量、租户分布与质量需求。测适配器换入、批次形状、额外显存及耗时。 |
| `--limit-mm-per-prompt`、`--mm-processor-cache-gb`、`--mm-encoder-tp-mode` | 控制模态输入数量、CPU 预处理复用以及编码器的权重分片/数据分片 | 固定图像像素、视频帧、处理器和请求比例。观察多份 CPU 缓存内存、编码器 GPU 时间、TTFT 与文本阶段的变化。 |
| `--load-format`、`--safetensors-load-strategy` | 控制权重如何从磁盘或网络文件系统读入，以及 CPU 内存的使用 | 冷启动 SLO 关心加载总时长和 RSS。稳态基准在同样预热以后计时。重复启动时标明页缓存冷热。 |

#### 性能观测与对照验证

追踪用于定位原因。对外报告的稳态结果，应来自与基准相同观测强度的另一轮运行。

| 参数或子字段 | 作用机制 | 适用条件与验证 |
| --- | --- | --- |
| `--kv-cache-metrics`、`--kv-cache-metrics-sample` | 抽样看块寿命、空闲时间与复用间隔 | 保持统计开启，记清采样率。块驻留统计与前缀 token 命中是不同量。 |
| `--cudagraph-metrics`、`--jit-monitor-mode` | 了解图使用和预热后仍出现的 JIT | 同时记录请求形状和时间戳。偶发编译会抬高尾延迟，而稳定后均值变化可能很小。 |
| `--enable-mfu-metrics`、`--enable-layerwise-nvtx-tracing` | 给 FLOPs 利用率和逐层时间线提供线索 | 低 MFU 也可来自带宽、通信或小批次。结合 DRAM 字节、collective 及主机间隙判断。 |
| `--collect-detailed-traces`、`--otlp-traces-endpoint`、`--profiler-config` | 追踪阶段、关键路径与内核，检查实际机制 | 在短代表窗口采样，另做相同负载、关闭重型追踪的性能运行。 |
| `--enable-log-requests`、`--enable-log-outputs`、`--max-log-len` | 记录输入输出路径上的日志工作 | 当高并发或输出很长时，字符串转换和 IO 可能出现在关键路径。保留相同采样比例，对比主机 CPU 与吞吐。 |

### 5.3　服务启动参数完整索引

本节按 vLLM v0.32.0 官方服务启动页的 18 个分组排列。每个条目列出一个主参数及其可用别名和反向开关。合计 **316 个条目、428 种独立拼写**。例如，同一条目的 `--enable-expert-parallel`、`--no-enable-expert-parallel` 和 `-ep` 共同控制一个设置。搜索时可直接使用完整英文主名。

位置参数 `[model_tag]` 和帮助选项沿用命令行通用语法。JSON 配置中的字段归入对应父参数，扩展 connector 也可有自有字段；请求体中的 `temperature`、`max_tokens` 和 `stop` 等属于按请求生效的设置。现场可用 `vllm serve --help=all` 或 `vllm serve --help=SchedulerConfig` 核对已安装版本。[官方参数参考](https://docs.vllm.ai/en/v0.32.0/cli/serve/) · [官方清单生成规则](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/docs/mkdocs/gen_files/generate_argparse.py)

#### 启动方式（Arguments，12 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--headless` | 启动只运行引擎的节点 |
| `--api-server-count` `-asc` | 设置 API 服务进程数 |
| `--config` | 从 YAML 导入启动设置 |
| `--grpc` | 切换为 Python gRPC 服务入口 |
| `--disable-log-stats` | 关闭统计日志 |
| `--aggregate-engine-logging` | 合并多个引擎的统计日志 |
| `--fail-on-environ-validation` `--no-fail-on-environ-validation` | 决定环境校验失败时是否报错 |
| `--shutdown-timeout` | 限制停机等待时间 |
| `--gdn-prefill-backend` | 选择 Gated DeltaNet 的 prefill 后端 |
| `--kda-prefill-backend` | 选择 KDA 的 prefill 后端 |
| `--kda-decode-backend` | 选择 KDA 的 decode 后端 |
| `--enable-log-requests` `--no-enable-log-requests` | 记录请求信息 |

#### 服务前端（Frontend，61 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--lora-modules` | 注册可服务的 LoRA 适配器 |
| `--chat-template` | 选择消息到提示词的模板 |
| `--chat-template-content-format` | 选择传给模板的消息内容格式 |
| `--trust-request-chat-template` `--no-trust-request-chat-template` | 允许请求指定聊天模板 |
| `--trust-request-mm-kwargs` `--no-trust-request-mm-kwargs` | 允许请求指定多模态处理参数 |
| `--default-chat-template-kwargs` | 设置模板默认参数 |
| `--response-role` | 设置生成消息的角色 |
| `--return-tokens-as-token-ids` `--no-return-tokens-as-token-ids` | 用 token ID 表示无法直接返回的 token 文本 |
| `--enable-auto-tool-choice` `--no-enable-auto-tool-choice` | 允许模型自动选择工具 |
| `--exclude-tools-when-tool-choice-none` `--no-exclude-tools-when-tool-choice-none` | 工具选择为 none 时省去工具定义 |
| `--tool-call-parser` | 指定工具调用解析器 |
| `--tool-parser-plugin` | 加载自定义工具解析器 |
| `--tool-strict-level` | 约束工具调用封装或参数结构 |
| `--tool-server` | 指定工具服务端点 |
| `--max-log-len` | 限制日志显示的输入长度 |
| `--enable-prompt-tokens-details` `--no-enable-prompt-tokens-details` | 在响应中报告 prompt token 细分 |
| `--enable-per-request-metrics` `--no-enable-per-request-metrics` | 在响应中报告请求耗时 |
| `--enable-server-load-tracking` `--no-enable-server-load-tracking` | 跟踪服务器负载 |
| `--enable-force-include-usage` `--no-enable-force-include-usage` | 强制响应包含用量统计 |
| `--sse-keep-alive-interval` | 设置 SSE 保活间隔 |
| `--enable-tokenizer-info-endpoint` `--no-enable-tokenizer-info-endpoint` | 提供分词器信息接口 |
| `--enable-log-outputs` `--no-enable-log-outputs` | 记录模型输出 |
| `--enable-log-deltas` `--no-enable-log-deltas` | 记录流式增量输出 |
| `--cohere-is-reasoning-model` `--no-cohere-is-reasoning-model` | 设置 Cohere 接口的推理模型标记 |
| `--cohere-format` | 选择 Cohere 消息格式 |
| `--anthropic-disabled-thinking-effort` | 映射 Anthropic 接口关闭思考时的推理强度 |
| `--log-error-stack` `--no-log-error-stack` | 输出错误堆栈 |
| `--tokens-only` `--no-tokens-only` | 启用仅 token 的前端路径 |
| `--enable-scale-out` `--no-enable-scale-out` | 注册分离渲染和推理端点 |
| `--fingerprint-mode` | 选择服务指纹模式 |
| `--fingerprint-value` | 指定固定服务指纹 |
| `--host` | 绑定监听地址 |
| `--port` | 设置服务端口 |
| `--grpc-port` | 设置 Rust 前端的 gRPC 端口 |
| `--data-parallel-supervisor-port` | 设置 DP 监督服务端口 |
| `--dp-supervisor-probe-interval-s` | 设置 DP 健康探测间隔 |
| `--dp-supervisor-probe-timeout-s` | 设置单次 DP 健康探测超时 |
| `--dp-supervisor-probe-failure-threshold` | 设置 DP 连续失败判定阈值 |
| `--uds` | 绑定 Unix 域套接字 |
| `--uvicorn-log-level` | 设置 HTTP 服务器日志级别 |
| `--disable-uvicorn-access-log` `--no-disable-uvicorn-access-log` | 关闭 HTTP 访问日志 |
| `--disable-access-log-for-endpoints` | 排除指定端点的访问日志 |
| `--allow-credentials` `--no-allow-credentials` | 配置跨域凭据 |
| `--allowed-origins` | 配置允许的跨域来源 |
| `--allowed-methods` | 配置允许的 HTTP 方法 |
| `--allowed-headers` | 配置允许的请求头 |
| `--api-key` | 设置 API 认证密钥 |
| `--ssl-keyfile` | 设置 TLS 私钥文件 |
| `--ssl-certfile` | 设置 TLS 证书链 |
| `--ssl-ca-certs` | 设置 TLS CA 证书 |
| `--enable-ssl-refresh` `--no-enable-ssl-refresh` | 允许 TLS 证书刷新 |
| `--ssl-cert-reqs` | 设置客户端证书校验方式 |
| `--ssl-ciphers` | 设置 TLS 密码套件 |
| `--root-path` | 设置反向代理路径前缀 |
| `--middleware` | 加载 ASGI 中间件 |
| `--enable-request-id-headers` `--no-enable-request-id-headers` | 返回请求标识头 |
| `--disable-fastapi-docs` `--no-disable-fastapi-docs` | 关闭在线 API 文档 |
| `--h11-max-incomplete-event-size` | 限制 h11 未完成事件大小 |
| `--h11-max-header-count` | 限制 HTTP 请求头数量 |
| `--enable-offline-docs` `--no-enable-offline-docs` | 提供本地静态 API 文档 |
| `--enable-flash-late-interaction` `--no-enable-flash-late-interaction` | 在服务前端加速 late-interaction 评分 |

#### 模型与计算类型（ModelConfig，46 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--model` | 指定目标模型 |
| `--runner` | 选择生成或池化等运行器 |
| `--convert` | 选择模型转换方式 |
| `--tokenizer` | 指定分词器 |
| `--tokenizer-mode` | 选择分词器实现 |
| `--trust-remote-code` `--no-trust-remote-code` | 允许加载模型仓库自定义代码 |
| `--dtype` | 选择模型计算类型 |
| `--seed` | 固定随机种子 |
| `--hf-config-path` | 覆盖模型配置路径 |
| `--allowed-local-media-path` | 限定可读取的本地媒体目录 |
| `--allowed-media-domains` | 限定可获取媒体的域名 |
| `--revision` | 固定目标模型 revision |
| `--code-revision` | 固定自定义代码 revision |
| `--tokenizer-revision` | 固定分词器 revision |
| `--max-model-len` | 限制单请求上下文长度 |
| `--quantization` `-q` | 指定权重量化方法 |
| `--quantization-config` | 配置量化细节 |
| `--allow-deprecated-quantization` `--no-allow-deprecated-quantization` | 允许已弃用的量化方法 |
| `--enforce-eager` `--no-enforce-eager` | 强制 eager 执行 |
| `--enable-return-routed-experts` `--no-enable-return-routed-experts` | 启用返回 MoE 路由专家标识 |
| `--return-sampling-mask` `--no-return-sampling-mask` | 启用返回采样掩码 |
| `--max-logprobs` | 设置可返回的 logprob 数上限 |
| `--logprobs-mode` | 选择 logprobs 返回语义 |
| `--use-fp64-gumbel` `--no-use-fp64-gumbel` | 提高 Gumbel 采样噪声精度 |
| `--enable-trace-replay` `--no-enable-trace-replay` | 启用请求执行轨迹回放 |
| `--disable-sliding-window` `--no-disable-sliding-window` | 禁用模型滑动窗口 |
| `--disable-cascade-attn` `--no-disable-cascade-attn` | 禁用级联注意力优化 |
| `--skip-tokenizer-init` `--no-skip-tokenizer-init` | 跳过服务端分词器初始化 |
| `--enable-prompt-embeds` `--no-enable-prompt-embeds` | 允许传入 prompt embedding |
| `--served-model-name` | 设置 API 对外模型名 |
| `--config-format` | 选择配置文件解析格式 |
| `--hf-token` | 传入 Hugging Face 访问授权 |
| `--hf-overrides` | 覆盖 Hugging Face 模型配置字段 |
| `--model-class-overrides` | 覆盖模型类映射 |
| `--pooler-config` | 配置池化模型行为 |
| `--generation-config` | 选择生成参数配置来源 |
| `--override-generation-config` | 覆盖默认生成配置 |
| `--enable-sleep-mode` `--no-enable-sleep-mode` | 启用模型休眠 |
| `--sleep-mode-offload-cudagraph` `--no-sleep-mode-offload-cudagraph` | 休眠时卸载 CUDA 图相关内存 |
| `--sleep-preserve-parameter-names` | 指定休眠时保留的参数名 |
| `--enable-cumem-allocator` `--no-enable-cumem-allocator` | 启用自定义 cuMem 分配器 |
| `--enable-nccl-comm-suspend` `--no-enable-nccl-comm-suspend` | 允许休眠时释放 NCCL 通信器内存 |
| `--model-impl` | 选择模型实现 |
| `--logits-processors` | 注册 logits 处理器 |
| `--io-processor-plugin` | 选择输入输出处理插件 |
| `--renderer-num-workers` | 配置在线前端的渲染与分词线程 |

#### 权重载入（LoadConfig，9 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--load-format` | 选择权重加载格式 |
| `--download-dir` | 设置权重下载目录 |
| `--safetensors-load-strategy` | 选择 safetensors 加载策略 |
| `--safetensors-prefetch-num-threads` | 配置权重预取线程数 |
| `--safetensors-prefetch-block-size` | 配置权重预取块大小 |
| `--model-loader-extra-config` | 传入加载器专用设置 |
| `--ignore-patterns` | 跳过匹配的权重文件 |
| `--use-tqdm-on-load` `--no-use-tqdm-on-load` | 显示加载进度 |
| `--pt-load-map-location` | 指定 PyTorch 权重加载位置 |

#### 注意力（AttentionConfig，1 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--attention-backend` | 选择注意力内核后端 |

#### Mamba 状态（MambaConfig，4 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--mamba-backend` | 选择 Mamba 计算后端 |
| `--mamba-ssu-algorithm` | 选择 Mamba 状态更新算法 |
| `--enable-mamba-cache-stochastic-rounding` `--no-enable-mamba-cache-stochastic-rounding` | 启用 Mamba 缓存随机舍入 |
| `--mamba-cache-philox-rounds` | 设置随机舍入所用 Philox 轮数 |

#### 结构化输出与推理解析（StructuredOutputsConfig，2 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--reasoning-parser` | 选择推理文本解析器 |
| `--reasoning-parser-plugin` | 加载外部推理解析插件 |

#### 并行与通信（ParallelConfig，53 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--distributed-executor-backend` | 选择分布式执行后端 |
| `--pipeline-parallel-size` `-pp` | 设置流水并行阶段数 |
| `--master-addr` | 设置分布式主节点地址 |
| `--master-port` | 设置分布式主端口 |
| `--nnodes` `-n` | 设置多节点部署节点数 |
| `--node-rank` `-r` | 指定本节点序号 |
| `--distributed-timeout-seconds` | 设置设备分布式操作超时 |
| `--cpu-distributed-timeout-seconds` | 设置 CPU 分布式操作超时 |
| `--numa-bind` `--no-numa-bind` | 绑定 GPU worker 的 NUMA 资源 |
| `--numa-bind-nodes` | 指定 NUMA 节点 |
| `--numa-bind-cpus` | 指定 NUMA CPU 核 |
| `--device-ids` | 映射本地设备到物理 GPU |
| `--tensor-parallel-size` `-tp` | 设置张量并行度 |
| `--decode-context-parallel-size` `-dcp` | 设置 decode 上下文 KV 分片度 |
| `--dcp-comm-backend` | 选择 DCP 的集合通信后端 |
| `--dcp-q-replicate` `--no-dcp-q-replicate` | 在 DCP 组内复制 MLA 查询投影 |
| `--dcp-kv-cache-interleave-size` | 设置旧式 DCP 缓存交错粒度 |
| `--cp-kv-cache-interleave-size` | 设置上下文并行 KV 的交错粒度 |
| `--prefill-context-parallel-size` `-pcp` | 设置 prefill 上下文并行度 |
| `--data-parallel-size` `-dp` | 设置数据并行组数 |
| `--data-parallel-rank` `-dpn` | 指定数据并行 rank |
| `--data-parallel-start-rank` `-dpr` | 指定本地数据并行起始 rank |
| `--data-parallel-size-local` `-dpl` | 设置本地 DP 组数 |
| `--data-parallel-address` `-dpa` | 设置 DP 协调地址 |
| `--data-parallel-rpc-port` `-dpp` | 设置 DP RPC 端口 |
| `--data-parallel-backend` `-dpb` | 选择 DP 后端 |
| `--data-parallel-hybrid-lb` `--no-data-parallel-hybrid-lb` `-dph` | 配置节点内与外部结合的 DP 均衡 |
| `--data-parallel-external-lb` `--no-data-parallel-external-lb` `-dpe` | 启用由外部进行 DP 路由 |
| `--data-parallel-multi-port-external-lb` `-dpm` | 对外部路由开放多个 DP 端口 |
| `--enable-hc-sp` `--no-enable-hc-sp` | 启用兼容模型的 HC 序列并行 |
| `--enable-expert-parallel` `--no-enable-expert-parallel` `-ep` | 对 MoE 层使用专家并行 |
| `--enable-batch-sharded-sampling` `--no-enable-batch-sharded-sampling` | 跨 TP rank 对批次分片采样 |
| `--enable-ep-weight-filter` `--no-enable-ep-weight-filter` | 加载时过滤非本 rank 专家权重 |
| `--all2all-backend` | 选择专家分发与回收通信后端 |
| `--enable-dbo` `--no-enable-dbo` | 启用双微批计算通信重叠 |
| `--enable-shm-tensor-arena` `--no-enable-shm-tensor-arena` | 广播大 CPU 张量时使用共享内存 |
| `--ubatch-size` | 设置微批大小 |
| `--enable-elastic-ep` `--no-enable-elastic-ep` | 启用弹性专家并行 |
| `--elastic-ep-max-dp-size` | 限制弹性 EP 的最大 DP 规模 |
| `--dbo-decode-token-threshold` | 设置纯 decode 批次的 DBO 门槛 |
| `--dp-sync-interval` | 设置 DP 完成状态同步间隔 |
| `--dbo-prefill-token-threshold` | 设置含 prefill 批次的 DBO 门槛 |
| `--disable-nccl-for-dp-synchronization` `--no-disable-nccl-for-dp-synchronization` | 改用非 NCCL 的 DP 同步 |
| `--enable-eplb` `--no-enable-eplb` | 启用专家并行负载均衡 |
| `--eplb-config` | 配置专家均衡策略 |
| `--expert-placement-strategy` | 选择专家在物理 rank 上的放置方式 |
| `--max-parallel-loading-workers` | 限制并行加载 worker 数 |
| `--ray-workers-use-nsight` `--no-ray-workers-use-nsight` | 启用 Ray worker 的 Nsight 分析 |
| `--disable-custom-all-reduce` `--no-disable-custom-all-reduce` | 关闭自定义 all-reduce |
| `--worker-cls` | 指定 worker 类 |
| `--worker-extension-cls` | 指定 worker 扩展类 |
| `--enable-fault-tolerance` `--no-enable-fault-tolerance` | 启用分布式容错 |
| `--fault-tolerance-config` | 配置容错机制 |

#### KV 与状态缓存（CacheConfig，21 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--block-size` | 指定 KV 缓存物理块大小 |
| `--gpu-memory-utilization` `--device-memory-utilization` | 设置实例的 GPU 显存预算比例 |
| `--kv-cache-memory-bytes` | 显式设置每 GPU 的 KV 字节预算 |
| `--kv-cache-dtype` | 指定 KV 存储精度 |
| `--num-gpu-blocks-override` | 覆盖测算出的 GPU 块数 |
| `--enable-prefix-caching` `--no-enable-prefix-caching` | 复用已计算的相同前缀 |
| `--prefix-caching-hash-algo` | 选择前缀哈希算法 |
| `--prefix-cache-retention-interval` | 调整混合层前缀检查点保留间隔 |
| `--kv-cache-dtype-skip-layers` | 指定豁免 KV 量化的层 |
| `--kv-sharing-fast-prefill` `--no-kv-sharing-fast-prefill` | 为支持的 KV 共享模型启用快速 prefill 元数据 |
| `--swa-bounded-replay` `--no-swa-bounded-replay` | 设置滑动窗口前缀的有界重放 |
| `--mamba-cache-dtype` | 指定 Mamba 缓存精度 |
| `--mamba-ssm-cache-dtype` | 单独指定 Mamba SSM 状态精度 |
| `--mamba-block-size` | 设置 Mamba 缓存块长度 |
| `--prefix-match-unit` | 设置前缀匹配 token 粒度 |
| `--mamba-cache-mode` | 设置 Mamba 状态缓存策略 |
| `--enable-mamba-shared-prefix-checkpoint` `--no-enable-mamba-shared-prefix-checkpoint` | 在拆分点保留 Mamba 共享前缀检查点 |
| `--replayssm-buffer-len` | 设置 ReplaySSM 输入缓冲长度 |
| `--use-replayssm` `--no-use-replayssm` | 启用 ReplaySSM 状态更新路径 |
| `--kv-offloading-size` | 指定 TP 组的 KV 卸载缓冲总量 |
| `--kv-offloading-backend` | 选择 KV 卸载后端 |

#### 权重卸载（OffloadConfig，7 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--offload-backend` | 选择权重卸载机制 |
| `--cpu-offload-gb` | 指定每 GPU 可卸载到 CPU 的权重量 |
| `--cpu-offload-params` | 限定 CPU 卸载的权重参数 |
| `--offload-group-size` | 设置分组预取的层组大小 |
| `--offload-num-in-group` | 设置每组卸载层数 |
| `--offload-prefetch-step` | 设置卸载预取的提前步数 |
| `--offload-params` | 指定分组卸载的参数 |

#### 多模态输入与编码（MultiModalConfig，24 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--language-model-only` `--no-language-model-only` | 将各模态输入上限设为零，仅接受文本 |
| `--limit-mm-per-prompt` | 限制每请求的不同模态输入 |
| `--enable-mm-embeds` `--no-enable-mm-embeds` | 允许输入预计算多模态 embedding |
| `--media-io-kwargs` | 设置媒体读取参数 |
| `--mm-processor-kwargs` | 设置多模态预处理参数 |
| `--mm-processor-cache-gb` | 设置单份多模态处理器缓存容量 |
| `--mm-processor-cache-type` | 选择多模态处理器缓存实现 |
| `--mm-hasher-algorithm` | 选择多模态缓存哈希算法 |
| `--mm-shm-cache-max-object-size-mb` | 限制单个共享内存缓存对象 |
| `--mm-encoder-only` `--no-mm-encoder-only` | 仅运行多模态编码器 |
| `--mm-encoder-tp-mode` | 选择编码器张量并行模式 |
| `--mm-encoder-attn-backend` | 选择编码器注意力后端 |
| `--mm-encoder-attn-dtype` | 选择编码器注意力计算类型 |
| `--mm-encoder-fp8-scale-path` | 加载编码器 FP8 缩放参数 |
| `--mm-encoder-fp8-scale-save-path` | 指定编码器 FP8 缩放参数输出文件 |
| `--mm-encoder-fp8-scale-save-margin` | 设置导出缩放参数的余量 |
| `--interleave-mm-strings` `--no-interleave-mm-strings` | 允许交错多模态字符串 |
| `--skip-mm-profiling` `--no-skip-mm-profiling` | 跳过多模态内存 profiling |
| `--video-pruning-rate` | 设置视频 token 剪除比例 |
| `--video-pruning-method` | 选择视频 token 剪除算法 |
| `--mm-tensor-ipc` | 选择多模态张量 IPC 方式 |
| `--mm-processor-device` | 选择多模态预处理设备 |
| `--mm-ipc-gpu-memory-gb` | 预留多模态设备间 IPC 的 GPU 空间 |
| `--mm-device-do-normalize` `--no-mm-device-do-normalize` | 设置 GPU 侧模态输入归一化 |

#### LoRA 适配器（LoRAConfig，13 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--enable-lora` `--no-enable-lora` | 启用 LoRA 适配器 |
| `--max-loras` | 限制一批中的适配器数 |
| `--max-lora-rank` | 限制适配器最大秩 |
| `--lora-dtype` | 指定 LoRA 数据类型 |
| `--enable-tower-connector-lora` `--no-enable-tower-connector-lora` | 启用视觉塔或连接器 LoRA |
| `--max-cpu-loras` | 限制可保存在 CPU 的适配器数 |
| `--fully-sharded-loras` `--no-fully-sharded-loras` | 对 LoRA 计算采用完全分片 |
| `--lora-target-modules` | 限定 LoRA 注入模块 |
| `--default-mm-loras` | 设置模态默认适配器 |
| `--specialize-active-lora` `--no-specialize-active-lora` | 针对在用适配器数特化执行 |
| `--enable-mixed-moe-lora-format` `--no-enable-mixed-moe-lora-format` | 允许混合 MoE LoRA 布局 |
| `--enable-moe-shared-loras` `--no-enable-moe-shared-loras` | 加载跨专家共享外侧 LoRA 因子的布局 |
| `--max-lora-cls-labels` | 限制 LoRA 分类标签数 |

#### 日志（LoggingConfig，3 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--logging-config` | 配置日志行为 |
| `--log-level` | 设置日志级别 |
| `--log-config-file` | 指定日志配置文件 |

#### 性能观测（ObservabilityConfig，13 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--show-hidden-metrics-for-version` | 显示特定版本隐藏的指标 |
| `--otlp-traces-endpoint` | 设置 OTLP 追踪接收地址 |
| `--collect-detailed-traces` | 采集细粒度执行追踪 |
| `--per-request-spec-decode-metrics` | 在响应中报告逐请求投机接受统计 |
| `--kv-cache-metrics` `--no-kv-cache-metrics` | 采集 KV 块生命周期指标 |
| `--kv-cache-metrics-sample` | 设置 KV 生命周期指标采样率 |
| `--custom-histogram-buckets` | 设置直方图分桶边界 |
| `--cudagraph-metrics` `--no-cudagraph-metrics` | 采集 CUDA Graph 运行指标 |
| `--enable-layerwise-nvtx-tracing` `--no-enable-layerwise-nvtx-tracing` | 生成逐层 NVTX 标记 |
| `--enable-mfu-metrics` `--no-enable-mfu-metrics` | 采集模型 FLOPs 利用率相关指标 |
| `--enable-logging-iteration-details` `--no-enable-logging-iteration-details` | 记录迭代级明细 |
| `--jit-monitor-mode` | 选择即时编译监测策略 |
| `--jit-monitor-verbose` `--no-jit-monitor-verbose` | 输出详细即时编译事件 |

#### 调度与准入（SchedulerConfig，18 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--max-num-batched-tokens` | 限制一个批次的 token 预算 |
| `--max-num-scheduled-tokens` | 限制调度器一轮发出的 token 数 |
| `--max-num-seqs` | 限制单轮序列数并影响 runner 预分配 |
| `--max-num-active-seqs` | 单独限制 RUNNING 请求数 |
| `--max-num-queued-reqs` | 限制在途请求数并拒绝超额准入 |
| `--max-num-queued-tokens` | 限制 prefill 中的请求总 prompt token |
| `--long-prefill-token-threshold` | 限制长 prefill 的分块粒度 |
| `--long-prefill-token-threshold-adaptive` `--no-long-prefill-token-threshold-adaptive` | 根据队列动态放宽长 prefill 阈值 |
| `--scheduling-policy` | 选择请求调度顺序 |
| `--enable-chunked-prefill` `--no-enable-chunked-prefill` | 允许长 prefill 分块混排 |
| `--disable-chunked-mm-input` `--no-disable-chunked-mm-input` | 禁止拆分单个多模态输入段 |
| `--scheduler-cls` | 替换调度器实现 |
| `--scheduler-reserve-full-isl` `--no-scheduler-reserve-full-isl` | 准入时检查整段输入的 KV 空间 |
| `--watermark` | 准入时预留一部分空闲 KV 块 |
| `--prefill-schedule-interval` | 调整 DP 各 rank 准入 prefill 的步间隔 |
| `--disable-hybrid-kv-cache-manager` `--no-disable-hybrid-kv-cache-manager` | 禁用混合模型按层类型分配 KV |
| `--async-scheduling` `--no-async-scheduling` | 允许异步调度 |
| `--stream-interval` | 设置流式发送的 token 间隔 |

#### 编译与图捕获（CompilationConfig，2 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--cudagraph-capture-sizes` | 指定 CUDA Graph 捕获的形状集合 |
| `--max-cudagraph-capture-size` | 限制 CUDA Graph 捕获的最大形状 |

#### 计算内核（KernelConfig，5 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--ir-op-priority` | 调整 IR 运算实现的优先顺序 |
| `--enable-flashinfer-autotune` `--no-enable-flashinfer-autotune` | 启用 FlashInfer 内核自调优 |
| `--moe-backend` | 选择 MoE 专家运算内核 |
| `--linear-backend` | 选择线性层内核 |
| `--sparse-indexer-topk-backend` | 选择稀疏注意力索引器 top-k 内核 |

#### 综合配置与子配置入口（VllmConfig，22 项）

| 参数（含别名及反向开关） | 用途 |
| --- | --- |
| `--speculative-config` `-sc` | 传入投机解码配置对象 |
| `--spec-method` | 指定投机方法 |
| `--spec-model` | 指定草稿模型或附加权重 |
| `--spec-tokens` | 指定一轮投机草稿长度 |
| `--watermark-config` | 配置生成文本水印 |
| `--diffusion-config` `-dc` | 配置扩散模型推理 |
| `--kv-transfer-config` | 配置 prefill/decode 等节点间 KV 传输 |
| `--kv-events-config` | 配置 KV 缓存事件发布 |
| `--ec-transfer-config` | 配置多模态编码缓存跨实例传输 |
| `--ec-manager-config` | 配置编码缓存管理器 |
| `--compilation-config` `-cc` | 配置编译和 CUDA Graph |
| `--attention-config` `-ac` | 配置注意力实现细节 |
| `--engram-config` | 配置 Engram 模块 |
| `--reasoning-config` | 配置推理输出行为 |
| `--kernel-config` | 配置内核后端选择 |
| `--additional-config` | 传入扩展或平台专用配置 |
| `--structured-outputs-config` | 配置结构化输出 |
| `--aux-output-config` | 配置附加调试输出 |
| `--profiler-config` | 配置性能分析器 |
| `--optimization-level` | 选择编译优化等级 |
| `--performance-mode` | 选择交互延迟或吞吐等运行倾向 |
| `--weight-transfer-config` | 配置权重传输机制 |

## 6　工作结论与下一阶段安排

本阶段完成了从硬件资源、推理策略到服务吞吐的统一核算。对具体部署，把每项资源换算为能支持的输出 token/s，可以识别当前最紧的约束。对给定吞吐目标，反过来计算每个输出允许占用的资源，便能把优化目标落实到可测量的工程量。已有同条件实测基线 $X_0$ 和候选方案严格上界 $U_1$ 时，实际提速倍数的上限为 $U_1/X_0$。

**八卡 H800 的优先方向由负载决定。** 在本报告的定长算例中，前缀无法复用时，预填充计算将算力分项限制在 18.38 万输出 token/s。前缀复用充分后，每批读取一次权重、逐请求扫描历史 KV 的方式使解码读取分项停在 35.97 万。由此，低复用负载的首要考察对象是输入计算，高复用负载则应转向实际 HBM 流量和每轮有效提交数。

**建议安排一次同条件的八卡验证。** 沿用 2,048 入、512 出的定长负载建立基线，再在代表性业务流量上核对服务容量。按以下顺序取得足以支持决策的三组结果。

| 工作顺序 | 关键操作 | 决策依据 |
| --- | --- | --- |
| 一　确定当前工作点 | 固定模型、精度、卡数与拓扑。分别运行冷缓存与热缓存，并在低并发和近饱和并发下对照；记录完整墙钟时间、成功数、每请求输入输出、TTFT 与 TPOT。 | 得到可比较的整机输出吞吐和达标请求/s，确定当前工作点距目标的差额。 |
| 二　核实最紧的资源 | 记录实际复用位置、每轮提交数、各卡 HBM 总读写和卡间通信时间线。以 30 万输出 token/s 为例，检查 52.77 GFLOP/输出、八卡合计 89.33 MB/输出两项预算。 | 计算超额时考察前缀复用和预填充；读写超额时考察 KV 读取与验证轮开销；最忙链路先饱和时调整并行布局。 |
| 三　验证服务收益 | 选择前一步指向的策略，实施基线、单项和组合对照，维持同一请求轨迹、质量与时延门槛；在另一组业务流量上复测。 | 确认输出吞吐、达标吞吐、时延分位数与重复波动，按稳定可交付的容量确定部署方案。 |

本阶段交付的是可复算的性能边界和资源预算。下一阶段以上述八卡回放确定两项业务指标，**现有集群在既定服务质量下可持续承载多少请求，以及下一项优化能增加多少有效输出。**
