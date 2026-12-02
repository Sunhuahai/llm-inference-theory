# 推理服务吞吐上限研究

[正式汇报稿 PDF](throughput-ceiling-model.pdf) · [汇报稿正文](../theory/performance/throughput-ceiling-model.md) · [技术附册 PDF](inference-performance-ceilings-revised.pdf) · [原始报告 PDF](调研报告_推理性能理论上限.pdf)

汇报稿给出单位输出资源消耗与整机吞吐上限的总式，在同一八卡 H800 负载下对比前缀复用前后的限制因素，并反推目标吞吐所需的计算与带宽预算。[技术附册正文](../theory/performance/inference-performance-ceilings.md) 收录策略推导、H800 与 H20 原报告复算及 Uni3Sim 的公开 A800 计时对照。

| 要查的内容 | 入口 |
| --- | --- |
| 优化策略、分项公式、适用条件 | [策略公式索引](../theory/performance/inference-strategy-atlas.md) |
| vLLM v0.32.0 参数作用、交互与验证办法 | [参数详解](../theory/performance/vllm-serving-parameters.md) |
| 按参数名、别名或分组检索官方 serve 条目 | [完整参数表（TSV）](../theory/performance/vllm-serve-v0.32.0.tsv) |
