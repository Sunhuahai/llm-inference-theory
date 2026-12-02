# 推理性能理论上限调研

[阅读修订版](../theory/performance/inference-performance-ceilings.md) · [完整 PDF](inference-performance-ceilings-revised.pdf) · [原始报告 PDF](调研报告_推理性能理论上限.pdf)

第 1.3 节用同一组请求时间戳和 token 数计算总吞吐、输出吞吐、TTFT、TPOT、E2E 及达标吞吐。第 1.4 节逐项计算优化怎样改变这些指标，其中包括前缀缓存、投机解码和 P/D 分离。第 2、3 章复核 H800、H20 案例与 Uni3Sim 公开 A800 计时数据。

| 要查的内容 | 入口 |
| --- | --- |
| 优化策略、分项公式、适用条件 | [策略公式索引](../theory/performance/inference-strategy-atlas.md) |
| vLLM v0.32.0 参数作用、交互与验证办法 | [参数详解](../theory/performance/vllm-serving-parameters.md) |
| 按参数名、别名或分组检索官方 serve 条目 | [完整参数表（TSV）](../theory/performance/vllm-serve-v0.32.0.tsv) |
