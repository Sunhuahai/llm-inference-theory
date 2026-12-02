# 大语言模型推理服务吞吐量的理论上限

[下载完整工作报告（PDF）](throughput-ceiling-model.pdf) · [阅读可编辑正文](../theory/performance/throughput-ceiling-model.md)

报告从整机资源上限推导请求吞吐、总吞吐、首 token 时延和达标吞吐。在同一框架内计算缓存、投机解码、多卡并行与 PD 分离的收益，再用八卡 H800 的 Qwen3-8B 算例反推 30 万输出 token/s 所需的计算与带宽。后续章节收录 50 项策略及 vLLM v0.32.0 的 316 项服务参数，末章给出容量验证方案。

原始材料包括[推理性能调研报告](调研报告_推理性能理论上限.pdf)和[PD 分离推导](<DAPP (1).pdf>)。
