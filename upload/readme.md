# 大语言模型推理服务吞吐量的理论上限

[阅读完整论文（PDF）](throughput-ceiling-model.pdf) · [LaTeX 全文](../theory/performance/throughput-ceiling-model.tex)

正文从整机吞吐上限推导请求吞吐、总 token 吞吐、TTFT、TPOT、E2E 与达标吞吐，继而讨论前缀复用、投机解码、并行通信与 PD 分离。50 项优化策略、316 项 vLLM 服务参数和历史证据均在正文。附录 A 给出八卡 H800 的逐项演算。

原始资料包括[推理性能调研报告](调研报告_推理性能理论上限.pdf)和[PD 分离推导](<DAPP (1).pdf>)。
