## MHA

标准 Transformer 使用 Multi-Head Attention (MHA)：

- 每个注意力头有 独立的 Q、K、V 投影矩阵
- 能同时学习不同子空间特征
- 但在大模型推理时很贵

### 问题

在推理阶段（Inference），尤其是 LLM 生成时需要缓存过去所有 token 的 K/V：

- 如果模型有 32 个头，那每一步都要存 32 份 K/V！
- 显存爆炸

> KV-cashe

## KV-cashe 解决

### 共享KV
#### MQA
Multi-Query Attention（MQA） —— 多查询注意力机制

多组 Q（查询），但所有注意力头共享一组 K/V（键和值）

优点

- 显存显著减少（只存 1 份 K/V）
- 推理速度提升（KV cache 更小）
- 实现简单、部署轻量

缺点

表达能力下降：
 -所有头看的是同一组 K/V，失去多样性
- 理解复杂关系可能受限


#### GQA
GQA（Grouped Query Attention）：多个 Q 头共享一组 K/V，比如 32 个 Q → 4 个 K/V。

举例

假设有 32 个 Attention 头
分为 8 组，每组 4 个头共享同一份 K/V
所以只需保存 8 份 K/V，节省内存，同时保留多样性

优点

- 保留一定多样性（比 MQA 表达力更强）
- 显存也减少（比 MHA 节省不少）
- 性能 / 表达能力权衡较好

缺点

- 比 MQA 略复杂
- 分组数选不好可能会影响效果

应用模型
- LLaMA 2 / 3（默认使用 GQA）
- Qwen 系列
- InternLM


对比
| 特性             | MHA                  | MQA                    | GQA                             |
|------------------|----------------------|------------------------|----------------------------------|
| Q 多头独立       | ✅                   | ✅                     | ✅                               |
| K/V 多头独立     | ✅                   | ❌ 共享 1 份           | ❌ 分组共享（比如 4 组）         |
| KV 缓存大小      | 大                   | 小 ✅                  | 中等 ✅                          |
| 表达能力         | 最强                | 最弱                   | 折中 ✅                          |
| 推理速度         | 慢                   | 快 ✅                  | 较快 ✅                          |
| 应用场景         | 小模型 / 训练阶段   | 高效推理              | 高效推理 + 性能兼顾             |


### 窗口KV
#### StreamingLLM 解决 KV Cache
核心思想：只保留对当前生成最有用的历史 token 的 KV 缓存

主要机制：静态上下文 + 动态窗口拼接：

在真实的大语言模型推理中，我们通常有这样的两部分内容：

- 静态提示（Prompt）：任务描述、用户上下文、规则设定等，一开始就给定，后续不变；
- 动态生成（Streaming）：模型边生成，边输入新的 token，比如回答或生成文本；

静态上下文的 Key/Value 可以只计算一次，长期保留；动态窗口只保留最近 k 个 token 的 KV Cache比如最近 512 或 1024 个，超出部分删除

### 量化压缩
基于量化的方法，通过更低的Bit位来保存KV，将单KV结果进一步压缩，代表方法：INT8等

### 计算优化
通过优化计算过程，减少访存换入换出的次数，让更多计算在片上存储SRAM进行，以提升推理性能，代表方法：flashAttention等
[flashAttention](https://raomengyu.com/notes/Project/%E7%9B%B8%E5%85%B3%E6%96%B9%E6%B3%95%E5%92%8C%E6%A8%A1%E5%9E%8B/Flash-Attention_Blocks/)


### Multi-Head Latent Attention (MLA)

MLA是deepseek提出的一项针对kv-cache的优化，在 [DeepSeek](./DeepSeek.md) 中有结合 V2 架构的详细介绍。

