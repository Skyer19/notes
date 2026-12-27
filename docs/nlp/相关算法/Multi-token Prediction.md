# MTP - 模型结构方案

Multi-token Prediction 原理：

多 token 预测（Multi-token Prediction）：让模型在训练时，一次性预测多个未来 token，而不是仅仅预测下一个 token。

## 传统方法

![image.png](../img/MTP/image_2.png)

![image.png](../img/MTP/image_1.png)

![image.png](../img/MTP/image_4.png)

## 两种方案

### 并行独立头方案

并行独立 MTP：各个头是"平行猜"，头之间互不看对方的输出。

[\[2404.19737\] Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)

![截屏2026-12-14 22.23.40.png](../img/MTP/截屏2026-12-14_22.23.40.png)

#### 训练过程

举例说明：

序列：`我(t0)、爱(t1)、中(t2)、国(t3)`，3 个头（k=1、k=2、k=3）：

整条序列送入 Transformer trunk，一次 forward，得到所有位置隐状态：$h_0,h_1,h_2,h_3$

- $h_0$：只看到 `我`
- $h_1$：看到 `我 爱`
- $h_2$：看到 `我 爱 中`

```text
**t = 0（h₀，只看到 “我”）**
Head k=1：预测 t+1 → 真值 爱，算 loss
Head k=2：预测 t+2 → 真值 中，算 loss
Head k=3：预测 t+3 → 真值 国，算 loss
**t = 1（h₁，看到 “我 爱”）**
Head k=1：预测 t+2 → 真值 中，算 loss
Head k=2：预测 t+3 → 真值 国，算 loss
Head k=3：预测 t+4 → 超出序列，mask，不计 loss
**t = 2（h₂，看到 “我 爱 中”）**
Head k=1：预测 t+3 → 真值 国，算 loss
Head k=2、k=3：越界，mask，不计 loss
**t = 3（h₃）**
所有 k 都越界，全部 mask
```

然后：把所有这些有效位置、所有头的交叉熵 loss 汇总（可以直接求和，也可以加权平均，远距离头经常给更小权重），得到总 loss，再反向传播更新主干 + 各个 head。这一步结束，这一个 batch 的参数更新就做完了。之后训练循环继续，下一个 batch 的文本继续进行参数更新。

#### 推理过程

方案一：只保留 `Head₁`，推理流程就是普通自回归。

方案二：**self-speculative with MTP（MTP 自投机解码）**：不加载额外独立小 draft 模型；复用同一个大模型主干 + 训练出来的多步 MTP 头来生成 draft 序列；再用这个模型本身的标准 next-token 分支做 verify 校验，保证输出等价于原生自回归。

举例说明：

![image.png](../img/MTP/image_3.png)

在有 4 个 head 的情况下：

- 阶段 1：Predict，MTP 首先根据上下文预测未来 4 个 token："来"、"自"、"不"、"知"；
- 阶段 2：Verify，然后进行并行验证，前两个 token 通过验证，第 3 个没有通过；
- 阶段 3：Accept，将上下文和通过验证的 token concat，**构成新的上下文 ["我", "来", "自"]**，然后继续重复上面的步骤。

### 链式 MTP（DeepSeek 原生 MTP）

![image.png](../img/MTP/image.png)

DeepSeek-V3 的实现是逐层递进式（sequential）：

- 保持完整因果链，即预测下一个 token 时依赖前一层预测结果。
- DeepSeek-V3 使用 D 个 MTP 模块，逐级预测 D 个额外 token。

![截屏2026-12-14 23.57.23.png](../img/MTP/截屏2026-12-14_23.57.23.png)

**每一级 MTP 模块，都把上一级的表征 + 真值里下一个 token 的 embedding 融合进来，显式维护自回归因果链；训练用真值做 teacher forcing；推理既可以关掉 MTP 只用主干，也可以把 MTP 当成 self-speculative 的 draft 生成器。**

补充：官方 checkpoint 一般只带 D=1 的 MTP block；想要多步 draft，工程上可以走 MTP-Eagle：循环复用这同一个 MTP 模块迭代生成一串，而不是静态串很多块。

#### 训练过程

![截屏2026-12-15 00.02.59.png](../img/MTP/截屏2026-12-15_00.02.59.png)

#### 推理过程

![截屏2026-12-15 00.04.25.png](../img/MTP/截屏2026-12-15_00.04.25.png)

![截屏2026-12-15 00.11.38.png](../img/MTP/截屏2026-12-15_00.11.38.png)



## Qwen3.5 系列采用的方案
### 介绍

```text
┌─────────────────────────────────────────────────────┐
│               主干 Transformer Decoder              │
│   (很多层：FullAttention / Gated DeltaNet 混合)    │
└───────────────────────┬─────────────────────────────┘
                        │ h_main （主干末尾隐状态）
                        ▼
             ┌────────────────────────┐
             │  MTP 循环生成器（单块） │
             │  只有一份 MTP Block 权重│
             └───────────┬────────────┘
                         │ h_mtp
                         ▼
              ┌────────────────────┐
              │ 共享 lm_head       │  ←── 主干预测也走这同一个
              │ （词表投影线性层） │
              └──────────┬─────────┘
                         │ logits
                         ▼
                    softmax → token

====================================================
MTP 生成 draft（Eagle 循环）：MTP 本身只有 1 块，反复循环跑，**全程 lm_head 不变，共用一份**。
【循环第 1 轮】
h0 + 上一步token embedding（第一轮就是上下文末尾token）
        ↓
    MTP Block（唯一那一块） → h1
        ↓
    共享 lm_head → logits → draft_t1
    保存：状态 h1，token draft_t1

【循环第 2 轮】
h1 + draft_t1 的 embedding
        ↓
    同一个 MTP Block（权重不变，复用） → h2
        ↓
    共享 lm_head → logits → draft_t2

【循环第 3 轮】
h2 + draft_t2 的 embedding
        ↓
    同一个 MTP Block → h3
        ↓
    共享 lm_head → logits → draft_t3
```


Qwen3.5 系列使用的是上面这套 **D=1 链式 MTP（DeepSeek 原生 MTP）** 方案，而不是并行独立头方案。查看官方模型的 `config.json`，可以看到：

```json
"mtp_num_hidden_layers": 1,
"mtp_use_dedicated_embeddings": false
```

Qwen3.5-27B、35B-A3B、397B-A17B 都采用这一配置，即只有一个 MTP 层，并且不使用独立的 MTP Embedding——主干尾部只挂 1 层 MTP 模块，且与主干共享词嵌入与输出头（`lm_head`）。

其工作方式与上面的流程图一致：对位置 $t$，把 $t+1$ token 的 embedding 与主干最后隐状态归一化拼接，经这一层带自身 KV cache 的 full-attention 解码器预测 $t+2$；训练用真值做 teacher forcing，推理时把输出隐状态反馈回同一块权重，循环复用生成多步 draft（即 MTP-Eagle），再由主干并行 verify 保证输出等价于原生自回归。也就是官方 checkpoint 通常只带 D=1 的 MTP block，多步 draft 靠单块循环迭代，而非静态串多个并行头。

![Qwen3.5 MTP 架构简化示意图](../img/MTP/Qwen3.5-MTP架构简化示意图.png){ width="500" }

### 如何开启 MTP

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3.5-35B-A3B \
  --speculative-algo NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4
```

## Embedding 与 MTP

Embedding 的基础概念见 [分词概述 · Embedding](../分词概述.md)。

### 什么叫"不使用独立的 MTP Embedding"？

MTP（Multi-Token Prediction，多 Token 预测）模块与主模型使用同一套 Token Embedding 权重，而不是各自维护一套词嵌入矩阵。

#### 使用独立的 MTP Embedding

![独立 Embedding](../img/MTP/03-dedicated-embedding.svg)

主模型与 MTP 模块分别维护各自的词嵌入参数，可以针对各自任务进行优化。

#### 不使用独立的 MTP Embedding

![共享 Embedding](../img/MTP/04-shared-embedding.svg)

主模型与 MTP 模块复用同一套权重，但二者可以输入不同的 Token ID。

**没有独立 Embedding，不等于没有 Embedding，也不等于没有独立的 MTP 层。**

### Qwen3.5 的 MTP 是如何工作的？

对相关 Qwen3.5 MTP 实现，配置项为：

```json
"mtp_use_dedicated_embeddings": false
```

MTP 可以共享主模型的 `embed_tokens` 和 `lm_head`，同时仍然使用自己的特征融合投影层与 Transformer 层。

以预测再下一个 Token 为例：

1. 主模型根据前缀计算 Hidden State，并预测下一个 Token。
2. 将该下一 Token（训练时通常使用真实后续 Token；推理时使用已知或选定的候选 Token）通过共享 Embedding 转成向量。
3. 将此向量与主模型 Hidden State 分别归一化、拼接并通过融合投影层处理。
4. 通过 MTP Transformer 层和输出头预测再下一个 Token。

![MTP 特征融合与预测](../img/MTP/05-mtp-prediction.svg)

因此，MTP 使用两类输入信息：

- **主模型 Hidden State**：已经学习到的上下文信息。
- **下一 Token Embedding**：该 Token 本身的基础表示。

### 为什么共享 Embedding？

- **减少参数量及权重存储**：若词表大小为 250,000，Hidden Size 为 4096，则一套 BF16 Embedding 有 10.24 亿参数，占用 2.048 GB（约 1.91 GiB）原始权重空间。实际显存节省量还取决于推理框架、量化与设备部署方式。
- **统一 Token 表示空间**：主模型和 MTP 使用同一套词向量。
- **减少额外训练参数**：MTP 无须额外学习一套独立的词嵌入矩阵。

### 共享 Embedding 有哪些潜在缺点？

#### 参数自由度减少

主模型的主要任务是预测下一个 Token，而 MTP 的额外任务是帮助预测更远位置的 Token。独立 Embedding 有可能学习更适合 MTP 任务的表示；共享方式则需要依靠 MTP 自身的投影层和 Transformer 层来适应任务差异。

#### 联合训练可能存在梯度冲突

若损失写作：

$$
L=L_{main}+\lambda L_{MTP}
$$

并且共享 Embedding 在两个计算路径中均未被冻结或切断梯度，那么：

$$
\nabla_E L=\nabla_E L_{main}+\lambda\nabla_E L_{MTP}
$$

其中 $\lambda$ 是 MTP 损失权重。当两个任务的梯度方向不一致时，可能出现优化上的相互影响；但辅助任务也可能带来正面效果，梯度冲突不一定发生。

#### 独立优化与部署的灵活性较低

如果希望单独对 MTP 的词嵌入进行训练、微调、量化或跨设备部署，共享权重可能带来额外的实现约束。

#### 可能影响草稿 Token 的接受率

如果共享权重导致 MTP 的草稿预测能力下降，可能使推测解码的 Acceptance Rate（接受率）下降，进而影响端到端加速效果。

但这不是共享权重的必然结果，不能仅凭是否共享 Embedding 判断接受率高低，需要消融实验与实际推理指标验证。

### 共享 vs. 独立 Embedding

| 对比项 | 共享 Embedding | 独立 Embedding |
| --- | --- | --- |
| 权重存储与参数量 | 较少 | 较多 |
| 参数自由度 | 较低 | 较高 |
| 独立训练灵活性 | 较低 | 较高 |
| Token 表示空间 | 天然一致 | 可以独立学习 |
| MTP 草稿接受率 | 取决于模型、训练和推理设置 | 取决于模型、训练和推理设置 |

对于原生 MTP，共享 Embedding 是一种合理的参数和显存优化思路。DeepSeek-V3 的 MTP 也采用共享词嵌入的设计。

是否共享 Embedding 并不是衡量 MTP 算法先进程度的核心指标。评估推测解码效果，更应关注：

- 草稿 Token 接受率（Acceptance Rate）
- 草稿预测深度及每次验证产生的有效 Token 数
- 草稿生成成本
- 主模型验证成本
- 端到端推理吞吐量与延迟

### 参考资料

- [Qwen3.5 MTP 实现说明（Modular MAX）](https://fossies.org/dox/modular-max-v26.6.0/namespacepipelines_1_1architectures_1_1qwen3__5_1_1mtp.html)
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

> 关于潜在缺点的分析属于机制层面的推断，不代表已测得 Qwen3.5 的具体性能下降。

