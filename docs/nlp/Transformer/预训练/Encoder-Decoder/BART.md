# BART（Denoising Autoencoder for Pre-training）

BART 是 Encoder-Decoder 架构的预训练模型（Lewis et al., 2020），属于 [Transformer 结构应用](../../Transformer模型.md) 中的 Encoder-Decoder 分支（概述见 [Introduction](./Introduction.md)）。它用任意文本破坏方式预训练一个 seq2seq 模型，兼顾理解与生成任务。

## 核心思想

BART = 双向 Encoder（如 BERT）+ 自回归 Decoder（如 GPT）。训练时先用噪声函数破坏输入文本，再让模型重建原始文本：

- **Encoder**：对损坏后的文本做双向编码，充分理解上下文；
- **Decoder**：自回归地生成原始文本，逐步还原。

## 预训练任务：文本破坏（Text Infilling）

在多种破坏方式中，BART 采用 **Text Infilling** 为主：随机抽取若干连续 token 片段，用单个 `[MASK]` 替换（片段长度为 0 时相当于插入一个 mask）。相比 BERT 逐个 token 掩码，它能学习连续片段的重建，更适合生成任务。

其他可选破坏方式包括：token 打乱、句子重排、句子旋转、文档旋转等。

## 与 BERT / GPT 的关系

| 模型 | 架构 | 预训练目标 | 擅长任务 |
| --- | --- | --- | --- |
| BERT | Encoder-only | MLM（掩码语言模型） | 理解类（分类、NER） |
| GPT | Decoder-only | 自回归语言模型 | 生成类 |
| BART | Encoder-Decoder | 去噪自编码（重建） | 理解 + 生成（摘要、翻译、问答） |

BART 结合了 BERT 的双向理解和 GPT 的生成能力，在文本摘要、机器翻译等生成任务上表现突出。
