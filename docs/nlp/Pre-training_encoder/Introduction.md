## 概述
Encoder-only 模型只使用 Transformer 的 Encoder 组件，通常用于理解（understanding）任务，如文本分类、命名实体识别（NER）、句子嵌入、文本检索等。这种架构的核心思想是对输入进行深度编码，并提取丰富的语义信息。

## 架构

- 仅包含 多个 Encoder 层，不使用 Decoder。
- 采用 双向（Bidirectional）自注意力机制，可以同时考虑前后文信息。
- 训练时通常使用 掩码语言模型（MLM, Masked Language Model），如 BERT 的训练方式。

## 代表模型

- BERT (Bidirectional Encoder Representations from Transformers)
- RoBERTa (Robustly Optimized BERT Pretraining Approach)
- ALBERT (A Lite BERT)
- ELECTRA

## 优点

- 强大的文本理解能力：由于使用双向自注意力机制，可以综合前后文信息，使得模型能更准确地捕捉语义。
- 适用于多种 NLP 任务：如文本分类、情感分析、问答系统（提取式）、信息检索、句子相似度计算等。
- 预训练任务稳定：MLM 预训练（如 BERT）在语言理解任务中表现良好，能高效利用数据。

## 缺点

- 无法独立生成文本：由于缺少解码器，Encoder-only 架构不适用于需要生成输出的任务，如文本生成、机器翻译。
- 预训练时计算量大：MLM 需要在大规模文本上进行双向计算，训练成本较高。
- 处理长文本有困难：自注意力机制计算复杂度高，难以扩展到超长文本。