## 定义
RoBERTa（Robustly Optimized BERT Pretraining Approach）是 Facebook AI（Meta AI）在 2019 年提出的对 BERT 的一个改进版本。它保留了 BERT 的Transformer 编码器结构，但在预训练策略和工程细节上进行了优化，最终显著提升了下游任务表现。

## RoBERTa 的模型结构（几乎 = BERT）

- RoBERTa 的骨架结构基本等同于 BERT（尤其是 BERT-Base 和 BERT-Large）
- RoBERTa = BERT + 更强预训练策略 + 去掉 NSP + 更大数据 + 动态 masking

### 输入结构

- 使用 WordPiece 或 BPE 分词（RoBERTa 默认用 BPE）  
- 输入格式: `[CLS] Token1 Token2 ... [SEP]`  
- 位置编码 + Token embedding + Segment embedding（RoBERTa 去掉了 Segment Embedding）

### Transformer 编码器层

- 标准的 Transformer Encoder 堆叠（比如 Base 版为 12 层，Large 为 24 层）  
- 每层包含：
  - 多头自注意力层
  - 残差连接 + LayerNorm
  - 前馈神经网络（Feedforward）

### 输出

- `[CLS]` token 的输出一般用于分类等任务  
- 每个 token 的输出可用于序列标注等任务

## RoBERTa VS BERT

| 类别       | 改进点 / 特性                         | BERT                                      | DeBERTa / RoBERTa 等优化模型                      |
|------------|----------------------------------------|-------------------------------------------|--------------------------------------------------|
| 预训练任务 | NSP（Next Sentence Prediction）       | 使用 NSP                                   | 去掉 NSP（如 RoBERTa）                           |
| 训练数据   | 语料大小                               | 16GB（BooksCorpus + Wikipedia）           | 160GB+（如 RoBERTa 使用 CommonCrawl）            |
| 训练策略   | Masking                                | 静态 Mask（固定）                         | 动态 Masking（每轮重新 Mask）                   |
| 分词方法   | Tokenizer                              | WordPiece                                 | BPE（Byte-Pair Encoding，如 RoBERTa）           |
| 训练时长   | 步数 & Epochs                          | 相对较短                                   | 更长训练时间、更多训练步骤                       |
| 模型结构   | Transformer Encoder                    | 标准 Self-Attention                        | 解耦 Attention（DeBERTa）                        |
| 位置信息   | 编码方式                               | 绝对位置编码（位置 Embedding）            | 相对位置偏移（DeBERTa）        |
| 词向量建模 | 融合方式                               | 词向量 + 位置编码 混合输入                | 解耦建模词向量和位置（DeBERTa）                 |
| 训练目标   | Masked Language Modeling (MLM)         | 标准 MLM                                   | MLM + 增强型 Masked Decoder（DeBERTa V3）       |


