## 定义
BERT 是 Google 在 2018 年提出的一种基于 Transformer 的预训练语言模型，它能够学习双向的上下文表示，并在 NLP 任务上取得了革命性的突破。

## BERT 的核心思想
- **双向性（Bidirectional）**：相比传统单向语言模型（如 GPT），BERT 通过 Transformer 机制同时关注文本的左侧和右侧信息，从而更好地理解句子结构。
- **掩码语言模型（Masked Language Model, MLM）**：BERT 在训练时会随机遮盖（mask）部分单词，并要求模型预测被遮盖的单词，从而学习更强的上下文表示。
- **下一句预测（Next Sentence Prediction, NSP）**：BERT 通过训练模型判断两个句子是否相邻，以增强对文本间关系的理解。

## BERT 的结构
BERT 输入包含三个部分：

- **Token Embeddings**：将文本中的每个单词转换为固定维度的向量。
- **Segment Embeddings**：用于区分不同的句子。
- **Position Embeddings**：为每个 token 加入位置信息，使 Transformer 了解单词的顺序。

BERT 通过多个 Transformer 层来计算这些嵌入，并利用多头注意力机制（Multi-Head Attention）来捕捉复杂的语义信息。

## BERT 的训练目标
Masked Language Model（MLM）

$$L_{MLM} = - \sum_{i \in M} \log P(w_i | C)$$

其中，\( M \) 是被遮盖的单词集合，\( C \) 代表上下文。

 Hide k% of the input words behind a mask, train the model to predict them.训练数据中大约15%的单词会被随机掩盖:

 - 80%保持[MASK]:为了让模型学习在存在掩码时预测原词;
 - 10%替换为随机词:训练模型以在输入中处理噪音,即使替换的词不是正确的词,模型也要学会从上下文中找线索.学习构建所有词汇的良好表示,避免模型过度专注于只处理[MASK]标记,而忽略了对非掩码词的表示学习;
 - 10%替换为原词: 防止模型过分依赖于[MASK]标记.如果模型仅在看到[MASK]标记时尝试预测词汇,可能倾向于怀疑所有非[MASK]词汇的正确性,从而降低模型对真实,未经掩码的输入数据的处理能力,通过偶尔让模型在知道正确答案的情况下进行预测,可以鼓励模型学习如何更好地利用上下文信息.


Next Sentence Prediction（NSP）

Given two sentences, predict whether they appeared in the original order in the source text. 这个任务旨在帮助模型理解两个句⼦之间的关系，这在许多下游任务（如问答和⾃然语⾔推理）中⾮常重要。

$$L_{NSP} = - [y \log P(A | B) + (1 - y) \log (1 - P(A | B))]$$

其中，\( y \) 是标签，表示两个句子是否相邻。

## BERT预训练模型的应用
①Freeze BERT, use it to calculate representation vectors, then train another model use these vectors as input.

②Put a minimal neural architecture on top of BERT, train the whole thing end-to-end (called fine-tuning).

- Sentence classification: add a special token in the input that represents the whole sentence, add a classify layer on the BERT. 
- Token labeling: Putting a classification layer on top of token vectors. 
- Sentence pair classification: Giving multiple sentences as input. 
- Question answering: Labeling the tokens in the candidate answer span. 
