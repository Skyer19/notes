## 概述
Encoder-Decoder 结合了 Encoder-only 和 Decoder-only 两者的优点，既能够进行 文本理解，又可以 生成文本。该架构广泛用于机器翻译、摘要生成、自动问答等任务。

## 架构

- Encoder 负责理解输入：将输入文本编码成上下文表示，提供给解码器。
- Decoder 负责生成输出：利用 Encoder 提供的上下文表示，并结合因果自注意力逐步生成输出。
- 双注意力机制：
    - Encoder 使用双向自注意力，学习全局语义。
    - Decoder 使用因果自注意力，生成时避免信息泄露。
    - Encoder-Decoder 交叉注意力，使 Decoder 能够有效利用 Encoder 的信息。

## 代表模型

- T5 (Text-to-Text Transfer Transformer)
- BART (Bidirectional and Auto-Regressive Transformer)
- mT5 (Multilingual T5)
- T5-UL2
- Whisper (OpenAI 语音转文本模型)

## 优点

- 适用于文本转换任务：如机器翻译、文本摘要、问答等需要输入到输出转换的任务。
- 语义理解能力较强：Encoder 采用双向注意力机制，能充分理解输入语义。
- 灵活的训练方式：可以通过预训练（如 BART/T5）在多个 NLP 任务上进行微调，具有较好的泛化能力。

## 缺点

- 训练成本较高：同时训练 Encoder 和 Decoder，计算资源消耗更大。
- 推理速度较慢：相比 Encoder-only 任务（如文本分类）和 Decoder-only 自回归任务（如 GPT），Encoder-Decoder 在生成任务上的推理速度受限。
- 可能过度依赖 Encoder：在某些任务中，Decoder 可能会完全依赖 Encoder 生成，而缺乏自主生成能力。