## 概述
Decoder-only 模型仅包含 Transformer 的 Decoder 组件，主要用于 生成式任务（如文本生成、对话系统、代码生成等）。它依赖 自回归（Auto-regressive）生成，即逐步生成每个 token，并利用先前生成的 token 作为上下文。

## 架构
- 仅包含 多个 Decoder 层，不使用 Encoder。
- 采用 因果（Causal）自注意力机制，即每个 token 只能看到之前的 token，避免信息泄露（即 Masked Self-Attention）。
- 训练时通常使用 自回归语言模型（Auto-regressive LM, ARLM），如 GPT 训练方式。

### Masked Multi-head Self-attention
Masked MHA is a strategy to tell the model, during training, not to look at future tokens.
use mask matrix，每一行代表一个时间步. 
![这是图片](../img/transformer/transformer_decoder_masked_MHA.jpg){ width="700" }

### Cross Attention 

- Every time decoding a token, we need to know which encoded words we should look at to decode the token.交叉注意力机制关注编码器的输出,以便融入输入序列的信息. 
- Cross attention matrix：[T target sequence length, S source sequence length], 表示在生成目标语言的每个单词时，每个源语言单词对其的贡献大小. 
- Query comes from the current decoder layer, and  use the key, value tensors from the last encoder layer. 

### Teacher forcing
Teacher forcing指模型在预测下一个单词时会被强制使用真实的前一个单词。这可以帮助加速训练并提高模型的稳定性。

- 当Teacher forcing的radio为100时，即强制在训练时始终使用真实的前一个单词
- 当Teacher forcing的radio比较低时，是为了鼓励模型学会更加独立的生成文本。
- Transformers使用Teacher forcing进行训练时, Teacher forcing的radio是可变的. 

## 代表模型
- GPT (Generative Pre-trained Transformer)：GPT-2, GPT-3, GPT-4，ChatGPT
- LLaMA (Meta)

## 优点

- 强大的文本生成能力：适用于开放域对话、文本摘要、代码生成等任务。
- 适用于 Few-shot 和 Zero-shot 学习：如 GPT-3 这样的模型可以通过提示词（prompt）实现多任务处理，无需微调。
- 训练更简单：使用自回归方式进行因果建模，避免了 MLM 训练中的复杂掩码问题。

## 缺点

- 缺乏深度理解能力：由于没有双向注意力，不能同时考虑整个输入的上下文，因此在某些理解任务（如文本分类）上的表现可能不如 Encoder-only 模型。
- 生成效率较低：自回归生成需要逐步预测每个 token，无法并行计算，速度较慢。
- 长文本依赖性较差：当输入序列变长时，容易遗忘远程信息（即长程依赖问题）。


