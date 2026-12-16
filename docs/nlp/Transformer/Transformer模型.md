## 起源与发展
两个著名 Transformer 模型：

- GPT (the Generative Pretrained Transformer)；
- BERT (Bidirectional Encoder Representations from Transformers)

通过将 Transformer 结构与无监督学习相结合，我们不再需要对每一个任务都从头开始训练模型


新的 Transformer 模型层出不穷，它们采用不同的预训练目标在不同的数据集上进行训练，但是依然可以按模型结构将它们大致分为三类：

- 纯 Encoder 模型（例如 BERT），又称自编码 (auto-encoding) Transformer 模型；
- 纯 Decoder 模型（例如 GPT），又称自回归 (auto-regressive) Transformer 模型；
- Encoder-Decoder 模型（例如 BART、T5），又称 Seq2Seq (sequence-to-sequence) Transformer 模型


| 架构类型         | 主要任务                           | 代表模型                  | 训练方式            | 主要优点                                       | 主要缺点                               |
|----------------|--------------------------------|------------------------|----------------|--------------------------------|--------------------------------|
| **Encoder-only**  | 文本分类、情感分析、信息检索等        | BERT, RoBERTa, ELECTRA | MLM (掩码语言模型) | 强大的文本理解能力，可处理复杂 NLP 任务 | 无法生成文本，计算成本较高       |
| **Decoder-only**  | 文本生成、对话、代码生成等           | GPT-3, LLaMA, ChatGPT  | ARLM (自回归语言模型) | 强大的文本生成能力，适用于开放任务 | 依赖短期上下文，生成效率低      |
| **Encoder-Decoder** | 机器翻译、摘要生成、问答等          | T5, BART, mT5         | MLM + 自回归        | 能够理解和生成文本，适用于转换任务  | 训练成本高，推理速度慢         |

---

| **特性**           | **双向 Transformer（Encoder-only 架构）** | **单向 Transformer（Decoder-only 架构）** |
|--------------------|------------------------------------------|--------------------------------------------|
| **信息流方向**     | 同时看到左右两侧                         | 只能看到左侧（或右侧）                      |
| **主要任务**       | 文本理解（分类、问答、NER）              | 文本生成（对话、写作、翻译）                |
| **计算方式**       | 依赖自注意力（Self-Attention）           | 依赖自回归（Auto-regressive）              |
| **是否使用 Mask** | ❌ 否（全序列可见）                       | ✅ 是（使用 Causal Mask 遮住未来）          |
| **代表模型**       | BERT、T5（编码器）                       | GPT、T5（解码器）                           |

<!-- | **训练方式** | 预测下一个单词（因果语言模型） | Masked Language Model（MLM，随机遮盖部分单词进行预测） | -->

---

- **Encoder-only** 适合需要深入理解文本的任务，如文本分类、情感分析、信息检索。
- **Decoder-only** 适合需要生成文本的任务，如对话、续写、代码生成。
- **Encoder-Decoder** 适用于输入到输出转换的任务，如机器翻译、摘要、问答。
---

| 任务类型              | 推荐架构       | 代表模型              |
|--------------------|-------------|-------------------|
| **文本分类**         | Encoder-only  | BERT, RoBERTa     |
| **文本生成**         | Decoder-only  | GPT-3, ChatGPT    |
| **机器翻译**         | Encoder-Decoder | T5, BART          |
| **问答（提取式）**     | Encoder-only  | BERT, ALBERT      |
| **问答（生成式）**     | Encoder-Decoder | T5, BART          |
| **对话系统**         | Decoder-only  | GPT-3, ChatGPT    |
| **摘要生成**         | Encoder-Decoder | T5, BART          |
| **代码生成**         | Decoder-only  | CodeGPT, StarCoder |

---

## 什么是 Transformer
Transformer 模型本质上都是预训练语言模型，大都采用自监督学习 (Self-supervised learning) 的方式在大量生语料上进行训练，也就是说，训练这些 Transformer 模型完全不需要人工标注数据

## Transformer的结构

**Input Embedding:** Embedding matrix: $[V, D]$. 

Transformers(编码器只运行一次处理整个输入序列,解码器必须为序列中的每个新token重新运行). 

![这是图片](../img/transformer/transformer_pipeline.jpg){ width="400" }

- $V$ (Vocabulary Size)：词汇量大小，即模型能够识别的不同单词或标记（tokens）的数量
- $D$ (Dimensionality)：嵌入维度，表示每个单词或标记被转换成的向量的大小，这个向量能够捕捉并表达单词的语义特征

### Encoder
Embedding + PE layer, followed by a for loop over the encoder layers. 编码器的输出是一个包含了整个输入序列的深层次表示的序列.

![这是图片](../img/transformer/transformer_encoder_pipeline.jpg){ width="700" }

**工作流程:**

![这是图片](../img/transformer/transformer_encoder_exp.jpg){ width="700" }

### Decoder
使用自回归生成的方法来预测序列(每个时间步都会通过所有解码层,然后预测出一个token. mask确保模型在每一时间步只能访问到该时间步和它之前的token). 

![这是图片](../img/transformer/transformer_decoder_pipeline.jpg){ width="700" }

- $Training$: ⼀次性地将整个⽬标序列输⼊到解码器中，并使⽤mask来阻⽌解码器查看未来的token。

![这是图片](../img/transformer/transformer_decoder_training.jpg){ width="700" }

- $Testing$: 每个时间步都会基于之前所有时间步生成的输出来预测下一个输出。每个时间步都会依次通过所有的Decoder layer。

![这是图片](../img/transformer/transformer_decoder_testing.jpg){ width="700" }

**Differences between Encoder and Decoder:**

 - Use the Masked multi-head self-attention
 - Use the Cross attention (use the key and value tansor from the encoder)

**工作流程:**

![这是图片](../img/transformer/transformer_decoder_exp.jpg){ width="700" }

## 主要结构
### Self-Attention
Mechanism that allows each input in a sequence to look at the whole sequence to compute a representation of the sequence.

在“办公室查差旅制度”的类比里，Q、K、V 分别对应什么？多头注意力又解决了什么问题？

Q 是要查的问题，K 是每份资料的目录标签，V 是具体正文；多头注意力相当于同时派出多组专员从不同视角（指代、数值、否定词等）并行提取线索，避免单一视角遗漏信息

$$Attention(Q,K,V)=σ(\frac{QK^T}{\sqrt{d_n}})V.$$

- $Q∈R^{S×d_n}$, $K^T∈R^{d_n×S}$
- Attention (weight) matrix: $σ(\frac{(QK^T)}{\sqrt{d_n}})∈R^{S×S}$ contain weights for how relevant each word is to others. 
- Attention output: $σ(\frac{(QK^T)}{\sqrt{d_n}})V∈R^{S×d_h}$. 

$S$：输入序列的长度（即共有多少个词），$D$：输入词嵌入的维度（单头中$d_h=D$）

①将输入序列的每个词向量转换成对应的查询向量，键向量和值向量

![这是图片](../img/transformer/transformer_self_attention.jpg){ width="800" }

$$Q=W∙W^Q,Q∈R^{S×d_h},W∈R^{S×D},W^Q∈R^{D×d_h}$$

同理：$K=W∙W^K; V=W∙W^V$ 

② 对于每一个$q_j$，计算其与每一个键向量的相似

$$z_j=∑_{s=1}^S(σ_s×v_s)=∑_{s=1}^S(σ(\frac{q_j k_s}{\sqrt{d_n}} v_s))$$

- Similarity function: $q_j k_s$. 
- $S_{1,i}=\frac{q_1 k_s}{\sqrt{d_n}}$：the un-normalizaed similarity between the give query ($q_1$) and key values
- Softmax(σ)得出概率分布，表达了输入序列中每个词对当前词的重要性程度. 
	- $S'_{1,i}=σ\frac{q_1 k_s}{\sqrt{d_n}}$：the normalizaed similarity between the give query ($q_1$) and key values
- $\sqrt{d_n}$代表键向量的维度：当进行点积运算时,向量的维度越高,点积的结果会越大,会导致σ函数前的指数运算结果非常大,导致梯度消失或者爆炸的问题。因此需要除以$\sqrt{d_n}$
- $z_j=∑_{s=1}^S(σ_s×v_s)=∑_{s=1}^S(σ(\frac{q_j k_s}{\sqrt{d_n}} v_s))$：在考虑整个序列的上下文信息后，序列中的一个词的最终输出

### Multi-head attention 
- performs self-attention head amount of times in parallel.
- use different $W^Q$, $W^K$, $W^V$ for each self-attention heads, each head $d_h=\frac{D}{\#heads}$（D：输入词嵌入的维度）. 

多头注意力的计算方式如下：

\[
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O
\]

其中，每个头的计算方式如下：

\[
\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
\]

- \( W_i^Q, W_i^K, W_i^V \) 是不同头的线性变换权重矩阵。
- \( W^O \) 是输出的线性变换矩阵。
- \( h \) 是注意力头的数量。

### Normalization

$$x̂=\frac{x-μ}{σ}$$

### Layer Normalization
对于单个样本内的特征,计算这些特征的均值和方差,然后对该样本的所有特征进行归一化. 

![这是图片](../img/transformer/transformer_layer_normalization.jpg){ width="700" }

**Gamma (γ) 和 Beta (β) 使用向量形式而不是标量**：
 - 是用于对每个隐藏层的加权和进行再和位移的参数。我们不能假设$R^{d}$空间中的每个点都有相同的重要性。因此要对每个点分配不同的权重，以允许模型对每个输入特征的规模（scale）和偏移（shift）进行调整

### Residual Connections
![这是图片](../img/transformer/transformer_residual_connections.jpg){ width="700" }


### Position-wise Feedforward Network
Position-wise means it is applying the same transformation to every element in the sequence. 
*i.e. same weights applied to all tokens in the sequence.*

$$FNN(x)=max⁡(0,xW_1+b) W_2+b_2, W_1∈R^{D×d_{ff}}$$

$$W_2∈R^{d_{ff}×D}$$

e.g. $d_{ff}$=2048.

### Positional Encodings
- Transformer处理输入是无序,需要一种方式来利用输入序列中词汇的顺序信息. 
- Transformers are position invariant: inject position information into the embeddings.

e.g., sinusoids

$$PE_(pos,2i)=sin⁡(pos/10000^{2i/d})$$

$$PE_(pos,2i+1)=cos⁡(pos/10000^{2i/d})$$

- $pos$: position of the word in the sequence
- $i$: index of the dimension. 
- input = $Token\_embedding(x)$ + $position\_embedding(s)$. 


## Decoder 中
### Masked Multi-head Self-attention
Masked MHA is a strategy to tell the model, during training, not to look at future tokens.
use mask matrix，每一行代表一个时间步. 
![这是图片](../img/transformer/transformer_decoder_masked_MHA.jpg){ width="700" }

### Cross Attention 

- Every time decoding a token, we need to know which encoded words we should look at to decode the token.交叉注意力机制关注编码器的输出,以便融入输入序列的信息. 
- Cross attention matrix：[T target sequence length, S source sequence length], 表示在生成目标语言的每个单词时，每个源语言单词对其的贡献大小. 
- Query comes from the current decoder layer, and  use the key, value tensors from the last encoder layer. 

## Teacher forcing
Teacher forcing指模型在预测下一个单词时会被强制使用真实的前一个单词。这可以帮助加速训练并提高模型的稳定性。

- 当Teacher forcing的radio为100时，即强制在训练时始终使用真实的前一个单词
- 当Teacher forcing的radio比较低时，是为了鼓励模型学会更加独立的生成文本。
- Transformers使用Teacher forcing进行训练时, Teacher forcing的radio是可变的. 

