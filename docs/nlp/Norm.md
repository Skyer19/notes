## BN vs LN
### Batch Normalization（BN）

**适用位置**：通常用于 CNN 中，对每个 feature map 的每个通道在 **batch 维度** 上归一化。

数学公式：

设输入为 \( x \in \mathbb{R}^{B \times C \times H \times W} \)，其中  
- \( B \) 是 batch size，  
- \( C \) 是通道数，  
- \( H \), \( W \) 是空间维度。

对每个通道 \( c \in \{1, ..., C\} \)，BN 的归一化操作是：

$$
\mu_c = \frac{1}{BHW} \sum_{b=1}^{B} \sum_{h=1}^{H} \sum_{w=1}^{W} x_{bchw}
$$

$$
\sigma_c^2 = \frac{1}{BHW} \sum_{b=1}^{B} \sum_{h=1}^{H} \sum_{w=1}^{W} (x_{bchw} - \mu_c)^2
$$

$$
\hat{x}_{bchw} = \frac{x_{bchw} - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}}
$$

$$
y_{bchw} = \gamma_c \hat{x}_{bchw} + \beta_c
$$

其中 \( \gamma_c \), \( \beta_c \) 是可学习参数。

---

### Layer Normalization（LN）

**适用位置**：常用于 RNN、Transformer 等结构，作用在 **每个样本的特征维度**。

数学公式：

设输入为 \( x \in \mathbb{R}^{B \times D} \)，对每个样本 \( b \) 和其特征维度 \( D \) 归一化：

$$
\mu_b = \frac{1}{D} \sum_{i=1}^{D} x_{bi}
$$

$$
\sigma_b^2 = \frac{1}{D} \sum_{i=1}^{D} (x_{bi} - \mu_b)^2
$$

$$
\hat{x}_{bi} = \frac{x_{bi} - \mu_b}{\sqrt{\sigma_b^2 + \epsilon}}
$$

$$
y_{bi} = \gamma_i \hat{x}_{bi} + \beta_i
$$

其中 \( \gamma_i \), \( \beta_i \) 是作用在特征维度的可学习参数。

### Transformer 一定用 LayerNorm

> LayerNorm 是对每个样本的特征维度归一化，适用于序列建模，跟 batch size 无关。BatchNorm 是在 batch 维度上归一化，对序列模型不稳定。Transformer 的输入是变长序列，常用小 batch，因此使用 LayerNorm 更合理，且能稳定深层网络的训练过程。

#### Transformer 的输入是序列
BatchNorm 是跨 batch 的归一化，也就是固定某一维度（如通道或特征），然后对 同一位置上、多个样本 的值进行统计平均和方差计算。这种假设在视觉任务（例如 CNN）中成立，因为：

- 同一通道上的不同图片具有某种分布一致性；
  Batch 越大，BN 越稳定;

但在 NLP 中：

- 不同句子（即不同 batch 的样本）中相同位置的词并没有什么统计一致性；
- 同一个词可能出现在不同位置；
- 句子长度不同，padding 后会引入很多无效值。

#### LayerNorm 是对每个样本独立归一化

LayerNorm 是对每个 token 的所有维度进行归一化。也就是说，它不依赖于其他样本，也不依赖于 batch size，因此：

- 更适合可变长、结构不规则的输入（如自然语言序列）；
- 可在训练和推理阶段使用同样的统计方式，无需额外维护 moving average；
- 在序列建模任务中更稳定、更容易训练。

#### 训练和推理一致性
BatchNorm 在训练阶段用的是 batch 统计量，但在推理阶段需要使用训练时的 moving average。这种切换机制在 Transformer 中会带来不一致风险，尤其当 batch size 很小的时候，BN 的统计量很容易失效。


BatchNorm训练阶段

- 对每个 mini-batch 中的样本计算均值 $\mu_\text{batch}$ 和标准差 $\sigma_\text{batch}$。
- 使用这些 batch 内的统计量对激活值标准化：

$$
\hat{x} = \frac{x - \mu_\text{batch}}{\sigma_\text{batch} + \epsilon}
$$

- 同时，使用滑动平均更新全局统计量（moving average），用于推理阶段。
$$
\mu_{\text{moving}} \leftarrow (1 - \text{momentum}) \cdot \mu_{\text{moving}} + \text{momentum} \cdot \mu_{\text{batch}}
$$

$$
\sigma_{\text{moving}} \leftarrow (1 - \text{momentum}) \cdot \sigma_{\text{moving}} + \text{momentum} \cdot \sigma_{\text{batch}}
$$



BatchNorm推理阶段：

- 不再使用 batch 的统计量，而是使用训练期间累积得到的 moving average：

$$
\hat{x} = \frac{x - \mu_\text{moving}}{\sigma_\text{moving} + \epsilon}
$$

Transformer 模型（尤其是在自然语言任务中）往往使用较小的 batch size，比如在推理时甚至是 单句输入。这就导致：

- 训练时的 batch 统计量和推理时使用的 moving average 之间差异可能很大。
- 特别是小 batch 会引入高方差，使得推理阶段的表现和训练阶段产生 不一致性。



> LayerNorm 没有这种问题，推理和训练完全一致。

## Post-LN vs Post-LN
### Post-LN（原始 Transformer 架构）

原始论文《Attention is All You Need》中使用的是 **Post-LN**：

$$
\text{Output} = \text{LayerNorm}(x + \text{Sublayer}(x))
$$

这种结构意味着：

- 残差相加后再归一化；
- 残差路径上叠加了未经归一化的 sublayer 输出。

#### 优点

- 和 ResNet 的残差结构类似，直观上更容易理解；
- 在论文中实际取得了不错的效果。

#### 缺点

- 梯度在深层网络中容易爆炸或消失
  
残差路径上传递的是 $(x + \text{Sublayer}(x))$，其中 Sublayer 可以是 Multi-Head Attention 或 FeedForward，大量堆叠后可能导致值和梯度越来越大或越来越小

- 残差连接叠加未归一化的非线性结果

如果 Sublayer 输出的尺度与 x 差异太大（比如很大或很小），会对整个归一化结果造成强烈扰动;归一化虽然能一定程度上缓解，但是在 相加之后 才做的控制，已经太晚；而反向传播时，LayerNorm 的梯度不能有效制约 Sublayer 的输出尺度。

- 深层时收敛性差（比如 BERT 层数增加到 24 或更高）。


---

### Pre-LN（改进版本）

后来研究发现将 LayerNorm 放在残差之前更好，也就是 **Pre-LN**：

$$
\text{Output} = x + \text{Sublayer}(\text{LayerNorm}(x))
$$

这种结构意味着：

- 先对输入归一化，处理完再加回原始输入；
- 残差路径上是 **纯净的输入**（没有受梯度干扰的 sublayer 部分）。

#### 优点

- 更容易训练深层模型；
- 更快收敛，几乎不需要 warm-up；
- 梯度传播路径更稳定，理论分析更简单。

#### 缺点

- 推理时每一层都要多做一次 LayerNorm，可能略慢；

---

### 对比总结

| 特性           | Post-LN（原始 Transformer） | Pre-LN（现代 Transformer）        |
|----------------|------------------------------|------------------------------------|
| 归一化位置     | 残差连接之后                 | 残差连接之前                       |
| 收敛速度       | 慢，需要 warm-up             | 快，几乎不需要 warm-up             |
| 深层稳定性     | 差，容易梯度爆炸/消失        | 好，适合训练几十甚至上百层         |
| 残差路径       | 包含非归一化的子层输出       | 是原始输入，梯度传播更清晰         |
| 应用实例       | 原始 Transformer/BERT     | GPT-2、T5、BART、RoBERTa、DeBERTa 等 |

> Post-LN 结构中，由于 Sublayer 输出未被归一化直接参与残差加法，导致在深层网络中梯度容易放大或衰减，从而产生梯度爆炸或消失的问题