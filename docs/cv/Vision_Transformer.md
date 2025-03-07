## **Vision Transformer (ViT) 模型架构**

ViT（Vision Transformer）由 **Google Research** 提出，是一种基于 Transformer 的计算机视觉模型，摒弃了传统 CNN 结构，直接对图像进行 Transformer 处理。其核心思想是将 **图像切分为固定大小的 Patch（块），然后将这些 Patch 视为序列输入 Transformer**。

---

## **ViT 主要架构**
ViT 的架构可以分为以下几个关键部分：

### **1. 图像切分（Patch Embedding）**
- 原始输入图像大小为 \( (H, W, C) \)，其中 \( H \) 和 \( W \) 是高度和宽度，\( C \) 是通道数（例如 RGB 图像 \( C=3 \)）。
- 该图像被划分成 **固定大小的 Patch（块）**，每个 Patch 的大小为 \( (P, P, C) \)。
- 这样，一个图像会被分成 \( N = \frac{HW}{P^2} \) 个 Patch，每个 Patch 作为一个 Token 处理。
- 这些 Patch 被展平，并通过一个 **可训练的线性投影** 映射到 **D 维向量** 作为 Transformer 的输入。

  $$ x_p = \text{Linear}(\text{Flatten}(x_{p}))$$

- 最终，每个 Patch 变为一个 **\( D \) 维的向量**，组成一个 \( N \times D \) 的矩阵。

### **2. 添加 CLS Token**
- 类似于 NLP 任务中的 **[CLS] Token**，ViT 在所有 Patch 之前添加一个 **特殊的 learnable CLS Token**，用于最终分类任务。

### **3. 位置编码（Positional Encoding）**
- 因为 Transformer 结构本身 **不具备卷积网络的局部归纳性**，所以需要显式引入 **位置编码** 来提供空间信息。
- 位置编码 \( P \)（Positional Encoding）可以是 **可训练参数** 或 **固定编码（如正弦位置编码）**。

  
  $$ Z_0 = [x_{\text{class}}; x_p^1 E; x_p^2 E; ...; x_p^N E] + P $$
  

### **4. Transformer Encoder**
ViT 的核心部分是 **标准的 Transformer Encoder**（与 BERT 类似），包含：

- Multi-Head Self Attention（MHSA）计算每个 Patch 之间的注意力关系：
  
  $$\text{Attention}(Q, K, V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}}) V $$

  - 其中，\( Q, K, V \) 是由输入投影得到的 **Query, Key, Value** 矩阵。
  
- Layer Normalization（LN）:先进行 **LayerNorm** 归一化，再进入 MLP 层。

- MLP（Feed Forward Network, FFN）:由两层全连接层 + GELU 激活函数组成：$text{MLP}(x) = \max(0, xW_1 + b_1) W_2 + b_2$
  
- **残差连接（Residual Connection）**
  - 在 Self-Attention 和 MLP 之后都使用残差连接：
  
  
  $Z'_l = \text{LayerNorm}(Z_{l-1} + \text{MSA}(Z_{l-1}))$
  
  $Z_l = \text{LayerNorm}(Z'_l + \text{MLP}(Z'_l))$


### **5. 分类头（MLP Head）**
- 只取 **CLS Token** 的最终表示进行分类：
  
  $y = \text{MLP}(\text{CLS Token})$
  
- 用于分类任务（如 ImageNet 分类）。

---

## **总结**

ViT 通过 **切分 Patch -> Transformer Encoder -> 分类**，直接用 Transformer 处理视觉任务，**摒弃 CNN 结构**。其核心创新点在于：
1. **图像 Patch 切分** 代替 CNN 的卷积特征提取
2. **Transformer Self-Attention** 代替 CNN 的局部感受野
3. **使用 CLS Token 进行分类**
4. **位置编码** 弥补 Transformer 缺乏空间信息的缺陷

ViT 在 **大规模数据训练（如 JFT-300M）** 下能超越 CNN，成为深度学习视觉任务的新方向。
