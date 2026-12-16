## 介绍

LLaMA 是一个 自回归（Autoregressive）Transformer，专门用于 因果语言建模（Causal Language Modeling, CLM）。它遵循 Decoder-only 结构，与 OpenAI 的 GPT 系列类似。

## 基本组成

<pre>
输入 Token → Token Embedding → N 层 Transformer Block → Final Norm → Linear Projection → 输出概率分布
</pre>

每个 Transformer Block 包含：

- 自注意力层（Self-Attention）
- 残差连接（Residual）
- 前馈网络（MLP Feed Forward）
- 层归一化（LayerNorm）

基于 Transformer 架构，细节优化如下：

- 不使用 Alibi（Attention with Linear Biases），也不使用绝对位置编码，使用RoPE 相对位置编码（Rotary Positional Embedding）
- SwiGLU 激活函数（相比 ReLU 更平滑）
- 使用 RMSNorm（LLaMA2）
- FlashAttention 支持（训练推理更快）
- Pre-normalization LayerNorm（LayerNorm 放在 Attention 和 FFN 之前）


## 结构细节（以 LLaMA 2 为例）

<pre>
Input Token
   ↓
Token Embedding
   ↓
+-----------------------------+
|     Transformer Block (N 次)|
|  ┌───────────────────────┐ |
|  │ RMSNorm               │ |
|  │ ↓                     │ |
|  │ Multi-head Attention  │ |
|  │ ↓                     │ |
|  │ Residual Add          │ |
|  │ ↓                     │ |
|  │ RMSNorm               │ |
|  │ ↓                     │ |
|  │ MLP (SwiGLU)          │ |
|  │ ↓                     │ |
|  │ Residual Add          │ |
|  └───────────────────────┘ |
+-----------------------------+
   ↓
Final RMSNorm
   ↓
Linear Projection (to vocab size)
   ↓
Softmax → Output token probs
</pre>

### 1. Token Embedding

- 使用 **BPE（Byte Pair Encoding）** tokenizer（32K 词表）  
- 将 token 映射成 d 维向量（如 4096 for LLaMA 13B）

---

### 2. 位置编码：RoPE（Rotary Positional Embedding）

- 替代绝对位置编码  
- 使用复数旋转方式，把位置嵌入编码到 Q/K 中  
- **优势：**支持推理时扩展上下文长度（如超 4K tokens）

---

### 3. Self-Attention 层

QKV 计算公式：

```
Q = XW^Q
K = XW^K
V = XW^V
```

Attention 输出公式：

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

说明：

- 使用 **多头注意力（Multi-head Attention）**
- 支持 **Flash Attention**（用于加速推理）
- 使用 **Masked Attention**（仅看过去 token）

---

### 4. 前馈网络：SwiGLU 变种 MLP

不像 GPT-2 使用 ReLU，LLaMA 使用更强的 **SwiGLU 激活函数**，结构如下：

```
MLP(x) = (xW₁) ⊙ SiLU(xW₂) W₃
```

> Swish+GLU 融合，带来更平滑的梯度和更好的训练表现

---

### 5. LayerNorm 与 RMSNorm

- LLaMA 1：使用 Pre-LayerNorm（LayerNorm 放在 Attention 和 MLP 前）  
- LLaMA 2：改为 **RMSNorm**，更快、更稳定，占用更少内存

RMSNorm 公式：

```
RMSNorm(x) = x / RMS(x) * w
```

> RMS 比 LayerNorm 更轻量（不需要计算均值）

---

### 6. 残差连接（Residual Add）

Transformer 每个子层都加 Residual：

```
x = x + Attention(x)
x = x + MLP(x)
```

---

### 7. 输出层：Linear Projection + Softmax

- 将最后一层的输出向量映射回词表维度（32K）
- 然后使用 Softmax 得到概率分布

