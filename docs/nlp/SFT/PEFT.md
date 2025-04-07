## 参数高效微调（Parameter-Efficient Fine-Tuning）- PEFT

随着模型规模不断增大，全参数微调的成本越来越高，一些「参数高效微调」方法应运而生，常见手段包括：

| 方法 | 训练参数量 | 推理额外开销 | 适用场景 |
|------|---------|---------|---------|
| **Adapter** | 中等 | 额外计算 `Adapter` 层 | 任务泛化，需较强适应能力 |
| **LoRA** | 极小 | 额外计算 `W + \Delta W` | 适用于大模型，多任务切换快 |
| **Prefix Tuning** | 最小 | 额外计算前缀注意力 | 适用于少量任务，不改模型参数 |
| **BitFit** | 极少（仅偏置项） | 低 | 训练高效，存储占用低 |

选择指南

- **适合多任务、需要独立适配不同任务** → 选择 **Adapter**
- **适合大模型、节省存储和计算资源** → 选择 **LoRA**
- **适合最小计算开销、只改输入形式** → 选择 **Prefix Tuning**

### 2.1 Adapter

#### 基本原理
**Adapter** 通过在预训练模型的各层之间插入一个小型的神经网络模块（Adapter 模块），使其适应特定任务，而不改变原始模型的参数。

![这是图片](./img/Adapter.jpeg){ width="700" }

#### 详细结构
- 适用于 Transformer 架构，每一层添加 Adapter 模块。
- Adapter 结构通常包含一个 **降维-扩维** 的瓶颈结构（bottleneck）：
  

 $h_{down} = \text{ReLU}(W_{down} \cdot h_{input})$

  $h_{up} = W_{up} \cdot h_{down}$

  $h_{output} = h_{input} + h_{up}$

- 其中：
  - `W_down` 降维矩阵，减少计算量。
  - `W_up` 扩展回原始维度。
  - `ReLU` 激活函数。

#### 优势与缺点
**优点：**

- 仅训练 Adapter 模块，原模型参数冻结，节省资源。
- 适用于多任务，只需加载不同 Adapter 即可切换任务。

**缺点：**

- 推理时增加额外计算量。
- 任务适配受限，某些极端任务可能不够灵活。

### 2.2 LoRA（Low-Rank Adaptation）

#### 基本原理
**LoRA** 通过对 Transformer 关键权重矩阵（如 $W_q$, $W_v$）的增量进行 **低秩矩阵分解**，减少需要训练的参数量。

![这是图片](./img/LoRA.jpeg){ width="300" }

#### 详细结构

- 选择需要调整的权重矩阵 $W \in \mathbb{R}^{d \times d}$。
- 仅训练低秩矩阵 $B \in \mathbb{R}^{d \times r}$ 和 $A \in \mathbb{R}^{r \times d}$（$r << d$）。"秩"（rank, r)
- 计算增量更新量：
  
$$\Delta W = BA$$

- 最终推理时使用：
  
$$W' = W + \Delta W$$

$$h = Wx + \Delta Wx = Wx + B(Ax), x \in \mathbb{R}^{d \times 1}$$

#### LoRA 的训练方式

低秩矩阵初始化：

- $A \in \mathbb{R}^{r \times d}$: 高斯初始化 => 为了确保输入能被有效地投影到低维空间，并保持良好的梯度传播 （就像普通神经网络中第一层权重的初始化一样）
- $B \in \mathbb{R}^{d \times r}$: 0 => 为了在训练开始时不干扰主模型输出，使 LoRA 模块一开始“透明”，仅在训练中逐步学习到任务相关的信息

原因：

A和B的作用：

- $A \in \mathbb{R}^{r \times d}$：降维矩阵，从原始的高维输入中抽取压缩特征，$Ax \in \mathbb{R}^{r \times 1}$
- $B \in \mathbb{R}^{d \times r}$：升维矩阵, 将前面低维向量还原回原始输出维度，$B(Ax) \in \mathbb{R}^{d \times 1}$

> 在 LoRA 中，如果将 $A$ 初始化为 0 而 $B$ 随机初始化，会导致前向计算中 $A x = 0$，从而 $\Delta y = 0$ => 梯度无法有效传到 $A$ 和 $B$，模型无法启动训练。而正常的策略（$A$ 高斯初始化，$B$ 初始化为 0）虽然一开始 LoRA 路径输出为 0，但梯度可以传到 $B$，让其先学习，再逐步激活整个 LoRA 模块。这种初始化策略确保了训练的稳定性与渐进式适应，是 LoRA 成功的核心设计之一。

![这是图片](./img/IMG_1844.jpeg){ width="700" }

在训练过程中：

- 原始权重 $W$ 保持冻结状态，不会被更新。
- 只训练新添加的两个小矩阵 $A$ 和 $B$
-  scaling 系数 $\alpha$: $\Delta W = \frac{\alpha}{ \gamma} BA$， 控制 LoRA 部分对原始输出的影响强度

由于$r << d$,所以新引入的参数量大幅减少，而模型仍然可以有效地适应新任务。
  
#### LoRA 的参数量对比

- 假设原始层为 $d \times d$ => 原始参数量为 $d^2$
- LoRA 增加的参数是：$r \cdot d$ + $d \cdot r$ =$2rd$  

#### 优势与缺点
**优点：**

- 训练参数量极小，适用于大模型（如 GPT、LLaMA）。
- 适用于多任务场景，可快速加载不同的 `\Delta W`。

**缺点：**

- 推理时仍需计算 $W + \Delta W$，增加一定计算量。
- 需要精心选择 $r$，否则影响精度。
    - 较小的 r（如 4、8）意味着更少的可训练参数，适用于轻量级微调。
    - 较大的 r（如 16、32）能提供更强的表示能力，但计算开销会增加。

---

### 2.3 Prefix Tuning / P-Tuning

#### 基本原理
**Prefix Tuning**：
- 通过在 Transformer 的注意力输入处添加 **可训练的前缀向量**，从而影响注意力机制，使模型适应任务。
- 适用于 Few-shot 任务

**P-Tuning** 是 Prefix Tuning 的泛化版本，可以在输入 token 之前插入“软提示（soft prompt）”向量。

![这是图片](./img/Prefix-tuning.jpeg){ width="700" }

#### 详细结构
- 在输入 `X` 前拼接一个 **可训练前缀** $P = (p_1, p_2, ..., p_m)$。
- Transformer 计算注意力时，`P` 作为额外的上下文：
  
$$\text{Input} = [P, X]$$

- 训练时仅更新 `P`，冻结 Transformer 其他参数。

#### 优势与缺点
**优点：**

- 训练参数量极小，仅需更新 `P`，适用于大规模任务适配。
- 易于多任务扩展，不同任务仅需不同的 `P`。

**缺点：**

- 适用于简单任务，复杂任务可能需要更长的 `P` 或额外优化。
- 任务适应性不如 LoRA 和 Adapter。

---

### 2.4 BitFit

核心思想：仅更新神经网络中的偏置（bias）参数，而保持所有权重参数（weights）冻结，具体来说：

- 线性层的偏置项（Bias Terms in Linear Layers）
- LayerNorm 层的偏置项（Bias Terms in LayerNorm）

![这是图片](./img/BitFit.jpeg){ width="700" }

---

### 2.5 Prompt Tuning

Prompt Tuning 在输入层前添加一组可训练的 Prompt Embeddings，它们作为任务提示，与输入文本一起传递给 Transformer 层

冻结模型参数，仅训练 Prompt Embeddings

适用于 Zero-shot / Few-shot 任务

```
# 原始文本
['I', 'really', 'enjoyed', 'the', 'movie', '!']
```

```
# Prompt Tuning 改变输入
[Prompt1] [Prompt2] [Prompt3] ... [PromptN] [I] [really] [enjoyed] [the] [movie] [!]

```

---

## 3. 指令微调（Instruction Fine-Tuning）
- **方法简介**：有监督微调时，给模型提供一些「指令式」数据，即将任务说明（指令）与输入/输出配对进行训练。  
- **特点**：  
  - 可以让模型学会根据自然语言指令来理解和执行任务，而不是仅仅学习输入-输出映射。  
  - 对交互式场景、零/小样本学习等场景有更好的适应性。  
- **常见做法**：如 GPT 系列在 InstructGPT 阶段会使用大量指令数据，对模型进行有监督微调，让模型更好地理解人类提出的问题并产生合乎指令的回答。

---

## 4. 多任务微调（Multi-Task Fine-Tuning）
- **方法简介**：将不同但相关的任务数据融合在一起，对预训练模型进行一次或多次统一微调，使模型同时掌握多种任务。  
- **优点**：  
  - 可能带来跨任务的知识迁移，提升在各个任务上的综合性能。  
  - 避免为每个任务都单独训练一个大模型，节约整体资源。  
- **缺点**：  
  - 多任务间可能存在冲突，难以在同一个模型中兼顾所有任务的性能。  
  - 数据整理和任务权重设置需要小心设计。

---
