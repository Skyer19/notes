## 欠拟合（Underfitting）
### 定义
模型过于简单，无法捕捉训练数据中的模式，表现为：

- 训练集误差高
- 验证集误差也高

### 可能原因

- 模型容量太小（例如线性模型拟合复杂数据）
- 特征不充分（缺乏高阶特征）
- 训练不充分（epoch 太少、学习率过高）
- 正则化过强

### 解决办法

- 增加网络层数或宽度
- 减少正则化强度
- 训练更久、使用较小学习率
- 提取更丰富特征

## 过拟合（Overfitting）
### 定义
模型过于复杂，在训练集上表现良好，但泛化能力差，表现为：

- 训练集误差低
- 验证集误差高

### 可能原因

- 模型过于复杂（层数、参数太多）
- 数据量太小
- 噪声数据过多
- 训练轮次太多（epoch 过多）

### 解决办法

- 尝试 Dropout（如 0.1 - 0.5）
- 使用 weight_decay（L2正则）
- 增加数据、打乱数据
- 使用较小的模型
- Early Stopping

### *正则化
基本思想：在原始的损失函数上加一个惩罚项（penalty term），鼓励模型参数保持小、稀疏或平滑

#### L1 正则化
$$
L(w) = L_{\text{data}}(w) + \lambda \sum_{i=1}^{n} |w_i|
$$

#### L2 正则化
$$
L(w) = L_{\text{data}}(w) + \lambda \sum_{i=1}^{n} w_i^2
$$

对于回归问题，设数据损失为均方误差（MSE）：


L1 损失函数
$$
L(w) = \frac{1}{N} \sum_{j=1}^{N} (y_j - x_j^\top w)^2 + \lambda \sum_{i=1}^{n} |w_i|
$$

L1 梯度
$$
\nabla_w L(w) = -\frac{2}{N} X^\top (y - Xw) + \lambda \cdot \text{sign}(w)
$$

$$
\text{sign}(w_i) = 
\begin{cases}
\;\;\;\;1 & \text{if } w_i > 0 \\
-1 & \text{if } w_i < 0 \\
\in [-1, 1] & \text{if } w_i = 0
\end{cases}
$$


L2 损失函数
$$
L(w) = \frac{1}{N} \sum_{j=1}^{N} (y_j - x_j^\top w)^2 + \lambda \sum_{i=1}^{n} w_i^2
$$

L2 梯度
$$
\nabla_w L(w) = -\frac{2}{N} X^\top (y - Xw) + 2\lambda w
$$