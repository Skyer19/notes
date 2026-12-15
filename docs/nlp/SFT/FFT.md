## 介绍

**方法简介**：在预训练模型的全部参数上进行反向传播和更新。

- 针对特定的输入-输出对做有监督训练（Supervised training for particular input-output pairs）。
- 在模型顶部加一层新层，再针对目标任务微调（Put a new layer on top and fine-tune the model for a desired task）。

**优点**：  

  - 能够充分利用预训练模型的潜能，对目标任务进行最完整的适配。  
  - 对模型的灵活性最好，各层参数都能根据新任务得到优化。  

**缺点**：  

  - 参数规模大的模型在微调时需要的计算资源和显存非常可观。  
  - 微调时间长，存储成本也很高（需要存储一个完整的微调后模型副本）。  

**适用场景**：对算力和存储有足够支持的情况下，需要在单一或较少任务上达到最优性能。


## 标准全微调（Vanilla Full Fine-tuning）

方法简介：直接加载预训练模型，对其所有参数进行反向传播和梯度更新。

##  带学习率调度的全微调（Full Fine-tuning with LR Scheduling）

- 方法简介：对不同层设置不同的学习率（Layer-wise Learning Rate Decay, LLRD）
- 实现方式：模型越靠近输入层，学习率越小；靠近输出层的学习率较大。


## 带正则化的全微调


## 全微调 + 冷启动冻结策略（Gradual Unfreezing）

方法简介：

- 一开始只微调顶层（例如最后一层或最后几层）
- 随着训练进行逐步解冻更底层的层


## 带差异性优化器设置（Discriminative Fine-tuning）
方法简介：

- 对模型不同模块应用不同的优化器超参数，如 adam 用于高层、sgd 用于低层
- 不同层设置不同的 weight decay 和 beta 值

## 使用梯度裁剪（Gradient Clipping）

- 防止训练中梯度爆炸
- 保证模型收敛稳定性