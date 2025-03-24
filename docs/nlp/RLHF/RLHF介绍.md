## 定义

"RLHF" 通常指的是 Reinforcement Learning from Human Feedback，即“来自人类反馈的强化学习”。

这是近年来在训练像我这样的语言模型（例如 GPT 系列）中非常关键的一种技术。它的核心思想是：让模型更符合人类的期望，不仅仅追求语言的流畅性或任务完成率，还要考虑人类偏好，比如回答是否有帮助、是否安全、是否有害等

## 简要流程：
- 预训练（Pretraining）：首先用海量互联网文本做“自监督”预训练，让模型具备语言理解与生成能力。
- 监督微调（Supervised Fine-Tuning）：人类标注者编写一些高质量问答对，用这些数据进一步微调模型，让它学会更好地对话。
- 收集人类反馈（Human Feedback Collection）：给定一个提示（prompt），模型生成多个回答，让人类评审员对它们进行排序或评分。
- 训练奖励模型（Reward Model）：用这些评分数据训练一个“奖励模型”，这个模型可以判断某个回答的好坏程度。
- 强化学习（PPO）：使用策略优化算法（如 Proximal Policy Optimization，PPO），在奖励模型的指导下对原模型做强化学习调整

## 强化学习

### 基本组成

- actor：即policy gradient要学习的对象, 是我们可以控制的部分
- 环境 environment：给定的，无法控制
- 回报函数 reward function：无法控制
- Policy of actor $\pi$: Policy 可以理解为一个包含参数 $\theta$ 的神经网络，该网络将观察到的变量作为模型的输入，基于概率输出对应的行动action
- Episode: 从开始到结束的一个完整的回合
- actor的目标: 最大化总收益reward
- Trajectory $\tau$: 行动action和状态state的序列

### 策略分类
- On-policy 策略：每更新一次参数都需要进行重新的采样。举个下棋的例子，通过自己下棋来不断提升自己的棋艺
- Off-policy 策略：想要训练的agent和与环境进行交互的agent不是同一个agent，简单来说，就是拿别人的经验来训练自己。举个下棋的例子，通过看别人下棋来提升自己
