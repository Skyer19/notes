## 定义

"RLHF" 通常指的是 Reinforcement Learning from Human Feedback，即“来自人类反馈的强化学习”。

这是近年来在训练像我这样的语言模型（例如 GPT 系列）中非常关键的一种技术。它的核心思想是：让模型更符合人类的期望，不仅仅追求语言的流畅性或任务完成率，还要考虑人类偏好，比如回答是否有帮助、是否安全、是否有害等

## 简要流程：
- 预训练（Pretraining）：首先用海量互联网文本做“自监督”预训练，让模型具备语言理解与生成能力。
- 监督微调（Supervised Fine-Tuning）：人类标注者编写一些高质量问答对，用这些数据进一步微调模型，让它学会更好地对话。
- 收集人类反馈（Human Feedback Collection）：给定一个提示（prompt），模型生成多个回答，让人类评审员对它们进行排序或评分。
- 训练奖励模型（Reward Model）：用这些评分数据训练一个“奖励模型”，这个模型可以判断某个回答的好坏程度。
- 强化学习（PPO）：使用策略优化算法（如 Proximal Policy Optimization，PPO），在奖励模型的指导下对原模型做强化学习调整

## PPO算法


## DPO算法


## GRPO算法

Group Relative Policy Optimazition