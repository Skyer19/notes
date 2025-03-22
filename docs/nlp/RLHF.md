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

- actor (即policy gradient要学习的对象, 是我们可以控制的部分)
- 环境 environment (给定的，无法控制)
- 回报函数 reward function (无法控制)

- Policy of actor $\pi$: Policy 可以理解为一个包含参数 $\theta$ 的神经网络，该网络将观察到的变量作为模型的输入，基于概率输出对应的行动action
- Episode: 从开始到结束的一个完整的回合
- actor的目标: 最大化总收益reward
- Trajectory τ: 行动action和状态state的序列

### Policy Gradient(策略梯度)
在PG算法中，我们的Agent又被称为Actor

Actor对于一个特定的任务，都有:

- 策略π: 通常用一个神经网络表示，其参数为θ
- eposide: 从一个特定的状态state出发，一直到任务的结束，被称为一个完整的eposide，
- 在eposide中的每一步，我们都能获得一个奖励r，一个完整的任务所获得的最终奖励被称为R

序列τ所获得的奖励为每个阶段所得到的奖励的和，称为R(τ)。因此，在Actor的策略为π的情况下，所能获得的期望奖励为:

$$
\nabla \bar{R}_\theta = \sum_{π}R(π)P_{\theta}(π)
$$

我们的期望是调整Actor的策略π，使得期望奖励最大化，即使用梯度提升的方法更新我们的网络参数θ:

$$
\nabla \bar{R}_\theta = \sum_{π}R(π) \nabla  P_{\theta}(π)
$$

$$
=> \nabla \bar{R}_\theta = \mathbb{E}_{\tau \sim p_\theta(\tau)} \left[ R(\tau) \nabla_\theta \log p_\theta(\tau) \right] = \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau_n) \nabla_\theta \log \pi_\theta(a_t^n \mid s_t^n)
$$

- 令 $\tau$ 表示一个轨迹（trajectory），即一连串的状态-动作对：$\tau = \{ (s_1, a_1), (s_2, a_2), \dots, (s_T, a_T) \}$
- $p_\theta(\tau)$ 表示在当前策略参数 $\theta$ 下生成该轨迹 $\tau$ 的概率。
- $R(\tau)$ 表示整条轨迹的累计回报（可以是总奖励或折扣累计奖励）。

### Policy Gradient 流程

#### REINFORCE 算法的基本形式

- 首先给定 Policy $\pi$
- 采集数据: 在给定当前策略 $\pi_\theta$ 的情况下，智能体在环境中执行若干条轨迹 $\tau_1, \tau_2, \dots, \tau_N$，以收集数据。

    - 每条轨迹 $\tau_i$ 由一系列状态-动作对组成，例如：$\tau_1 : (s_1^1, a_1^1), (s_2^1, a_2^1), \dots \quad \text{with return } R(\tau_1)$
    - 其中 $(s_t^i, a_t^i)$ 表示第 $i$ 条轨迹中第 $t$ 步的状态和动作，$R(\tau_i)$ 表示轨迹 $\tau_i$ 的累计回报。

- 更新参数: $\theta \leftarrow \theta + \eta \nabla \bar{R}(\theta)$

    - 其中策略梯度的估计为：$\nabla \bar{R}(\theta) = \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau_n) \nabla_\theta \log \pi_\theta(a_t^n \mid s_t^n)$
    - $N$ 是采样的轨迹数量；$T_n$ 是第 $n$ 条轨迹 $\tau_n$ 的步数；$\pi_\theta(a_t^n \mid s_t^n)$ 表示策略在状态 $s_t^n$ 下选择动作 $a_t^n$ 的概率；$R(\tau_n)$ 是整条轨迹 $\tau_n$ 的累计回报；

- 根据更新后的策略再采集数据
- 循环进行

#### 改进：使用 baseline

$$
\nabla \bar{R}(\theta) = \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} (R(\tau_n)-b) \nabla_\theta \log \pi_\theta(a_t^n \mid s_t^n)
$$

- 一种很直觉的想法是：我们随机采样 N 次，将这 N 次采样结果的得分「求均值」并作为 baseline，即$b = E[R(\tau_n)]$，但这个方法的缺陷也很明显，只有当 N 足够大时，方差才能足够小。
- PPO 的处理方式是：使用一个神经网络 Critic 去拟合这个均值（而不是直接叠加），从而减小方差。
- ReMax 的处理方式是：使用「当前策略」认为最好的行为来当作 baseline 值。
  

#### 改进：引入折扣因子

将总回报替换为从当前时间步开始的累计回报：
$$
R_t^n = \sum_{t'=t}^{T_n} r_{t'}^n
$$

进一步加入折扣因子 $\gamma$ 后变为：
$$
R_t^n = \sum_{t'=t}^{T_n} \gamma^{t'-t} r_{t'}^n
$$

于是梯度变为：

$$
\nabla_\theta \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \left( R_t^n - b \right) \nabla_\theta \log \pi_\theta(a_t^n | s_t^n)
$$








#### 改进：使用 Advantage Function（优势函数）


定义优势函数为：
$$
A^\theta(s_t, a_t) = Q^\pi(s_t, a_t) - V^\pi(s_t)
$$

其中：

- $Q^\pi(s_t, a_t)$：表示在状态 $s_t$ 下采取动作 $a_t$ 后，按照策略 $\pi$ 所能获得的期望回报；
- $V^\pi(s_t)$：表示在状态 $s_t$ 下，按照策略 $\pi$ 执行的平均期望回报；
- 二者的差值被称为 **优势函数（Advantage Function）**：衡量在当前状态下，采取某个动作相较于平均策略行为到底“好”多少。

策略梯度变为：

$$
\nabla_\theta \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A^\theta(s_t^n, a_t^n) \nabla_\theta \log \pi_\theta(a_t^n | s_t^n)
$$

优势函数近似为带折扣的回报减去状态值函数：

$$
A_t^n \approx \sum_{t'=t}^{T_n} \gamma^{t'-t} r_{t'}^n - V(s_t^n)
$$



## PPO算法


## DPO算法


## GRPO算法

Group Relative Policy Optimazition