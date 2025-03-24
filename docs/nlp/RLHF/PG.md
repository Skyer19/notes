## 策略梯度定理
在PG算法中，我们的Agent又被称为Actor

Actor对于一个特定的任务，都有:

- 策略 $\pi$: 通常用一个神经网络表示，其参数为θ
- eposide: 从一个特定的状态state出发，一直到任务的结束，被称为一个完整的eposide，
- 在eposide中的每一步，我们都能获得一个奖励 $r$，一个完整的任务所获得的最终奖励被称为$R$

序列 $\tau$ 所获得的奖励为每个阶段所得到的奖励的和，称为 $R(\tau)$。
因此，在Actor的策略为 $\pi$ 的情况下，所能获得的期望奖励为:

$$
\bar{R}_\theta = \sum_{\tau}R(\tau)P_{\theta}(π)
$$

我们的期望是调整Actor的策略 $\pi$，使得期望奖励最大化，即增大奖励大的策略动作出现的概率，减小奖励小的策略动作出现的概率


使用梯度提升的方法更新我们的网络参数θ:

$$
\nabla \bar{R}_\theta = \sum_{\tau}R(\tau) \nabla  P_{\theta}(π)
$$

$$
=> \nabla \bar{R}_\theta = \mathbb{E}_{\tau \sim p_\theta(\tau)} \left[ R(\tau) \nabla_\theta \log p_\theta(\tau) \right] = \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau_n) \nabla_\theta \log \pi_\theta(a_t^n \mid s_t^n)
$$

- 令 $\tau$ 表示一个轨迹（trajectory），即一连串的状态-动作对：$\tau = \{ (s_1, a_1), (s_2, a_2), \dots, (s_T, a_T) \}$
- $p_\theta(\tau)$ 表示在当前策略参数 $\theta$ 下生成该轨迹 $\tau$ 的概率。
- $R(\tau)$ 表示整条轨迹的累计回报（可以是总奖励或折扣累计奖励）。
- $\pi_\theta(a_t^n \mid s_t^n)$ 表示策略在状态 $s_t^n$ 下选择动作 $a_t^n$ 的概率。

## 策略梯度定理流程

### REINFORCE 算法的基本形式

- 首先给定 Policy $\pi$
- 采集数据: 在给定当前策略 $\pi_\theta$ 的情况下，智能体在环境中执行若干条轨迹 $\tau_1, \tau_2, \dots, \tau_N$，以收集数据。

    - 每条轨迹 $\tau_i$ 由一系列状态-动作对组成，例如：$\tau_1 : (s_1^1, a_1^1), (s_2^1, a_2^1), \dots \quad \text{with return } R(\tau_1)$
    - 其中 $(s_t^i, a_t^i)$ 表示第 $i$ 条轨迹中第 $t$ 步的状态和动作，$R(\tau_i)$ 表示轨迹 $\tau_i$ 的累计回报。

- 更新参数: $\theta \leftarrow \theta + \eta \nabla \bar{R}(\theta)$

    - 其中策略梯度的估计为：
$$
\nabla \bar{R}(\theta) = \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau_n) \nabla_\theta \log \pi_\theta(a_t^n \mid s_t^n)
$$
    - $N$ 是采样的轨迹数量；$T_n$ 是第 $n$ 条轨迹 $\tau_n$ 的步数；$\pi_\theta(a_t^n \mid s_t^n)$ 表示策略在状态 $s_t^n$ 下选择动作 $a_t^n$ 的概率；$R(\tau_n)$ 是整条轨迹 $\tau_n$ 的累计回报；

- 根据更新后的策略再采集数据
- 循环进行

### 改进：使用 baseline

基本思想就是增大奖励大的策略动作出现的概率，减小奖励小的策略动作出现的概率。但是当奖励的设计不够好的时候，这个思路就会有问题。极端一点的是：无论采取任何动作，都能获得正的奖励。但是这样，对于那些没有采样到的动作，在公式中这些动作策略就体现为0奖励。则可能没被采样到的更好的动作产生的概率就越来越小，使得最后，好的动作反而都被舍弃了。这当然是不对的。于是我们引入一个基线，让奖励有正有负。

$$
\nabla \bar{R}(\theta) = \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} (R(\tau_n)-b) \nabla_\theta \log \pi_\theta(a_t^n \mid s_t^n)
$$

- 一种很直觉的想法是：我们随机采样 N 次，将这 N 次采样结果的得分「求均值」并作为 baseline，即$b = E[R(\tau_n)]$，但这个方法的缺陷也很明显，只有当 N 足够大时，方差才能足够小。
- PPO 的处理方式是：使用一个神经网络 Critic 去拟合这个均值（而不是直接叠加），从而减小方差。
- ReMax 的处理方式是：使用「当前策略」认为最好的行为来当作 baseline 值。
  

### 改进：引入折扣因子

将总回报替换为从当前时间步开始的累计回报：
$$
R_t^n = \sum_{t'=t}^{T_n} r_{t'}^n
$$

- \( R_t^n \)：第 \( n \) 条轨迹中，从时间步 \( t \) 开始的累计回报
- \( T_n \)：第 \( n \) 条轨迹的终止时间
- \( r_{t'}^n \)：时间步 \( t' \) 的即时奖励

为了更贴合实际应用（例如未来越远的不确定性越高），我们通常引入折扣因子 \( \gamma \in (0, 1] \)，用于降低未来奖励的权重：

\[
R_t^n = \sum_{t' = t}^{T_n} \gamma^{t' - t} * r_{t'}^n
\]

折扣因子 \( \gamma^{t' - t} \)：随着时间差 \( t' - t \) 增大，对奖励的权重逐渐减小。

这种方式强调“越早越好”的奖励，更符合许多现实决策问题。

于是梯度变为：

$$
\nabla_\theta \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \left( R_t^n - b \right) \nabla_\theta \log \pi_\theta(a_t^n | s_t^n)
$$



### 改进：使用 Advantage Function（优势函数）

原因：之前用的方法，对于同一个采样序列中的数据点，我们使用相同的奖励,这样的做法实在有点粗糙，因为：

- 它忽略了动作与奖励之间的时间关联性
- 对轨迹中的每一个时间步，奖励信号是一样的，导致梯度估计不精确
- 对于强化学习中的时序决策问题来说，这种做法的信息利用率非常低


定义优势函数为：
$$
A^\theta(s_t, a_t) = Q^\pi(s_t, a_t) - V^\pi(s_t)
$$

$$
=> A^\theta(s_t, a_t) = R^\pi_t - V^\pi(s_t)
$$

其中：

- $Q^\pi(s_t, a_t)$：表示在状态 $s_t$ 下采取动作 $a_t$ 后，按照策略 $\pi$ 所能获得的期望回报；
- $V^\pi(s_t)$：表示在状态 $s_t$ 下，按照策略 $\pi$ 执行的 **平均期望回报**；
    - 在 Actor-Critic 架构中，Critic 模块通常就是去拟合 $V^\pi(s_t)$

- 二者的差值被称为 **优势函数（Advantage Function）**：衡量在当前状态下，采取某个动作相较于平均策略行为到底“好”多少。

策略梯度变为：

$$
\nabla_\theta \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A^\theta(s_t^n, a_t^n) \nabla_\theta \log \pi_\theta(a_t^n | s_t^n)
$$

优势函数+引入折扣因子：

$$
A_t^n \approx \sum_{t'=t}^{T_n} \gamma^{t'-t} * r_{t'}^n - V(s_t^n)
$$
