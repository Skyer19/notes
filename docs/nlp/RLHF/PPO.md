## Motivation

在传统策略梯度（PG）方法中，每次更新策略参数$\theta$后：

- 要重新与环境交互采集数据；
- 然后用这批新数据训练网络，旧数据就被丢弃。

## 想法

0点时：我与环境进行互动，收集了很多数据。然后利用数据更新我的策略，此时我成为1点的我。当我被更新后，理论上，1点的我再次与环境互动，收集数据，然后把我更新到2点，然后这样往复迭代。

但是如果我仍然想继续0点的我收集的数据来进行更新。因为这些数据是0点的我（而不是1点的我）所收集的。所以，我要对这些数据做一些重要性重采样，让这些数据看起来像是1点的我所收集的。

## 更新策略的网络参数

### 策略参数 

- **含义**：当前策略（policy network）的参数 $\theta$，定义智能体在状态 \( s \) 下选择动作 \( a \) 的概率分布：  
  $$
  \pi_\theta(a|s)
  $$
- **作用**：用于与环境交互，收集一批样本数据（状态、动作、奖励等），并参与优化过程。
- **更新频率**：**每次迭代都更新**，通过最大化 PPO 的目标函数进行。


### 策略参数副本 

- **含义**：$\theta'$是策略参数 \( \theta \) 的旧版本，也称为“行为策略”或“旧策略”。
- **作用**：用于重要性采样比率的计算，并用于 PPO 的裁剪目标函数中限制策略更新幅度。

 $$
  r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta'}(a_t|s_t)}
 $$

  
- **更新频率**：**每轮策略更新完成后**，将当前策略参数复制为新一轮的旧策略。


### 评价网络参数

- **含义**：$\phi$用于估计状态值函数 \( V_\phi(s) \) 的参数，属于 value network。

**作用**：

- 为每个状态提供值估计；
- 用于计算优势函数 \( \hat{A}_t \)，辅助策略梯度优化；
- 通常最小化均方误差损失来更新：

 $$
    L_V(\phi) = \frac{1}{2} (V_\phi(s_t) - R_t)^2
 $$

- **更新频率**：**每次迭代都更新**，与策略网络同时优化。

---

## 流程

### 策略梯度方法

在强化学习中，智能体通过策略 \( \pi_\theta(a|s) \) 与环境交互，目标是最大化期望回报：

\[
R(\theta) = \mathbb{E}_{\tau \sim p_\theta} \left[ R(\tau) \right] = \sum_{\tau}R(\tau) \nabla  P_{\theta}(\tau)
\]

其中，\( \tau \) 表示轨迹，\( R(\tau) \) 是轨迹的累积回报。策略梯度定理指出，策略参数的梯度为：

\[
\nabla_\theta R(\theta) = \mathbb{E}_{\tau \sim p_\theta} \left[ \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t|s_t) R_t \right] 
\]

\[
=> \nabla_\theta R(\theta) = \mathbb{E}_{\pi_{\theta}} \left[ \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t|s_t) R_t \right] 
\]

其中，\( R_t \) 是从时间步 \( t \) 开始的折扣回报。



### 重要性采样

在策略优化中，可能需要使用旧策略 \( \pi_{\theta'} \) 采样数据来估计新策略 \( \pi_\theta \) 的期望。为此，引入重要性采样比率，衡量新策略相对旧策略在同样状态$a_t$下采取动作$s_t$的倾向变化

\[
r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta'}(a_t|s_t)}
\]

利用该比率，可以调整旧策略下的期望以估计新策略的期望:

- 如果$r_t(\theta)>1$，说明新策略更倾向于这个动作；
- 如果 $r_t(\theta)<1$，说明新策略对这个动作不太“满意”；
- 如果 $r_t(\theta)=1$，说明新旧策略对这个动作的看法一样。


### PPO 的目标函数

#### PPO-Clip

PPO 通过引入裁剪机制，限制策略更新的幅度。其目标函数为：

\[
L^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min \left( r_t(\theta) \hat{A}_t,\ \text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon)\hat{A}_t \right) \right]
\]

其中，\( \hat{A}_t \) 是优势函数的估计，\( \epsilon \) 是超参数，通常取 0.1 到 0.3。裁剪操作确保 \( r_t(\theta) \) 在 \( [1 - \epsilon, 1 + \epsilon] \) 范围内，防止策略更新过大。

对于 \( \hat{A}_t > 0 \)（好动作）：

- 如果 \( r_t > 1 + \epsilon \)：说明新策略太偏爱该动作；
- clip 限制增长，防止策略过快地强化某个动作导致策略崩。


对于 \( \hat{A}_t < 0 \)（差动作）：

- 如果 \( r_t < 1 - \epsilon \)：说明新策略急于丢弃该动作；
- clip 限制收缩，保证策略不过于迅速地“放弃”某些动作。

---

优势函数估计

优势函数 \( A(s_t, a_t) \) 衡量动作相对于平均策略的优劣。常用的广义优势估计（GAE）计算优势函数：

\[
\hat{A}_t = \delta_t + (\gamma \lambda) \delta_{t+1} + \dots + (\gamma \lambda)^{T-t+1} \delta_{T-1}
\]

其中，\( \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t) \)，\( \gamma \) 是折扣因子，\( \lambda \) 控制偏差与方差的权衡。

---

PPO-Clip中的网络参数

- $\theta$
- $\theta'$
- $\phi$：优势函数中拟合$V^\pi(s_t)$



#### PPO-KL

目标函数如下：

$$
L^{\text{KL}}(\theta) = \mathbb{E}_t \left[ r_t(\theta) \hat{A}_t - \beta \cdot D_{\text{KL}}\left[\pi_{\theta_{\text{old}}}(\cdot|s_t) \,\|\, \pi_\theta(\cdot|s_t)\right] \right]
$$

其中：

- \( r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{\text{old}}}(a_t | s_t)} \)：策略概率比
- \( \hat{A}_t \)：优势函数
- \( D_{\text{KL}}[\cdot \| \cdot] \)：当前策略与旧策略之间的 KL 散度
- \( \beta \)：KL 惩罚系数（超参数）

直观解释:

- 第一个项：鼓励根据优势函数来调整策略（类似策略梯度）
- 第二个项：惩罚新策略偏离旧策略太远，控制策略更新幅度