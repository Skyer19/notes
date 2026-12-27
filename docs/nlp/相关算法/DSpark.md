# DSpark 技术笔记：原理、部署用法与 MTP 的区别

> 更新日期：2026-12-28  
> 面向：LLM 推理、vLLM / SGLang 部署及性能优化。  
> 图示为本笔记原创绘制；除明确标注论文实测的数据外，其余数值均为教学示例。部署命令来自公开文档或按其配置整理，未在本环境进行 GPU 实跑。

## 1. DSpark 是什么？

**DSpark 是 DeepSeek 与北京大学提出的一种投机解码（Speculative Decoding）框架。** 它优化的是 LLM 的 Decode 阶段，不是新的主模型 Attention 结构，也不是量化算法。

它的两项核心设计：

- **半自回归生成（Semi-autoregressive generation）**：计算量较大的草稿 Backbone 一次性并行预测多个位置，再用低成本的串行 Markov Head 建立块内 Token 依赖。
- **置信度调度验证（Confidence-scheduled verification）**：预测草稿前缀被接受的概率，结合硬件负载动态选择验证长度，减少无效的主模型验证。

因此 DSpark 不仅想让草稿生成得快，还希望草稿的有效长度更长、验证成本更低。[1]

## 2. 为什么投机解码能加速？

通常 LLM 每次执行一次完整 Decode Forward，只能为单个请求生成一个新 Token。投机解码则先让较轻的草稿模块生成若干个候选 Token，然后由主模型并行验证这一串候选。

![图1：投机解码的基本流程](../img/DSpark/01_speculative_decoding.png)

假设草稿给出 4 个候选：A、B、C、D。如果主模型在 C 处首次拒绝，那么 A、B 被接受，C 处由主模型按校正后的规则采样，后续 D 不再保留。如果全部接受，主模型通常还能给出一个额外 Token（bonus token）。

在标准无损投机采样中，设草稿概率为 q(x)，目标概率为 p(x)，候选 x 的接受概率为：

```text
accept_prob(x) = min(1, p(x) / q(x))
```

拒绝时从归一化的 max(p − q, 0) 分布中采样替代 Token。只要正确实现接受/拒绝采样、草稿概率和因果调度，目标模型的输出概率分布不变；这并不保证不同实现或随机种子下逐字输出一致。Greedy 模式通常通过匹配目标模型的 argmax 进行验证。[1]

### 2.1 延迟与吞吐量

一个简化的每 Token 延迟模型：

```text
平均单 Token 延迟 ≈ (T_draft + T_verify) / E[每轮新增输出 Token 数]
```

- T_draft：草稿生成耗时。
- T_verify：目标模型验证耗时。
- 分母：每轮实际提交的输出 Token 数，包含主模型产生的修正或 bonus token。

投机解码的目标不是盲目增大草稿长度 K，而是增加有效输出，同时控制草稿与验证的成本。

## 3. DSpark 与 MTP 的架构区别

![图2：常规 MTP 与 DSpark 的草稿生成架构](../img/DSpark/02_mtp_vs_dspark.png)

### 3.1 普通 MTP（以 DeepSeek V3、Qwen3.5 的原生实现为例）

MTP 是 Multi-Token Prediction（多 Token 预测）的缩写，本身是一类训练和预测设计。此处专门讨论 DeepSeek / Qwen 使用原生 MTP Module 进行投机解码的方式，而不是所有 MTP 变体。

以 Qwen3.5 的单层 MTP 为例：

1. 取主模型的隐藏状态，以及已知/已采样 Token 的 Embedding。
2. 分别归一化，拼接并投影回隐藏维度。
3. 执行 MTP Decoder Layer，使用 LM Head 输出草稿分布。
4. 如果需要预测更多草稿 Token，继续把 MTP 隐藏状态与刚生成的 Token 作为输入，递归执行该 Decoder Layer。
5. 把生成的候选链交给主模型验证。

这样保留了串行因果依赖，但 K 个草稿 Token 通常需要 K 次 MTP 层计算。实际时间还取决于 Kernel、Batch、KV Cache 和并行执行等优化。

### 3.2 DSpark：并行 Backbone + Markov Head

DSpark 先用类似 DFlash 的并行草稿网络，基于目标模型多层隐藏状态提取的上下文特征，以及上一轮主模型生成的 anchor token，在一个 Forward 中计算 K 个位置的隐藏状态与基础 Logits。

如果直接对这些位置独立采样，可能将两个合理续写混合成不合理的输出。因此 DSpark 在并行计算之后，增加一个轻量的串行输出头。

设：

- h_i：Backbone 对第 i 个草稿位置的隐藏状态；
- z_i：第 i 个位置的基础 Logits；
- x_(i−1)：前一个已采样的 Token；
- V：词表大小；
- r：低秩维度，论文 Markov 版本默认 256。

Markov 修正公式：

```text
W1 ∈ R^(V × r)
W2 ∈ R^(r × V)

bias_i = W1[x_(i−1)] · W2
z'_i   = z_i + bias_i
x_i    ~ softmax(z'_i)
```

这里的低秩转移矩阵使模型不需要为了每个位置再跑一次完整的草稿 Transformer。第 i 个位置的采样依赖刚选出的前一个 Token，但昂贵的 Backbone 计算已经完成。

论文还研究了 RNN Head 变体，它通过递归状态保存更长的块内历史；本文默认指 Markov 版本。[1]

### 3.3 为什么它不同于 DFlash？

| 方案 | 草稿 Backbone | 块内采样依赖 | 主要取舍 |
|---|---|---|---|
| 原生串行 MTP | 多步串行 | 前面 Token 影响后面的网络计算 | 简单、短草稿开销低；长草稿串行开销增长 |
| DFlash | 单次并行 | 基础 logits 不依赖同一块内已采样的前缀 | 并行速度快，但后缀可能较难接受 |
| DSpark | 单次并行 | Markov Head（或 RNN Head）串行修正 | 兼顾并行效率与块内一致性 |

DSpark 解决的是完全并行草稿的块内依赖问题，而不是让串行计算彻底消失。[1][3]

## 4. Confidence Head：动态验证长度

长草稿的每个位置并不具有相同的收益。特别是在高并发时，验证几乎肯定会被丢弃的后缀可能挤占其他请求的 Batch 容量。

### 4.1 置信度如何计算？

DSpark 的 Confidence Head 对每个位置预测条件接受概率 c_i，即在前 i−1 个候选都被接受的情况下，第 i 个被接受的概率。它并不是简单地取 softmax 最大值。

```text
c_i = sigmoid(w^T · concat(h_i, W1[x_(i−1)]))

a_i = c_1 × c_2 × ... × c_i
```

其中 a_i 是整个长度为 i 的草稿前缀成功通过验证的估计概率。论文使用目标分布与草稿分布的总变差距离（TV distance）来构造置信度训练目标，并用验证集进行温度校准。[1]

![图3：条件接受概率和前缀累计接受概率](../img/DSpark/03_confidence_schedule.png)

图中示例：

| 位置 | 条件接受概率 c_i | 累计接受概率 a_i |
|---|---:|---:|
| T1 | 96% | 96.0% |
| T2 | 93% | 89.3% |
| T3 | 85% | 75.9% |
| T4 | 67% | 50.8% |
| T5 | 45% | 22.9% |
| T6 | 30% | 6.9% |

在这个教学示例中，高负载时可能选择 K=3 验证，低负载时可能选择 K=6。实际长度由全局收益与实测硬件曲线决定，而非固定采用某个置信度阈值。

### 4.2 硬件感知调度器

假设当前有 R 个请求，每个请求 r 选择验证 l_r 个草稿 Token。论文给出的近似系统目标为：

```text
总验证行数 B = Σ_r (1 + l_r)

预期新增输出 τ = Σ_r (1 + Σ_{j=1..l_r} a_(r,j))

目标吞吐量 Θ = τ × SPS(B)
```

SPS(B) 表示实际硬件在该验证 Batch 大小时每秒可执行的 Step 数，由推理系统 profiling 得到。

调度器根据前缀接受概率分配验证预算，并使用因果约束和提前停止等机制避免利用未来候选造成采样偏差。它优化的是系统整体吞吐量，不仅是某个请求的接受长度。[1]

## 5. MTP 与 DSpark 全面对比

| 维度 | 原生串行 MTP | DSpark |
|---|---|---|
| 原理 | 多 Token 预测模块用于草稿生成 | 半自回归草稿 + 置信度验证调度 |
| 草稿 Forward | 随 K 增大需要更多串行步 | 主要计算一次并行 Forward |
| 串行部分 | 完整 MTP Decoder Layer | 轻量 Markov/RNN Head |
| 草稿模型 | 通常随主模型发布 | 需要匹配的 DSpark 草稿，可独立也可嵌入 |
| 草稿长度 | 通常较短，从 K=1 开始调优 | 适合尝试更长草稿块 |
| 验证长度 | 常见部署为固定上限；引擎也可做额外调度 | 论文原生提供动态前缀调度 |
| 草稿训练 | 原生训练时增加 MTP 预测目标 | 冻结目标模型，单独训练草稿模块 |
| 高并发 | 长草稿可能占用验证预算 | 调度旨在降低低收益验证开销 |
| 显存成本 | 原生已附带 MTP 层，通常较少额外权重 | 可能需要更大草稿权重及缓存 |
| 部署 | 比较成熟，常见模型直接支持 | 需要对应权重、引擎版本和后端支持 |
| 输出质量 | 正确无损验证时不改变目标分布 | 正确无损验证时不改变目标分布 |

注意：DSpark 不一定在任意环境里都比 MTP 快。MTP-1 的草稿开销很小，在某些低并发、短请求或显存紧张的场景中可能更合适。

## 6. 性能数据如何理解？

DSpark 原论文报告在真实 DeepSeek V4 线上流量中，与 MTP-1 相比，在系统总吞吐量相当时：

![图4：论文报告的单用户生成速度提升区间](../img/DSpark/04_paper_speedup.png)

| 模型 | 单用户生成速度提升 | 对应速度倍数 |
|---|---:|---:|
| DeepSeek V4-Flash | 60%～85% | 1.60～1.85× |
| DeepSeek V4-Pro | 57%～78% | 1.57～1.78× |

以上为论文的特定部署结果，不是 Qwen3.5 的实测数据，也不代表每种硬件、并发和输入分布都能达到这个速度。[1]

Qwen3-4B/8B/14B（注意不是 Qwen3.5）的离线评测中，DSpark 的跨任务平均接受长度相对 Eagle3 提升 30.9% / 26.7% / 30.0%，相对 DFlash 提升 16.3% / 18.4% / 18.3%。这个指标是每轮新增 Token 数（论文口径包含目标模型 bonus token），不能直接当成端到端速度提升。

## 7. 用法：如何部署 DSpark

### 7.1 通用前提

- 目标模型与草稿模型的架构、隐藏状态注入层、词表、采样实现必须匹配。
- 检查推理引擎版本、GPU/TPU/NPU 后端、Checkpoint 布局及草稿最大长度。
- 使用内嵌 DSpark 权重的模型时不需要再指定独立草稿；独立草稿模式必须传入正确草稿模型。
- 草稿生成支持与动态验证支持是两件事，不能仅凭开启 DSpark 判断调度是否生效。
- 下面是文档配置示例，实际资源、精度和并行拓扑以对应模型与引擎说明为准。

### 7.2 vLLM：DeepSeek V4-Flash 内嵌草稿示例

下面按 DeepSeek 官方 V4-Flash-DSpark 模型卡的 4×GB300 示例整理。[4]

```bash
vllm serve deepseek-ai/DeepSeek-V4-Flash-DSpark \
  --trust-remote-code \
  --kv-cache-dtype fp8 \
  --block-size 256 \
  --data-parallel-size 4 \
  --enable-expert-parallel \
  --moe-backend deep_gemm_mega_moe \
  --attention-config '{"use_fp4_indexer_cache":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}'
```

- method：草稿算法选择 DSpark。
- num_speculative_tokens：每轮草稿最大长度 K。
- draft_sample_method：草稿采样模式，需按版本支持及无损验证要求配置。
- trust-remote-code：允许执行模型仓库代码，仅对可信并经过审查的来源开启。

这不是通用单卡命令，也不意味着动态置信度调度已自动启用。不同 vLLM 版本的参数及硬件要求可能不同，请对照模型卡及对应版本文档。

### 7.3 独立草稿示例：Qwen3-4B

vLLM TorchTPU 文档中给出了 Qwen3-4B 与官方 DSpark 草稿匹配的示例：[5]

```bash
vllm serve Qwen/Qwen3-4B \
  --tensor-parallel-size 1 \
  --max-model-len 2048 \
  --speculative-config '{"method":"dspark","model":"deepseek-ai/dspark_qwen3_4b_block7","num_speculative_tokens":7}'
```

这是后端文档示例，不保证所有 GPU 版或旧版引擎都可直接运行。Qwen3 和 Qwen3.5 的草稿权重不可替换使用。

### 7.4 开启动态置信度验证

当前 vLLM 配置文档中包含 enable_adaptive_verification 字段（默认 false），支持条件因后端和版本而异。[5][6]

例如支持该功能的版本，可在上一节独立草稿的 JSON 配置中加入：

```json
{
  "method": "dspark",
  "model": "deepseek-ai/dspark_qwen3_4b_block7",
  "num_speculative_tokens": 7,
  "enable_adaptive_verification": true
}
```

验证前检查该 checkpoint 是否具备 Confidence Head、是否启用了必要的硬件 profiling、目标场景是否被支持。TensorRT-LLM 也有对应的 prototype confidence scheduling 配置，使用测得的 step-cost 表，参数命名不同。[7]

### 7.5 训练自己的 DSpark

官方 DeepSpec 仓库提供训练、评估及示例配置。[8]

```bash
git clone https://github.com/deepseek-ai/DeepSpec.git
cd DeepSpec
# 按 README 安装依赖、准备训练数据并生成目标模型缓存
# 在脚本配置中选择 config/dspark/dspark_qwen3_4b.py
bash scripts/train/train.sh
bash scripts/eval/eval.sh
```

论文训练时冻结目标模型，只更新并行 Backbone、串行 Head 和 Confidence Head；损失由 Token 交叉熵、草稿与目标分布的 TV loss、置信度监督共同构成。

官方默认训练脚本面向多 GPU，数据缓存可能达到 TB 级，训练前应先检查存储与显存预算。

## 8. Qwen3.5：原生 MTP 与切换 DSpark

Qwen3.5-27B、35B-A3B、397B-A17B 的官方配置都包含：

```json
{
  "mtp_num_hidden_layers": 1,
  "mtp_use_dedicated_embeddings": false
}
```

即使用一个 MTP 层且无独立 MTP Embedding；可以在推理时循环复用这一层预测多个草稿 Token。[9]

### 8.1 原生 MTP：vLLM

假设已具备相应版本和足够显存：

```bash
vllm serve Qwen/Qwen3.5-35B-A3B \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

可分别测试 num_speculative_tokens=1、2、3，而不是假设越大越快。

### 8.2 原生 MTP：SGLang

模型卡中的 NEXTN 配置示例（根据设备补充 TP、量化等参数）：[10]

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3.5-35B-A3B \
  --speculative-algo NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4
```

### 8.3 Qwen3.5 使用 DSpark

Qwen3.5 **原生不是 DSpark** 。但可以使用与其匹配的第三方 DSpark 草稿模型。

例如已公开模型卡的 metax-tech/Qwen3.5-27B-DSpark 是针对 Qwen3.5-27B 训练的草稿，下载需要权限申请，模型卡提供了面向兼容 SGLang 版本的 MetaX C500 部署参数：[11]

```bash
export SGLANG_ENABLE_DSPARK_QWEN3_5_FAMILY=1

python -m sglang.launch_server \
  --model-path Qwen/Qwen3.5-27B \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path /path/to/Qwen3.5-27B-DSpark \
  --speculative-dspark-block-size 7
```

这只是该第三方模型卡的兼容环境示例，不能保证适用于通用 CUDA SGLang、其他 Qwen3.5 尺寸或任意量化格式。先核实可访问性和后端支持。

另外，Qwen3.5 的 Gated DeltaNet + Full Attention 混合架构属于主模型结构，与投机解码是不同层面的机制。

## 9. 如何自己做公平 Benchmark

建议至少测试 no-spec、MTP K=1/3、DSpark 固定 K、DSpark 自适应验证（如支持）。

| 指标 | 用途 |
|---|---|
| TPOT（Time Per Output Token） | 测量稳定 Decode 阶段每个输出 Token 的耗时 |
| 单用户 output tokens/s | 用户体感速度 |
| 总 output tokens/s | 服务的整体吞吐量 |
| TTFT（Time To First Token） | 首 Token 延迟 |
| 平均接受长度 / 接受率 | 草稿质量；明确是否包含 bonus token |
| P50 / P95 / P99 延迟 | 服务稳定性和尾延迟 |
| GPU 显存与利用率 | 评估草稿模型和缓存开销 |

测试保持相同目标 checkpoint、精度、并发、输入长度、生成长度、采样设置和请求分布，分别考察低并发及高并发。对高并发服务，应在相同总吞吐量或相同 SLA 下比较单用户速度，避免把不同负载条件的数据混在一起。

## 10. 总结

- Qwen3.5 的原生 MTP 通过复用单层 Decoder 串行生成草稿。
- DSpark 将昂贵的草稿计算改为一次并行执行，只在输出头保留轻量串行依赖。
- DSpark 的 Confidence Head 给出条件接受概率，调度器结合硬件能力按需验证前缀。
- DSpark 更适合探索长草稿、高吞吐与低延迟的联合优化，但实际是否快于 MTP 必须通过目标硬件和真实流量测试。
- 无损加速的关键是正确验证，而不是单纯增大草稿长度。

## 参考资料

1. Cheng et al., DeepSeek-AI / Peking University, *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation*，2026-07-06：[论文](https://arxiv.org/abs/2607.05147) ｜ [HTML 全文](https://arxiv.org/html/2607.05147v1)。
2. DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)，§2.2 Multi-Token Prediction。
3. vLLM, [Exploring Speculative Decoding in vLLM on AMD GPUs](https://vllm-project.github.io/2026/08/23/speculative-decoding-amd-gpus.html)。
4. DeepSeek-AI, [DeepSeek-V4-Flash-DSpark 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark)。
5. vLLM TorchTPU, [Speculative Decoding](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/speculative_decoding/)。
6. vLLM, [Config API](https://docs.vllm.ai/en/latest/api/vllm/config/)。
7. NVIDIA, [TensorRT-LLM DeepSeek V4 示例](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/models/core/deepseek_v4/README.md)。
8. DeepSeek-AI, [DeepSpec 官方训练代码](https://github.com/deepseek-ai/DeepSpec)。
9. Qwen 官方模型配置：[27B](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/config.json)、[35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json)、[397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json)；vLLM [MTP 架构说明](https://docs.vllm.ai/projects/speculators/en/stable/user_guide/algorithms/mtp/)。
10. Qwen 官方部署说明：[35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)，以及 [vLLM Qwen3.5 Recipe](https://github.com/vllm-project/recipes/blob/main/Qwen/Qwen3.5.md)。
11. MetaX 技术团队，[Qwen3.5-27B-DSpark](https://www.modelscope.cn/models/metax-tech/Qwen3.5-27B-DSpark)（第三方草稿模型）。
