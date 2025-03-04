## Prompt-based Learning"（基于提示的学习）
定义：利用自然语言提示（Prompt）引导大模型完成任务，而不需要改变模型参数。

这些方法被用于 减少模型训练需求，让预训练的大型语言模型（LLMs，如 GPT-3、T5）在少量甚至零样本情况下完成新任务。

✅ 优点：

- 无需微调，可以直接适应不同任务。
- 灵活、易部署，适用于大语言模型（LLM）。

❌ 缺点：

- Prompt 设计影响结果，需要优化提示词。

---

## Zero-shot
这种⽅法中，模型没有得到具体的示例，只是根据任务的⾃然语⾔描述来⽣成答案。这意味着模型必须根据其先前的训练理解和执⾏任务。

例如，如果任务是翻译，那么模型只会得到⼀个翻译任务的指令，⽐如“Translate English to French:”，然后是⼀个词或短语，如“cheese =>”，模型需要⾃⼰⽣成对应的法语翻译。

✅ 优点：

- 无需额外训练，直接使用大模型完成任务。
- 适用于无法获得标注数据的情况。

❌ 缺点：

- 依赖于模型本身的知识，可能会产生错误或幻觉（Hallucination）。
- Prompt 设计影响很大，需要优化提示词。
---

## One-shot
在⼀次学习中，除了任务描述之外，还会给模型⼀个解决任务的示例。这样模型就有了⼀个具体的参照，可以帮助它理解如何执⾏任务。

例⼦，“Translate English to French:”后⾯会有⼀个已经完成的翻译示例，⽐如“sea otter => loutre de mer”，然后是待翻译的词或短语。

---

## Few-shot: 
这种⽅法⽐⼀次学习提供更多的示例，但仍然没有进⾏梯度更新（即模型的权重在这个过程中不会改变）。提供多个示例可以帮助模型更好地理解任务的模式和要求。例如，在翻译任务中，“Translate English to French:”之后会跟⼏个示例，如“sea otter => loutre de mer”、“peppermint => menthe poivrée”和“plush giraﬀe => girafe peluche”，然后模型需要根据这些示例来翻译新的词或短“cheese”。

✅ 优点：

- 适用于新任务，能快速适应不同需求。
- 不需要耗费大量标注数据和训练时间。

❌ 缺点：

- Prompt 质量影响模型效果，需要优化示例选择。
- 对某些复杂任务，Few-shot 效果可能不如 Fine-tuning。

---
## Chain-of-thought

LLMs are able to do some reasoning if we show them examples of reasoning.

![这是图片](../img/Pre-training_decoders/CoT-1.jpeg){ width="700" }

### Zero-shot chain-of-thought
![这是图片](../img/Pre-training_decoders/CoT-2.jpeg){ width="700" }
