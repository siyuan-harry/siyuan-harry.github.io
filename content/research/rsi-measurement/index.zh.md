---
title: "重新思考 Agent 自我改进（RSI）的评价范式: 从一个奇怪的 pass@1 说起"
date: 2026-12-04T00:00:00+08:00
draft: false
showToc: true
tocOpen: false
categories: ["研究"]
---

今天读一篇论文的时候，对于他们报告的实验结果指标越看越觉得不对劲。于是我去翻了一下 OpenReview，仔细看了作者和审稿人之间的 rebuttal…

先交代一下背景。这篇论文叫 [Rethinking the Evaluation of Harness Evolution for Agents](https://arxiv.org/abs/2607.12227)。它研究的问题很重要：**对于同一道难题，RSI (Harness 自迭代) 究竟比简单让同一个 Agent 多尝试几次 (test-time scaling) 更有效吗？**

这是个不错的研究问题 - 如果发现简单的 test-time scaling 更有效，说明我们可能高估了所谓“Agent 自我改进”的价值。

果然。论文报告的结果是，Harness 自迭代并不总能胜过简单的 Test-Time Scaling. 但我实在没读懂这个结果表格，感觉像是把几个完全不相同的机制放在了同一张表里做比较。

![image.png](imgs/image.png)

- 针对一道题的 Harness Scaling、针对整个题库的 Harness Evolution；一次出结果的 Direct Sampling、并行采样5次的 Parallel Sampling、串行迭代5次的 Sequential Refinement… 怎么能放到一起比较呢？

而且更重要的是， 为什么只有 Parallel Sampling 的 pass@1 和 pass@5 一样，其它方法就不一样？

![image.png](imgs/image-1.png)

其实类似的结果表格令人困惑的论文，最近几个月已经见怪不怪了。一般我会直接跳过不读。

但这次我钻了个牛角尖。我去查阅了这篇论文 ICLR 2027 的 OpenReview，翻到底就能看到作者关于论文报告的核心技术指标 pass@1 的[审稿回复](https://openreview.net/forum?id=QDdWiaNkk2&noteId=tH48pnrTph)。

![image.png](imgs/image-2.png)

读完我更蒙圈了。论文作者的回复并没有解决我的疑惑。。

于是先找了 GPT 老师帮我判断，然后又找了身边比自己更有经验的朋友。

![image.png](imgs/image-3.png)

不出所料，一向擅长防御性编程的GPT老师给出了模棱两可毫无信息量的答案… 

朋友的回复则简单直接得多。

![image.png](imgs/image-4.png)

和朋友展开探讨后，觉得这个指标是否正确事小，研究的clarity事大。毕竟它已经引发了审稿人以及自己的阅读障碍。

因为本质上，选择什么指标去测量和报告结果，不仅影响论文架构、写作清晰度，也直接体现出作者对研究问题的理解深入程度。

RSI 适合用什么指标来测量，本身也是个值得深入考虑的问题。特此写这篇小 blog 以记之。

## 从一个奇怪的 pass@1 说起

考虑一个非常简单的例子。同一道编程题，Agent 运行了五次，其结果如下：

| Attempt | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Result | Fail | Fail | Pass | Fail | Fail |

读者应该都能看明白， agent 针对这道题的 pass@1 应该是 20%. 

（逻辑很简单：针对这道题跑了5次，成功了1次，那么估计生成1次就成功的概率是 20%， pass@1 就是 20%）

- pass@1 的定义可以追溯到 OpenAI 的 Codex 论文 [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)（Chen et al., 2021）。对于一道题，若生成了 $n$ 个候选答案，其中 $c$ 个正确，则其无偏估计量为 $\widehat{\mathrm{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}$. 因此，当 $k=1$ 时，估计值就是 $c/n$。

但作者在 rebuttal 中亲口确认，这个例子的 pass@1 和 pass@5 都是 **100%**。

![image.png](imgs/image-5.png)

因为他们把整个五次生成、验证、选择的流程视为一次算法执行，pass@1 衡量的是最终提交的结果。所以 pass@1 和 pass@5 相等。 

【问题1】首先，这里有一个逻辑问题：如果5次采样算出的指标算作 pass@1 的话，那么计算 pass@5 难道不该以5次为一组，共采样5组 (25次) 吗？ - 如果这样，那 pass@5 和 pass@1 就不应该相等。下图红框就有问题。

![image.png](imgs/image-6.png)

其实作者在 rebuttal 里回应了这一点。作者说在 “Parallel Sampling” 的设置下 pass@1 和 pass@5 同构。但这并没有说服我 - 【问题2】主要是因为作者在 pass@1 和 pass@5 之间<u>切换了统计单位</u>。直接看作者自己的两句话：

> pass@1 evaluates the final output of the **entire five-attempt generation-and-selection procedure**, not an individual sampled trajectory.

这里，统计单位是**整个算法 (entire procedure)**。

> pass@5 no longer depends on which **iteration** a result comes from: a task counts as solved if it succeeds at least **once**.

这里，统计单位又变成了**算法内部的单次迭代 (iteration) 或尝试**。

这个问题显而易见。

<center>*</center>

更严重的是【问题3】，作者对不同算法 pass@1 指标的定义不同，会导致结论可信度的问题。接下来我将会阐明，按照作者的解释，两个方法即使结果相同，只因为计分方式不同，它们的 pass@1 就可能差出 50%，而且还会出现在同一张结果表里被比较。

我们拿作者自己举的例子来具体说明这个问题：

![image.png](imgs/image-7.png)

这个例子画成表格如下。一个算法对两个任务（task）跑了5轮：

| 任务 | 第1轮 | 第2轮 | 第3轮 | 第4轮 | 第5轮 |
| --- | --- | --- | --- | --- | --- |
| Task 1 | 1 | 0 | 0 | 1 | 1 |
| Task 2 | 0 | 1 | 0 | 0 | 0 |
| 当轮通过率 | 50% | 50% | 0% | 50% | 50% |

假设这个算法是 “5轮逐步改进” (Agent 会基于第一轮算法跑出来的结果改进自己，然后再跑第二轮，以此类推), 也就是论文里的 “Sequantial Refinement”, “Harness Scaling” 和 “Harness Evolution” - 对于这三种5轮逐步改进的算法如何计算 pass@1，作者的原话是：These algorithms return the result of a single iteration, the same one for all tasks, so we take the iteration with the best overall performance.

- 翻译：这些算法返回某一轮迭代的结果，**所有任务必须采用同一轮迭代**，因此选择整体表现最好的一轮。

所以对于这个例子，作者给出 pass@1 = 50%. 因为表现最好的一轮，当轮通过率也就只有 50%.

奇怪的是：就在同一条 rebuttal 的下一段，作者又明确说明，对于另一种 “5轮独立采样” 算法 (Parallel Sampling)，只要某道题曾经成功过 1 次，其最终输出就算成功。

![image.png](imgs/image-8.png)

也就是说，如果这个方法是 Parallel Sampling 跑出来的，那么它的 pass@1 是 100%. 因为它在两个 task (两道题) 里都曾经成功过至少 1 次。

看出问题了吧？ - 两种方法在生成的结果完全一致的情况下，**单凭选择规则不同，最终 pass@1 评分直接相差 50 个百分点**。这是在结果统计上的**不公平**。

<center>*</center>

【问题4】**测量方法不适用。** 这个对于 “5轮逐步改进” 算法的 pass@1 计算似乎也存在测量方法上的 “一刀切”。

简单说，就是 “5轮逐步改进” 的算法也分为两种。一种是针对每道题去迭代 Harness (过拟合每道题)。另一种是在整个数据集几十道题上跑完一轮后，根据跑的成果迭代 Harness，再跑下一轮，叫 dataset-level Harness Evolution.  

对于 dataset-level Harness Evolution，我能够理解作者为什么要求所有任务选择同一轮，并以此计算 pass@1，因为他们需要选出一个全局通用的 Harness。

**但为什么 Sequential Refinement 和 task-level Harness Scaling 也必须受到这样的限制？** 它们本身就是 task-specific 的算法，每道题独立进行 refinement 或 harness 修改，**并不需要**不同任务共享同一个演化状态。

**【问题5】最奇怪的是，论文原文根本不是这么定义的。** 作者在原文的 Appendix A. 1 里给出定义如下 (the pass@1 score is the average reward over all rollouts)：

![image.png](imgs/image-9.png)

所以按照这个说法，全部轨迹的平均成功率是 40% - 这例子的 pass@1 应该是 40% (没错，又出现了个新的数字)。

**原论文的数学定义、实验表格中的数值、作者在 rebuttal 中给出的解释，三者并没有保持一致。**

呼。

这只是这张表格给我带来的困惑的一小部分。

## 根本问题：要想清楚测量什么

其实根本的问题就在于，作者在这一张结果表里面比较了多种不同的算法，而且没有统一标准。

![image.png](imgs/image-10.png)

有的算法是 agent 看上一遍的解法去改善自身从而让自己下一遍做的更好（上一轮会影响下一轮），有的则是完全让原始 agent 重复解5遍同一题（5轮之间相互独立）。有的是基于单个题目，让 agent 对一道题独立迭代5轮，而有的则是跑完整个数据集再迭代。

我们不妨就考虑一个问题：task-level 的迭代算法目标是过拟合一道题。而 dataset-level 的算法是通过利用训练集里普遍信息优化出一个更好的 Harness 。它们的优化目的其实完全相悖: 一个是要做 test time scaling 来解决当前问题，另一个则是要得到一个泛化能力强的 Policy. 

所以如果想要比较输出重采样和 Harness 迭代的区别，那么就沿用 test time scaling 的测量范式，只在每道题的级别比较这两种方法即可。如果想要测量 Harness Evolution 的效果，那就该分出训练集和测试集，在训练集上优化 Harness，在测试集上比较泛化能力。然而这个表格把这一切都混在一起了。

我不能断言论文的结论是错的。相反，这篇论文的研究问题其实很好。

只是恰逢 RSI 的热度甚嚣尘上，在讨论其有效性之前，我们需要先明确如何测量它。

## RSI 的测量方法

如我刚才所讲，这里真正需要区分的是两个目标：

- **Problem Solving：解决当前的问题。**
- **Capability Acquisition：获得解决问题的能力。**

![image.png](imgs/image-11.png)

RSI 在这两方面都有效果，但这两种不同的效果不应该被混为一谈。

我们接下来分别讲这两方面分别如何测量。

### 方面一. Problem Solving 如何测量

如果我只关心一道题能不能做出来，那么 Test-Time Scaling 和任务级的 RSI (也就是 Harness 自迭代) 确实可以直接比较的。

例如，有一道 Terminal-Bench 的题目。我给两个初始完全相同的 Agent 分配同样的计算预算。第一个 Agent 使用固定 Harness，反复生成候选解；第二个 Agent 在求解过程中还可以修改自己的 Harness，比如调整上下文管理、工具调用逻辑、规划机制和验证流程。

从这个角度讲，后者可以被视为一种扩展了搜索空间的 test-time search。前者主要搜索答案或执行轨迹，后者还可以搜索生成这些答案的程序结构。

但更大的搜索空间不一定意味着更有效的搜索。因为修改 Harness 本身需要消耗 Token 和工具调用，也可能引入新的错误。如果原来的 Harness 已经足够成熟，那么在有限的预算下，直接多尝试几次可能反而更有效。**这就是他们研究的主要结论之一。**

这时我不关心 Agent 究竟学到了什么，只关心它是否在给定成本内**解决了当前任务**。

此处最自然的主指标应该是 **Success@Budget**：在固定总计算预算 $B$ 下，Agent 最终提交的结果有多大概率是正确的。

设 $A_B$ 是预算受限的完整求解算法，$V_{\mathrm{eval}}$ 是最终评测器，则：

$$
S_A(B)=\mathbb E_{x,\omega}\left[V_{\mathrm{eval}}(A_B(x;\omega))\right]
$$

比较两种方法时，可以直接报告：

$$
\Delta(B)=S_{\mathrm{RSI}}(B)-S_{\mathrm{TTS}}(B)
$$

这样的实验最终可以测量出 「在相同资源约束下，哪种搜索策略更擅长解决当前问题？」 - 它不需要声称自己在衡量通用智能的增长。

### 方面二. Capability Acquisition 如何测量

近期学界讨论热度比较高的 RSI，应该指的是这个。

**为什么 Capability Acquisition 重要？** 一个学生反复尝试，终于做对了一道数学题，然后他没有做总结；另一个学生通过这道题学会了一种新的解题方法，以后遇到同类题目都能更快地解决。就当前题目的得分而言，两个人可能完全一样。但他们获得的东西完全不同。

![7b6a4213-cbd6-4261-ac83-001ccfb4937a](imgs/7b6a4213-cbd6-4261-ac83-001ccfb4937a.png)

对 Agent 而言也是如此。如果 Agent 为了做对一道题修改了自己的 Harness，修改后的 Harness 究竟只是记住了这道题的特殊信息，还是获得了更一般的规划、推理、工具使用或错误修正能力？

这时，评价的对象应该是演化后被冻结的 Agent 在新任务上的表现。

其实这就是传统机器学习的那套 train-test 数据集分割

- Training set：供 Agent 尝试、接受反馈和修改自身。
- Held-out test set：仅用于最终评价

我们可以在演化开始前冻结初始 Harness $H_0$，在演化结束后冻结最终 Harness $H_T$，然后在同一份 held-out test set 上、使用相同的单次推理预算进行独立评估。

设 $P(H)$ 表示固定 Harness 在目标任务分布上的单次成功概率，则：

$$
\Delta P=P(H_T)-P(H_0)
$$

对 $\Delta P$ 的近似估计量应该是 held-out pass@k. 

举例来说，如果某个 Agent 在演化集上从 20% 提升到了 80%，而 held-out pass@1 依然是 20%，那么现有证据只说明它更擅长解决那些参与优化的题目，并没有证明它获得了可泛化的新能力。

反过来，如果 held-out pass@1 从 20% 提升到了 40%，在排除了额外推理预算和评测泄漏等混杂因素之后，这才是直接的能力提升证据。

除了最终增益，还可以关注 Improvement Efficiency，即单位演化成本 带来的 held-out 能力增益：

$$
\eta=\frac{P(H_T)-P(H_0)}{C_{\mathrm{evolution}}}
$$

## 总结

本文从一篇 RSI 论文中令人困惑的 pass@1 指标出发，讨论了一个更根本的研究方法论问题：**在讨论 Agent 自我改进是否有效之前，我们首先需要明确，究竟什么是我们想要测量的「改进」。**

RSI 的研究应该明确区分两个目标：

- **Problem Solving（解决问题）**：在相同计算预算下，迭代 Harness 是否比直接增加采样次数更有效？应该通过 Success@Budget 衡量。
- **Capability Acquisition（获得能力）**：Agent 是否通过自我迭代获得了可迁移、可泛化的新能力？这更接近经典机器学习任务，因此应该通过 held-out pass@1 (或者类似指标) 来衡量.

前者本质上是搜索策略的优化，后者才是真正意义上的能力增长。解决一道题和获得解决一类题的能力，是两件截然不同的事情。

我并不试图否定这篇论文的研究结论，而是希望强调：**评价指标的设计从来不只是一个统计技术问题，它直接反映了研究者对研究对象的理解。** 在 RSI 研究日益火热的今天，比设计出更复杂的自我迭代机制更基础的一件事，或许是先建立一套清晰、严谨且具有可比性的测量范式。

否则，我们可能连自己所观察到的究竟是智能的增长，还是搜索预算的增加，都无法区分。

## References

- Wang et al. (2026). [Rethinking the Evaluation of Harness Evolution for Agents](https://arxiv.org/abs/2607.12227).
- [相关 OpenReview 审稿回复](https://openreview.net/forum?id=QDdWiaNkk2&noteId=tH48pnrTph)
- Chen et al. (2021). [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374).
- [OpenAI HumanEval 官方评测实现](https://github.com/openai/human-eval/blob/master/human_eval/evaluation.py).