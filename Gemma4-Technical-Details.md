# Gemma4 技术背景与适配细节

[返回 PR 总览](Gemma4-on-Ascend)

## 1. 项目背景

本文回顾社区围绕 Gemma4 开展的适配工作，主要是在 **vLLM / vLLM-Ascend + msModelSlim** 这套技术栈上，把 Gemma4 在昇腾上的推理和量化链路跑通。

> 状态核对日期：2026-09-27。本文是工程回顾，具体部署条件以 [Gemma4 部署文档](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/Gemma4.md)、对应 PR 和模型量化配置为准。不同硬件、模型、量化格式与投机解码能力不能任意组合；PR 合入也不等于所有组合均完成验证。

### Gemma4 是什么

Gemma4 是 Google Gemma 系列的新一代多模态模型。这个项目里主要关注几个型号：

- **Gemma4-31B**：Dense 模型，所有 Token 都会经过完整的 FFN；
- **Gemma4-26B-A4B**：MoE 模型，总参数规模比较大，但每个 Token 只激活其中一部分专家；
- **Gemma4-E2B / E4B**：较小规模的变体，适配中需要正确处理 Cross-Layer KV Sharing；
- 同时支持多模态输入，本项目主要关注 **Text + Image** 场景。

从 vLLM 的模型实现来看，Gemma4 不只是一个普通 Decoder-only LLM，上游还提供了 `Gemma4ForConditionalGeneration` 和对应的 Multimodal Pipeline，用来处理图像输入和语言模型之间的衔接。

真正比较麻烦的地方，其实是在 Language Model 这一侧。Gemma4 同时用了几种对推理框架影响比较大的设计。

**第一类是 Hybrid Attention。**

Gemma4 不是所有 Layer 都使用完全一样的 Attention，而是会混合：

- **Sliding Window Attention**
- **Full Attention**

这意味着不同层的 Attention 范围、Mask、KV Cache 使用方式都可能不一样。

对 vLLM-Ascend 来说，需要按层维护对应的 Attention Metadata；同一 Backend 内也可能按硬件、阶段和 Shape 分派到不同算子路径。

---

**第二类是 Large Head。**

Gemma4 部分 Attention 的 `head_dim` 会达到 **256 / 512**。

这个值比很多常见模型大得多。

而昇腾上的 FIA、PagedAttention、RoPE 等算子，本身都有 Shape、Layout、Workspace 或 UB 大小等限制。

所以最开始适配 Gemma4 时，很快就碰到了一个问题：

> 不是模型逻辑写对了就能跑，底层 Attention Kernel 本身也要能够支持这种 Shape。

后面 A2/A3 上做的 **FIA + PagedAttention 混合算子路径**，本质上就是为了解决这个问题。

---

**第三类是 Cross-Layer KV Sharing。**

普通 Transformer 一般是：

```text
Layer 0 -> KV0
Layer 1 -> KV1
Layer 2 -> KV2
...
```

每一层维护自己的 KV Cache。

Gemma4 里部分 Attention Layer 可以直接复用其他 Layer 产生的 KV：

```text
Producer Layer
      |
      | KV Cache
      v
Consumer Layer
```

这么做能够减少 KV Cache 的存储和计算，但会给推理框架带来额外复杂度。

比如需要处理：

- 哪一层是真正的 KV Producer；
- 哪一层只是 Consumer；
- Consumer 不能把 Producer 的 KV Cache 覆盖掉；
- Graph Replay 时不同 Layer 还要找到正确的 KV 和 Attention 参数。

所以后面 E2B/E4B 的适配里，有一部分工作就是专门修这套 KV Sharing 逻辑。

---

**第四类是 MoE。**

`Gemma4-26B-A4B` 使用 MoE。

相比 31B Dense，除了 Attention 以外，还多了一套：

```text
Token
  ↓
Router
  ↓
Top-K Experts
  ↓
专家 MLP：GMM1 → GELU 门控 → GMM2
  ↓
按路由权重聚合
  ↓
输出
```

这里不仅涉及 Expert Parallel、Expert 权重加载，还涉及量化后的 MoE 计算。

我们后面就碰到过一个比较典型的问题：

> 修复前，相关量化 MoE 路径硬编码了 SwiGLU，但 Gemma4 配置使用 `gelu_tanh`。激活位于专家 MLP 内部，量化路径还要处理反量化和重新量化。

模型可以正常启动，但最终精度会明显下降。

---

**第五类是多模态。**

Gemma4 还包含 Vision Tower。

图像经过 Vision Encoder 之后，得到的 Visual Embedding 会插入到 Language Model 的输入序列中，再和文本 Token 一起做后续推理。

所以除了语言模型本身，还要处理：

- Vision Tower；
- Image Token；
- Multimodal Embedding；
- 多模态量化；
- Spec Decode 下 Image Token 的映射。

这也是为什么后面 MXFP4 适配不能只改 LLM，还要把 Vision 侧一起补齐。

---

### 为什么需要单独做 Ascend 适配

上游 vLLM 已经有 Gemma4 的模型定义，但模型定义能跑，并不代表 Ascend Backend 可以直接执行。

真正落到 NPU 上，还要经过：

```text
Gemma4 Model
      ↓
vLLM Model Executor
      ↓
vLLM-Ascend
      ↓
Attention / MoE / RoPE / Graph
      ↓
torch_npu / CANN
      ↓
Ascend NPU
```

Gemma4 的一些 Shape 和计算方式刚好会碰到 Ascend Backend 原来没有覆盖的场景。

这个项目里实际碰到的问题主要集中在：

- Large Head 的 Attention Kernel 不支持；
- TND / BNSD Layout 的选择和转换；
- Sliding Window / Full Attention 混合执行；
- Cross-Layer KV Sharing；
- Graph Capture / Replay 参数更新；
- 不同 Layer Workspace 大小不一致；
- Large Head RoPE 导致 UB Overflow；
- MoE `gelu_tanh` 和原有 SwiGLU 路径不一致；
- W8A8 / MXFP4 权重加载；
- Vision Tower 低比特量化；
- MTP / EAGLE3 下的 KV Cache 和多模态 Token 处理。

所以整个工作不是写一个 `Gemma4Model` Adapter 就结束了，而是从最开始的 Attention Bring-up，逐步补齐 **Eager、Graph、Dense、MoE、多模态、量化和 Spec Decode** 的相关执行路径。

从能力建设上可以分为以下阶段（并非严格的 PR 合入时间顺序）：

```text
基础模型 Bring-up
        ↓
Attention / BNSD
        ↓
A5 Graph
        ↓
A2/A3 Large Head
        ↓
FIA + PA 混合执行
        ↓
W8A8
        ↓
精度问题修复
        ↓
KV Sharing
        ↓
CI 回归
        ↓
EAGLE3 / MTP
        ↓
MXFP4 / MXFP8
```

下面按技术主题和适配阶段梳理相关 PR。FIA 指 FusedInferAttention，PA 指 PagedAttention；TP 为张量并行，EP 为专家并行。A5 在相关 PR 中指 Ascend 950 系列，实际产品与软件版本需参照各 PR 的验证条件。

---

## 2. vLLM-Ascend 相关 PR

除 #8966 外，下列 15 个 PR 截至核对日期均已合入。表中总结的是各 PR 的改动范围，不是完整的硬件支持矩阵。

| PR | 主要做了什么 | 结果与适用范围 |
|---|---|---|
| [#8966 Ascend Support Gemma4 Model](https://github.com/vllm-project/vllm-ascend/pull/8966) **（Open，未合入）** | 这是最开始的一版 Gemma4 Bring-up。当时针对 `head_dim=512` 等场景，主要思路是把原来的 TND 数据重新 **Pack 成 BNSD** 去调用 FIA，算完以后再从 BNSD **Unpack 回 TND**；同时补了 KV Sharing、Gemma4 RoPE、Linear 等基础适配。 | 代码包含 TND/BNSD 的 Pack/Unpack，以及 KV Sharing、RoPE 等早期适配。Pack/Unpack 存在额外分配、填充和数据复制；但公开证据不足以将性能开销认定为未合入的最终原因。截至核对日期，该 PR 仍开放，不能计入主线能力。 |
| [#10643 A5 Support Gemma4](https://github.com/vllm-project/vllm-ascend/pull/10643) | 主要解决 A5 上 ACLGraph 的问题，包括 FIA Graph Replay 时不同 Layer 的 Metadata 对不上、不同 Attention Layer 的 Workspace 大小不一样，以及 Gemma4 MoE 的 routing 和 activation 兼容。 | Gemma4 不只是 Eager 能跑了，**A5 上 FULL_DECODE_ONLY Graph 也能正常 Capture 和 Replay**，后面才能继续做 Graph 下的性能优化。 |
| [#11091 Support Gemma4 large-head attention on A2](https://github.com/vllm-project/vllm-ascend/pull/11091) | 针对 A2/A3 不支持的 Large Head 场景增加 PA 回退；相关 Graph PR 明确说明 512 维 Full Attention 的 Decode 使用 PA，其他支持的层继续使用 FIA。不能将其推广为所有 256/512 维层或 Prefill 都走 PA。 | A2/A3 上形成了 **FIA + PA 混合 Attention 路径**。相比最早直接做 BNSD Layout 转换，这种方案更适合作为正式执行路径。 |
| [#11055 Gemma4 Deployment Tutorial](https://github.com/vllm-project/vllm-ascend/pull/11055) | 补 Gemma4 官方部署文档，包括在线服务、离线推理、Eager、ACLGraph、精度测试和性能测试。 | 从开发阶段变成用户可以按照文档直接部署，Gemma4 也正式进入 vLLM-Ascend 的支持模型范围。 |
| [#11536 Support Gemma4 graph execution on A2/A3](https://github.com/vllm-project/vllm-ascend/pull/11536) | A2/A3 Graph 下同时存在 PA 和 FIA，原来的 Graph Replay 参数更新逻辑处理不了这种混合情况；另外 Large Head 的 Triton RoPE 还会出现 UB Overflow。这个 PR 把这两个问题一起处理了。 | A2/A3 上也可以跑 **FULL_DECODE_ONLY**，Gemma4 从 Eager 支持进一步变成 Graph 可用。 |
| [#11575 Support Gemma4 ModelSlim quantization](https://github.com/vllm-project/vllm-ascend/pull/11575) | 主要是让 vLLM-Ascend 能正确加载 msModelSlim 量化后的 Gemma4。处理了 Full Attention `k_eq_v` 时 Quant Description 里没有单独 `v_proj`，以及 MoE Expert 权重名字对不上的问题。 | 补齐 Gemma4 **W8A8_DYNAMIC** 的量化描述与权重命名兼容，连接 msModelSlim 导出端和推理加载端。 |
| [#11732 Fix quantized MoE GELU activation](https://github.com/vllm-project/vllm-ascend/pull/11732) | 当时量化 MoE 路径默认按 SwiGLU 处理，但 Gemma4 实际用的是 `gelu_tanh`，所以量化以后算错了 activation。这里把 GELU 路径单独补上。 | 这是 26B MoE W8A8 精度问题里比较关键的一处修复，量化模型的 MoE MLP 和原始 Gemma4 计算逻辑保持一致。 |
| [#11791 Gemma4 E2B and E4B](https://github.com/vllm-project/vllm-ascend/pull/11791) | 解决 Cross-Layer KV Sharing。Consumer Layer 本身不应该重新写 KV，但原来的 Ascend 路径还是会写，导致 Producer 的共享 KV 被覆盖。 | 把 KV Sharing 的逻辑补完整，特别是 E2B/E4B 这类大量使用跨层 KV Sharing 的模型能够正常生成。 |
| [#11856 Add Gemma4 graph and eager nightly coverage](https://github.com/vllm-project/vllm-ascend/pull/11856) | 给 31B Dense 和 26B MoE 增加 Eager、FULL_DECODE_ONLY 和 GPQA-D Nightly。 | 后面再改 Attention、Graph、MoE 时，不用完全靠人工回归了，Gemma4 的功能和精度开始有持续 CI 看护。 |
| [#12391 Add Gemma4 graph smoke tests for pull requests](https://github.com/vllm-project/vllm-ascend/pull/12391) | 在 A3 两卡 PR CI 里加 Gemma4 26B-A4B，TP2 + EP + FULL_DECODE_ONLY 的真机 Smoke Test。 | Attention 或 Graph 代码一改，PR 阶段就能直接验证 Gemma4 MoE 能不能启动、Capture、Replay 和正常出 Token。 |
| [#12605 Restore FIA decode mask handling](https://github.com/vllm-project/vllm-ascend/pull/12605) | 前面 FIA Decode 做过一次优化，把部分 Mask/Sparse 参数简化掉了，但 Gemma4 MoE Graph 下出现精度下降和重复输出。这里重新把 Causal Mask 和 Sparse Mode 补回来。 | 修复了 Atlas A2 上报告的 **Graph 精度下降与重复输出** 问题，也让 Graph Capture 和 Replay 的 Attention 语义重新保持一致。 |
| [#12948 Support Gemma4 image token mapping](https://github.com/vllm-project/vllm-ascend/pull/12948) | Spec Decode 加载 Draft Model 时需要识别多模态模型的 Image Token，这里补了 Gemma4 的 `image_token_id` 映射。 | 补齐现有 **EAGLE3** 流程中的多模态 Image Token 映射；该改动本身不代表所有 Draft 配置或多模态请求均已完成端到端验证。 |
| [#13045 Gemma4 MTP speculative decoding](https://github.com/vllm-project/vllm-ascend/pull/13045) | 把 Gemma4 原生 MTP 接到 Ascend。比较麻烦的地方是 Draft 会跨多个 KV Cache Group，还会直接读 Target Model 的 KV，同时还涉及 Q-only RoPE、每组 Block Table、Draft Attention Metadata 等。 | 复用上游 `Gemma4Proposer`，支持 A5 / Ascend 950 的 MTP 路径。PR 报告的验证对象为 **31B-it + 31B-it-assistant**，不直接扩展为全部 Gemma4 型号均支持 MTP。 |
| [#14607 Add W4A4 MXFP4 quantization support for Gemma4 multimodal](https://github.com/vllm-project/vllm-ascend/pull/14607) | 开始补 Gemma4 MXFP4 推理，包括 Vision Tower 的 Scale 加载、ViT 非 64 对齐维度、Activation/Weight dtype，以及 MoE GELU 后重新量化。 | 补齐 **W4A4 MXFP4** 多模态检查点的 Vision Scale 加载、dtype 与 MoE GELU 回退路径。PR 作者本地未运行真机推理，不能据此声称所有多模态量化配置均已验收。 |
| [#15806 Initialize _enable_mm_lora for Gemma4 multimodal](https://github.com/vllm-project/vllm-ascend/pull/15806) | Ascend 自己实现了 Gemma4 Multimodal Adapter，没有走完整的上游初始化，所以漏掉了 `_enable_mm_lora`。 | 修掉 MMMU-Pro 等多模态评测时的初始化报错，多模态链路更完整。 |
| [#16110 Fix Gemma4 MoE W4A4 MXFP4 loading with TP1, TP2, and TP4](https://github.com/vllm-project/vllm-ascend/pull/16110) | MXFP4 MoE 在实际 TP 部署时又遇到 Scale Group 是奇数、Scale 无法平均切到多个 TP Rank、Packed uint8 没有正确声明 MXFP4 Logical dtype 等问题。 | 修复 MXFP4 Logical dtype、奇数 Scale Group 及不均匀 TP Scale 分片的兼容问题。标题涉及 **TP1 / TP2 / TP4**，但 PR 正文仅列静态检查及新增 UT，本地未执行 UT；不能将标题当作这些配置全部真机通过的证据。 |

---

## 3. msModelSlim 相关工作

msModelSlim 和 vLLM-Ascend 负责的是两段不同的事情。

简单理解：

```text
               msModelSlim
BF16 Model --------------------> Quantized Model
                                     |
                                     |
                                     v
                                vLLM-Ascend
                                     |
                                     v
                                Ascend NPU
```

**msModelSlim** 主要负责量化算法、校准、模型 Adapter、权重转换和量化模型导出。

**vLLM-Ascend** 主要负责把导出的量化模型加载起来，并使用昇腾上的 Linear、MoE、Attention 等算子真正执行。

所以 Gemma4 的量化支持需要两边一起做。以下能力更新可对照 [msModelSlim 官方 README](https://gitcode.com/Ascend/msmodelslim/tree/master)；!676 的改动还可从 [模型目录的合入记录](https://gitcode.com/Ascend/msmodelslim/tree/master/msmodelslim/model) 追溯。

| MR / 更新 | 主要做了什么 | 做完之后的效果 |
|---|---|---|
| [!676 Gemma4 MoE W8A8](https://gitcode.com/Ascend/msmodelslim/merge_requests/676) | 给 `gemma-4-26B-A4B-it` 增加 MoE Model Adapter，同时接入量化前向、敏感层分析和 W8A8 最佳实践。 | 26B-A4B MoE 可以直接走 msModelSlim 的标准流程做 W8A8，不再需要单独维护一套 Gemma4 量化脚本。 |
| [!718 Gemma4 Dense W8A8](https://gitcode.com/Ascend/msmodelslim/merge_requests/718) | Dense W8A8 相关 MR 入口（来自初稿，本次未能直接读取 MR 正文）。官方 README 的 2026-07-15 更新已确认 31B Dense W8A8 支持；具体文件改动和合入状态以 MR 原页为准。 | 31B Dense W8A8 的量化能力由官方更新记录确认，部署仍需匹配运行时版本与量化格式。 |
| [2026-09-02 Gemma4 MXFP8/MXFP4 最佳实践更新](https://gitcode.com/Ascend/msmodelslim/tree/master) | 在前面的 W8A8 基础上，又完善了 **31B Dense 和 26B-A4B MoE 的 MXFP8/MXFP4 混合量化最佳实践**。 | Gemma4 的量化方案继续往低 Bit 扩展，新硬件上可以进一步使用 MXFP8/MXFP4，减少模型存储和推理时的数据搬运量。 |

从量化这条线来看，大致就是：

```text
26B MoE W8A8
      ↓
31B Dense W8A8
      ↓
vLLM-Ascend W8A8 Runtime
      ↓
MXFP8 / MXFP4
      ↓
Multimodal + MoE MXFP4 Runtime
```

这些工作逐步扩展了 Gemma4 在 Ascend 上的推理与量化能力。量化导出能力、运行时加载兼容、端到端精度和性能验证是不同层次，应分别确认；MXFP8/MXFP4 混合量化最佳实践也不等于整模型所有层统一使用 W4A4。

## 4. 验证范围与阅读入口

- **Attention / Graph**：[#11536](https://github.com/vllm-project/vllm-ascend/pull/11536) 报告了 4 × 910B3、TP4、W8A8、`FULL_DECODE_ONLY` 的 Smoke 验证。它验证特定配置下的启动和生成，不等同于所有场景精度验收。
- **量化 MoE 精度**：[#11732](https://github.com/vllm-project/vllm-ascend/pull/11732) 报告 A5 / 950PR、26B-A4B W8A8_DYNAMIC、TP4 上 GPQA Diamond（198 题）从错误 SwiGLU 路径的 0.5404 提升至 GELU 路径的 0.7121。该结果用于说明激活修复效果，不作为跨硬件性能或精度保证。
- **CI**：[#11856](https://github.com/vllm-project/vllm-ascend/pull/11856) 增加 Nightly 配置；[#12391](https://github.com/vllm-project/vllm-ascend/pull/12391) 提供 A3 两卡 Smoke 的实际 CI 运行链接。Smoke 检查与 GPQA-D 精度评测承担不同职责。
- **MTP**：[#13045](https://github.com/vllm-project/vllm-ascend/pull/13045) 提供 31B Target/Assistant 的测试记录；接受率、吞吐和延迟依赖提示集及并发条件，不应推广成统一加速比。
- **多模态初始化**：[#15806](https://github.com/vllm-project/vllm-ascend/pull/15806) 报告服务及 MMMU-Pro 验证，修复的是 `_enable_mm_lora` 初始化缺失，并非新增多模态 LoRA 支持。

部署请参照 [Gemma4 教程](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/Gemma4.md) 与 [支持模型矩阵](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/support_matrix/supported_models.md)。复现时记录 NPU 型号、CANN / torch_npu / vLLM / vLLM-Ascend 版本、检查点及量化配置、TP/EP、执行模式、输入输出长度和评测参数。

本文归纳的是多个贡献者在 vLLM、vLLM-Ascend 和 msModelSlim 中的协作成果；作者与协作者以各 PR/MR 记录为准。
