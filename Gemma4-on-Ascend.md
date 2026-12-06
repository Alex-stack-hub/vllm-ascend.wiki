# Gemma4 on Ascend

## 项目背景

围绕 **vLLM / vLLM-Ascend + msModelSlim**，逐步完善 Gemma4 Dense（31B）、MoE（26B-A4B）及轻量级多模态模型（E2B/E4B）在昇腾 A2/A3/A5 上的推理、量化和性能优化支持。

主要工作包括混合 Attention、Large-Head Fallback、ACLGraph、Model Runner V2、KV Sharing、KV Cache 内存管理、W8A8 / MXFP8 / MXFP4 量化、MTP / EAGLE3 投机解码，以及 Attention 算子融合和 MoE 执行优化。

模型结构、适配难点及验证范围见 [技术背景与适配细节](Gemma4-Technical-Details)，部署方式见 [Gemma4 部署教程](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Gemma4.html)。

相关社区任务：[Gemma4 模型适配及 W8A8 量化 RFC #9750](https://github.com/vllm-project/vllm-ascend/issues/9750)、[Gemma4 E2B/E4B 多模态适配任务 #10663](https://github.com/vllm-project/vllm-ascend/issues/10663)。

## vLLM-Ascend PR

### 已合入 PR

完善 Gemma4 在昇腾上的模型执行、图模式、量化加载、投机解码及多模态支持，并持续优化算子执行和 KV Cache 管理，补充部署文档与 CI 回归。

| PR | 分类 | 主要改动 | 结果与范围 |
| --- | --- | --- | --- |
| [#10643 A5 Support Gemma4](https://github.com/vllm-project/vllm-ascend/pull/10643) | 图执行 | 按层绑定 FIA Replay Metadata，处理 Workspace 差异及 MoE 兼容。 | 支持 A5 Gemma4 ACLGraph 执行。 |
| [#11055 Gemma4 Deployment Tutorial](https://github.com/vllm-project/vllm-ascend/pull/11055) | 部署文档 | 补充服务部署、离线推理、精度及性能评测说明。 | 提供 Gemma4 部署与验证入口。 |
| [#11091 Support Gemma4 large-head attention on A2](https://github.com/vllm-project/vllm-ascend/pull/11091) | Attention | 为 A2/A3 不支持的 Large Head 场景增加 PA 回退。 | 形成 FIA / PA 混合执行路径，具体回退范围取决于 Shape 与执行阶段。 |
| [#11536 Support Gemma4 graph execution on A2/A3](https://github.com/vllm-project/vllm-ascend/pull/11536) | 图执行 | 修复 PA/FIA 混合 Replay 参数更新及 Large Head RoPE UB 溢出。 | 支持 A2/A3 FULL_DECODE_ONLY 路径。 |
| [#11575 Support Gemma4 ModelSlim quantization](https://github.com/vllm-project/vllm-ascend/pull/11575) | 量化加载 | 处理 K=V 场景缺少 v_proj 描述及 MoE Expert 命名映射。 | 补齐 W8A8_DYNAMIC 量化加载兼容。 |
| [#11732 Fix quantized MoE GELU activation](https://github.com/vllm-project/vllm-ascend/pull/11732) | 精度修复 | 按模型配置执行 GELU，避免误走硬编码 SwiGLU 路径。 | 修复 Gemma4 量化 MoE 激活错误。 |
| [#11791 Gemma4 E2B and E4B](https://github.com/vllm-project/vllm-ascend/pull/11791) | KV Sharing | 跳过共享 KV Consumer 层的 Cache 写入。 | 避免覆盖 Producer KV，完善 E2B/E4B 生成路径。 |
| [#11856 Add Gemma4 graph and eager nightly coverage](https://github.com/vllm-project/vllm-ascend/pull/11856) | CI 回归 | 增加 31B / 26B 的 Eager、Graph 和 GPQA-D Nightly 配置。 | 持续检查执行正确性与精度。 |
| [#12391 Add Gemma4 graph smoke tests for pull requests](https://github.com/vllm-project/vllm-ascend/pull/12391) | CI 回归 | 增加 A3 两卡 TP2 + EP + FULL_DECODE_ONLY Smoke。 | 在 PR 阶段检查启动、Capture、Replay 和生成。 |
| [#12605 Restore FIA decode mask handling](https://github.com/vllm-project/vllm-ascend/pull/12605) | 精度修复 | 恢复 FIA Decode Causal Mask 与 Sparse Mode。 | 修复 A2 Graph 精度下降及重复输出。 |
| [#12948 Support Gemma4 image token mapping](https://github.com/vllm-project/vllm-ascend/pull/12948) | 投机解码 | 补充 Gemma4 image_token_id 映射。 | 完善 EAGLE3 Draft 加载流程。 |
| [#13045 Gemma4 MTP speculative decoding](https://github.com/vllm-project/vllm-ascend/pull/13045) | 投机解码 | 接入 Gemma4Proposer，处理多组 KV、Block Table、Q-only RoPE 和跨模型 KV Sharing。 | 支持 A5 MTP，PR 验证对象为 31B-it + Assistant。 |
| [#14607 Add W4A4 MXFP4 quantization support for Gemma4 multimodal](https://github.com/vllm-project/vllm-ascend/pull/14607) | 多模态量化 | 补齐 Vision Scale、非对齐维度、dtype 和 MoE GELU 重新量化。 | 完善 W4A4 MXFP4 多模态加载与执行路径。 |
| [#15332 Extend split_qkv_rmsnorm_rope with value normalization for Gemma4](https://github.com/vllm-project/vllm-ascend/pull/15332) | Attention 算子融合 | 新增 Triton QKV Split、Q/K/V RMSNorm、RoPE 融合算子和图融合 Pass，适配 256/512 Head Dim。 | 减少小算子下发和中间张量访存；不包含 Paged KV 写入融合，A5 和 KV Sharing 层存在覆盖限制。 |
| [#15806 Initialize _enable_mm_lora for Gemma4 multimodal](https://github.com/vllm-project/vllm-ascend/pull/15806) | 多模态修复 | 初始化 Ascend 多模态实现中的 _enable_mm_lora。 | 修复 MMMU-Pro 等场景的属性缺失错误。 |
| [#16110 Fix Gemma4 MoE W4A4 MXFP4 loading with TP1, TP2, and TP4](https://github.com/vllm-project/vllm-ascend/pull/16110) | 量化加载 | 修复 MXFP4 Logical dtype、奇数 Scale Group 和不均匀 TP 分片。 | 补齐多 TP 加载兼容；真机验证范围见 PR。 |
| [#17492 Support Gemma4 MTP on Model Runner V2](https://github.com/vllm-project/vllm-ascend/pull/17492) | 投机解码 | 接入 AscendGemma4Speculator，完善 Target/Draft KV Sharing、Draft Prefill 和按层 FIA Graph Metadata 更新。 | 支持 MRV2 下 Gemma4 MTP，修复 Draft 读取空 KV 导致接受率为零的问题。 |
| [#18565 Add Gemma4 quantized deployment guidance](https://github.com/vllm-project/vllm-ascend/pull/18565) | 部署文档 | 补充 31B / 26B MXFP4 公开权重、TP4DP2 配置及多模态调用示例。 | 完善 950PR/950DT 量化模型部署流程；Release 分支见 [#18690](https://github.com/vllm-project/vllm-ascend/pull/18690)。 |
| [#19053 Add A5 nightly GPQA-D coverage for Gemma4 MXFP4](https://github.com/vllm-project/vllm-ascend/pull/19053) | 精度回归 | 增加 31B / 26B MXFP4 模型的 GPQA-D Nightly 测试。 | 回归基线分别为 71.72% / 70.71%，容忍范围为 ±5 个百分点。 |
| [#19264 Restore Gemma4 KV cache capacity on Model Runner V2](https://github.com/vllm-project/vllm-ascend/pull/19264) | KV Cache 优化 | 恢复 Full/SWA 混合 KV Group 的物理内存共享，同步修正 KV Cache Budget。 | 解决 31B 等模型 KV Cache 容量缩减至原规划约 1/6 的问题；限符合条件的 MRV2 FP16/BF16 KV Cache，Release 分支见 [#19462](https://github.com/vllm-project/vllm-ascend/pull/19462)。 |
| [#21209 Support LM head TP with probabilistic draft sampling](https://github.com/vllm-project/vllm-ascend/pull/21209) | 投机解码 | 对 LM Head TP 的隐藏状态进行 Padding，并在采样前裁剪 Draft Logits。 | 支持 Gemma4 MTP 等算法与 LM Head TP、概率采样组合使用。 |
| [#23008 Fix prefill crash for KV-sharing consumer layers](https://github.com/vllm-project/vllm-ascend/pull/23008) | KV Sharing | 修复 Consumer 在 PrefillNoCache 阶段读取空 K/V 的问题，改为访问 Producer Paged KV Cache。 | 修复 E4B 及相关 MTP 路径的 Prefill 异常。 |
| [#23125 B1 paged verify for Gemma4 512-dim MTP](https://github.com/vllm-project/vllm-ascend/pull/23125) | Attention / 投机解码 | 基于 FIA-v2 BNSD Paged Attention 实现 D512 多 Query Verify，适配 Causal Mask、Block Table 和 Graph Replay。 | 已合入 v0.32.0rc 分支，扩展 A2/A3 静态 MTP 图模式支持，需显式开启 B1 Paged Verify。 |
| [#24164 Accept bare Q/K metadata for replicated V shards](https://github.com/vllm-project/vllm-ascend/pull/24164) | 量化加载 | 根据 attention_k_eq_v 和 Attention 类型判断是否允许缺失 v_proj 描述，兼容不同 Q/K Metadata 命名。 | 完善 K=V 量化加载，已完成 950DT TP4 MXFP4 Smoke 验证。 |

### 历史探索及开发中 PR

记录尚未合入的适配方案、性能优化及后续开发工作，不计入已交付能力。

| PR | 分类 | 主要改动 | 结果与范围 |
| --- | --- | --- | --- |
| [#8081 Add Gemma4 support on Ascend](https://github.com/vllm-project/vllm-ascend/pull/8081)（open） | 基础适配 | 适配混合 Attention、KV Sharing、多模态 Token 和 MoE Routing。 | 早期文本、图像推理适配方案。 |
| [#8966 Ascend Support Gemma4 Model](https://github.com/vllm-project/vllm-ascend/pull/8966)（open） | 基础适配 | 探索 TND/BNSD 转换，适配 KV Sharing、RoPE 和 Linear。 | 早期探索方案，未合入主线。 |
| [#8970 Support Gemma4 model with eager mode optimization](https://github.com/vllm-project/vllm-ascend/pull/8970)（open） | 基础适配 | 适配 Proportional RoPE、MoE GateLinear、KV Sharing 和 BNSD Layout。 | 早期 Eager 执行优化方案。 |
| [#11963 Adapt Gemma4-E2B and Gemma4-E4B on Ascend](https://github.com/vllm-project/vllm-ascend/pull/11963)（open） | Attention | 增加 D512 BSH FIA Fallback，处理 Shared KV Prefill 和 Large Head RoPE。 | 探索 E2B/E4B 执行路径。 |
| [#16366 Fuse GELU-tanh activation on Ascend 950](https://github.com/vllm-project/vllm-ascend/pull/16366)（open） | MoE 算子融合 | 使用 npu_geglu 融合 GELU-tanh 和逐元素乘法，保留 MXFP4 激活量化路径。 | 减少激活算子下发及访存，端到端收益待验证；不包含 MegaMoE 接入。 |
| [#16394 Add Gemma4 MTP acceptance guard and feature docs](https://github.com/vllm-project/vllm-ascend/pull/16394)（open） | 投机解码回归 | 增加 MTP K=3 逐位置接受率测试及部署文档。 | 防止 Draft Metadata 等问题导致接受率下降。 |
| [#17386 Use fused rotary embedding for Gemma4 global attention](https://github.com/vllm-project/vllm-ascend/pull/17386)（closed，未合入） | RoPE 优化 | 为 Gemma4 Proportional RoPE 注册 Ascend 融合实现，替换 PyTorch Fallback。 | PR 报告 950PR 单 Token Q/K RoPE 耗时由 33.2 μs 降至 13.8 μs，仅为算子级验证。 |
| [#17740 Revert QKV RMSNorm RoPE fusion for Gemma4](https://github.com/vllm-project/vllm-ascend/pull/17740)（open） | 算子融合 | 提议回退 #15332 的 QKV Norm RoPE 融合改动。 | 回退尚未合入，后续以主线实际状态为准。 |
| [#20125 B1 paged verify for Gemma4 512-dim MTP on MRV2](https://github.com/vllm-project/vllm-ascend/pull/20125)（open） | Attention / 投机解码 | 在 MRV2 中适配 D512 BNSD Paged Verify 和 Draft Graph 更新。 | 扩展 A2/A3 MTP Full Graph 支持的开发方案。 |
| [#21169 Gemma4 512-dim attention and FIA TND](https://github.com/vllm-project/vllm-ascend/pull/21169)（open） | Attention 性能优化 | 联动 CANN ops-transformer，探索 FIA TND 对 D512 的支持，减少 Large Head Fallback。 | PR 报告特定 26B W8A8 + MTP 场景 TTFT 降低 21%、TPOT 降低 7%。 |
| [#22275 Add B1 paged verify for Gemma4 512-dim MTP verify](https://github.com/vllm-project/vllm-ascend/pull/22275)（open） | Attention / 图执行 | 将 B1 Paged Verify 迁移至 MRV2 主线，增加独立 Backend 和配置开关。 | #20125 的后续主线方案，Release 分支实现见 #23125。 |
| [#23712 Add Gemma4 E2B/E4B multimodal coverage and documentation](https://github.com/vllm-project/vllm-ascend/pull/23712)（open） | 多模态 / CI | 增加文本、图片、音频、混合输入、Shared KV 算子测试及部署文档。 | 完善 A3 上 E2B/E4B 多模态及图模式验证。 |

### 相关通用优化

以下为与 Gemma4 模型结构及部署场景相关的框架通用能力，不代表已完成 Gemma4 专项接入或性能验收。

| PR | 分类 | 主要改动 | 结果与范围 |
| --- | --- | --- | --- |
| [#18053 Fuse shared expert into A5 MegaMoE for W4A4 MXFP4](https://github.com/vllm-project/vllm-ascend/pull/18053)（merged） | MoE 通算融合 | 扩展 A5 MegaMoE W4A4 MXFP4 执行，完善激活类型处理和 Shared Expert 融合。 | 通用 MoE 优化能力，Gemma4 专项支持及收益待验证。 |
| [#19096 Window-capped per-group KV pools](https://github.com/vllm-project/vllm-ascend/pull/19096)（open） | KV Cache 优化 | 探索 Full/SWA 混合注意力按 Group 管理及 Window Size 约束的 KV Pool。 | 探索减少 SWA Cache 浪费并提升 Prefix Cache 容量。 |
| [#22157 Support KV-sharing layers in MooncakeConnectorV2](https://github.com/vllm-project/vllm-ascend/pull/22157)（merged） | PD 分离 | 支持共享 KV Consumer 复用 Producer 的 Cache 注册与传输。 | 为跨层 KV Sharing 模型提供 PD 分离基础能力；Gemma4 专项验证待确认。 |

## msModelSlim PR / MR 与更新

接入 Gemma4 MoE 与 Dense 的 W8A8 量化流程，完善 MXFP8/MXFP4 混合量化最佳实践，并与 vLLM-Ascend 推理端的量化权重加载及低精度执行路径衔接。

| PR / MR / 更新 | 分类 | 主要改动 | 结果与范围 |
| --- | --- | --- | --- |
| [!676 Gemma4 MoE W8A8](https://gitcode.com/Ascend/msmodelslim/merge_requests/676)（merged，沿用原记录） | MoE 量化 | 接入 MoE Adapter、敏感层分析前向和 W8A8 最佳实践。 | 支持 26B-A4B W8A8 量化。 |
| [!718 Gemma4 Dense W8A8](https://gitcode.com/Ascend/msmodelslim/merge_requests/718)（状态待核实） | Dense 量化 | Gemma4 31B Dense W8A8 相关适配。 | 量化能力见官方更新记录；MR 正文及合入状态尚未直接核实。 |
| [2026-09-02 Gemma4 Dense MXFP8/MXFP4](https://gitcode.com/Ascend/msmodelslim/tree/master) | Dense 混合量化 | 完善 31B Dense MXFP8/MXFP4 混合量化最佳实践。 | 支持低比特量化权重生成，衔接 Ascend 950 推理部署。 |
| [2026-09-02 Gemma4 MoE MXFP8/MXFP4](https://gitcode.com/Ascend/msmodelslim/tree/master) | MoE 混合量化 | 完善 26B-A4B MoE MXFP8/MXFP4 混合量化最佳实践。 | 扩展 MoE 模型低比特量化方案。 |

---

更新日期：2026-12-06。PR 状态以对应仓库为准；Release 分支合入不等同于 main 合入，PR 中的性能及精度数据仅代表其对应验证环境。msModelSlim 更新日期沿用原 Wiki，具体混合量化 MR 编号待补充。
