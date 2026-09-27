# Gemma4 on Ascend

## 项目背景

围绕 **vLLM / vLLM-Ascend + msModelSlim**，逐步完善 Gemma4 Dense、MoE 和多模态模型在昇腾上的推理与量化支持，覆盖 Attention、ACLGraph、KV Sharing、W8A8 / MXFP4 和投机解码。模型结构、适配难点及验证范围见 [技术背景与适配细节](Gemma4-Technical-Details)，部署方式见 [Gemma4 部署教程](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Gemma4.html)。

## vLLM-Ascend PR

完善 Gemma4 在 Ascend 上的执行、量化加载与投机解码路径，修复精度和多模态兼容问题，并补充部署文档与 CI 回归。

| PR | 分类 | 主要改动 | 结果与范围 |
| --- | --- | --- | --- |
| [#8966 Ascend Support Gemma4 Model](https://github.com/vllm-project/vllm-ascend/pull/8966)（open，未合入） | 基础适配 | 探索 TND/BNSD 转换，适配 KV Sharing、RoPE 和 Linear。 | 早期探索方案，未计入主线能力。 |
| [#10643 A5 Support Gemma4](https://github.com/vllm-project/vllm-ascend/pull/10643)（merged） | 图执行 | 按层绑定 FIA Replay Metadata，处理 Workspace 差异及 MoE 兼容。 | 支持 A5 Gemma4 ACLGraph 执行。 |
| [#11091 Support Gemma4 large-head attention on A2](https://github.com/vllm-project/vllm-ascend/pull/11091)（merged） | Attention | 为 A2/A3 不支持的 Large Head 场景增加 PA 回退。 | 形成 FIA / PA 混合路径，具体回退范围取决于 Shape 与执行阶段。 |
| [#11055 Gemma4 Deployment Tutorial](https://github.com/vllm-project/vllm-ascend/pull/11055)（merged） | 部署文档 | 补充服务部署、离线推理、精度及性能评测说明。 | 提供 Gemma4 部署与验证入口。 |
| [#11536 Support Gemma4 graph execution on A2/A3](https://github.com/vllm-project/vllm-ascend/pull/11536)（merged） | 图执行 | 修复 PA/FIA 混合 Replay 参数更新和 Large Head RoPE UB 溢出。 | 支持 A2/A3 的 FULL_DECODE_ONLY 路径。 |
| [#11575 Support Gemma4 ModelSlim quantization](https://github.com/vllm-project/vllm-ascend/pull/11575)（merged） | 量化加载 | 处理 k_eq_v 缺少 v_proj 描述及 MoE Expert 命名映射。 | 补齐 W8A8_DYNAMIC 加载兼容。 |
| [#11732 Fix quantized MoE GELU activation](https://github.com/vllm-project/vllm-ascend/pull/11732)（merged） | 精度修复 | 按模型配置执行 GELU，避免误走硬编码 SwiGLU 路径。 | 修复 Gemma4 量化 MoE 激活错误。 |
| [#11791 Gemma4 E2B and E4B](https://github.com/vllm-project/vllm-ascend/pull/11791)（merged） | KV Sharing | 跳过共享 KV Consumer 层的 Cache 写入。 | 避免覆盖 Producer KV，支持 E2B/E4B 正确生成。 |
| [#11856 Add Gemma4 graph and eager nightly coverage](https://github.com/vllm-project/vllm-ascend/pull/11856)（merged） | CI 回归 | 增加 31B / 26B 的 Eager、Graph 和 GPQA-D Nightly 配置。 | 持续检查执行正确性与精度。 |
| [#12391 Add Gemma4 graph smoke tests for pull requests](https://github.com/vllm-project/vllm-ascend/pull/12391)（merged） | CI 回归 | 增加 A3 两卡 TP2 + EP + FULL_DECODE_ONLY Smoke。 | 在 PR 阶段检查启动、Capture、Replay 和生成。 |
| [#12605 Restore FIA decode mask handling](https://github.com/vllm-project/vllm-ascend/pull/12605)（merged） | 精度修复 | 恢复 FIA Decode Causal Mask 与 Sparse Mode。 | 修复 A2 Graph 精度下降及重复输出。 |
| [#12948 Support Gemma4 image token mapping](https://github.com/vllm-project/vllm-ascend/pull/12948)（merged） | 投机解码 | 补充 Gemma4 image_token_id 映射。 | 完善 EAGLE3 Draft 加载流程。 |
| [#13045 Gemma4 MTP speculative decoding](https://github.com/vllm-project/vllm-ascend/pull/13045)（merged） | 投机解码 | 接入 Gemma4Proposer，处理多组 KV、Block Table 和 Q-only RoPE。 | 支持 A5 MTP；PR 验证对象为 31B-it + Assistant。 |
| [#14607 Add W4A4 MXFP4 quantization support for Gemma4 multimodal](https://github.com/vllm-project/vllm-ascend/pull/14607)（merged） | 多模态量化 | 补齐 Vision Scale、非对齐维度、dtype 和 MoE GELU 重新量化。 | 完善 W4A4 MXFP4 多模态加载与执行路径。 |
| [#15806 Initialize _enable_mm_lora for Gemma4 multimodal](https://github.com/vllm-project/vllm-ascend/pull/15806)（merged） | 多模态修复 | 初始化 Ascend 多模态实现中的 _enable_mm_lora。 | 修复 MMMU-Pro 等场景的属性缺失错误。 |
| [#16110 Fix Gemma4 MoE W4A4 MXFP4 loading with TP1, TP2, and TP4](https://github.com/vllm-project/vllm-ascend/pull/16110)（merged） | 量化加载 | 修复 MXFP4 Logical dtype、奇数 Scale Group 和不均匀 TP 分片。 | 补齐多 TP 加载兼容；真机验证范围见详情页。 |

## msModelSlim PR / MR 与更新

接入 Gemma4 MoE 与 Dense 的 W8A8 量化流程，并完善 MXFP8/MXFP4 混合量化最佳实践，衔接 vLLM-Ascend 推理端。

| PR / MR / 更新 | 分类 | 主要改动 | 结果与范围 |
| --- | --- | --- | --- |
| [!676 Gemma4 MoE W8A8](https://gitcode.com/Ascend/msmodelslim/merge_requests/676)（merged） | MoE 量化 | 接入 MoE Adapter、敏感层分析前向和 W8A8 最佳实践。 | 支持 26B-A4B W8A8 量化。 |
| [!718 Gemma4 Dense W8A8](https://gitcode.com/Ascend/msmodelslim/merge_requests/718)（状态待核实） | Dense 量化 | Gemma4 31B Dense W8A8 相关适配。 | 官方公告确认量化能力；MR 正文及合入状态尚未直接核实。 |
| [2026-09-02 MXFP8/MXFP4 混合量化最佳实践](https://gitcode.com/Ascend/msmodelslim/tree/master) | 混合量化 | 完善 31B Dense 与 26B-A4B MoE 的 MXFP8/MXFP4 混合量化最佳实践。 | 官方更新记录，扩展低比特量化方案。 |

状态核对日期：2026-09-27。详细改动、证据来源及各项验证条件见 [技术背景与适配细节](Gemma4-Technical-Details)。
