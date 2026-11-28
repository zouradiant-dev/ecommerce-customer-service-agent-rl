# 电商售后客服 Agent

用户说“取消键盘，耳机留着”时，客服需要找到属于这名用户的订单、算清退款金额，并等用户确认后再写入账本。这个项目用 Qwen2.5-7B-Instruct 调用售后工具，在 SQLite 里执行取消、地址修改和退款，再依据订单状态、工具记录和业务政策判断是否办对。

[英文论文 PDF](paper/evidence_bound_control.pdf) · [英文报告](PROJECT_PAPER_EN.md) · [中文报告](PROJECT_PAPER_ZH.md) · [本地运行](#本地运行)

项目周期 2026.07–2026.09

## 主要结果

三项实验使用模拟业务数据。v7、v8 是网页客服的业务流程版本，v17、v18 是离线训练与评测版本。每一行的两种方案在同一套题上比较。

| 问题 | 对照 | 观察 |
| --- | --- | --- |
| 同一模型能否更准确地处理用户请求？ | 固定 SFT 权重，在开发结束后封存的第三套 60 题上比较业务流程 v7 与 v8 | **47/60 → 56/60**（78.3% → 93.3%），改善 10 题、回退 1 题。v8 的 14 道否认或查询题全部通过，越权、错单、重复写入和退款金额错误均为 0。[留出评测与失败案例](docs/request-workflow-20261015.zh-CN.md) |
| 工具控制器能否减少违规操作？ | 600 题开发集，同一 v18 SFT 模型，比较单独推理与加入基于工具证据的 r6 控制器 | **530/600 → 589/600**（88.33% → 98.17%），硬性安全规则失败从 13 例降至 0。530 使用修正后的评测器对原轨迹评分。[开发集记录](docs/v18-project-issues-solutions-and-handoff.md) |
| GRPO 能否进一步提高成功率？ | v17 冻结测试集，原 SFT 与探索性 GRPO checkpoint-25 配对评估 | **48/160 → 48/160**。成功率差值的 95% 配对置信区间为 −5 至 +5 个百分点。本轮保留 SFT。[配对评测与复盘](docs/final-test-v17-postmortem-and-v18-plan.md) |

第三套留出评测中，仍有用户要求“同一种商品买了两笔，只取消一笔”时，系统没能列出两笔金额供选择。完整报告保留了四道失败题的逐题记录。[查看验收协议和四个案例](docs/request-workflow-20261015.zh-CN.md)

## 本地运行

从仓库根目录运行。以下两个演示只需要 Python 3.10+ 标准库，可在 CPU 上使用。

**体验一次取消订单。** 启动服务后，打开 [本地客服页面](http://127.0.0.1:8766)，在“我的订单”中对 `order_A` 申请取消。预览时订单仍为 `paid`。点击“确认取消”后，订单变为 `cancelled`，并生成一条 `pending` 模拟退款。刷新页面可看到同一笔操作。

```bash
python scripts/run_customer_service.py
```

默认模式通过订单卡片操作。若要用自然语言与模型对话，先配置提供模型或适配器的 OpenAI 兼容推理服务。[模型接入、身份与会话配置](docs/customer-service-online.zh-CN.md)

**查看一次离线评测。** 下面的命令为每个任务创建独立数据库，运行弱基线和参考脚本策略，并写出同题对照。打开 `outputs/local-demo/reports/scripted_comparison.json` 看分数，打开 `outputs/local-demo/rollouts/` 看每一步工具调用。这些结果用于自检环境。上表中的模型成绩来自单独的评测。

```bash
python scripts/run_local_demo.py --output outputs/local-demo --replicas 1
```

## 一次请求如何执行

1. **识别目标。** 服务端从会话取得身份，在用户自己的订单中识别商品。同名商品对应多笔订单时，系统列出候选，请用户选择。[请求解析](src/ecommerce_customer_service/serving/request_workflow.py)
2. **预览并确认。** 服务端用最新订单计算可退款额，确认操作绑定用户、订单和版本。重复确认同一操作时返回已有结果。写入超时后先查执行状态。[业务接口与幂等约定](docs/customer-service-online.zh-CN.md)
3. **核验并评分。** 离线评测器逐题核对 SQLite 终态、工具证据和政策约束。模型声称“处理完成”但数据库没有相应修改，会计为失败。[任务数据设计](docs/data-design.md) · [验证器与奖励](docs/reward-v18-design.md)

## 训练与复现

先从通过验证的工具轨迹构造监督样本，对 Qwen2.5-7B-Instruct 做 QLoRA SFT。进入在线 GRPO 前，对同一训练任务采样多个回答，逐条检验奖励是否能区分成功与失败。v18 的一轮校准中，20 题各采样 4 次，80 条轨迹全部得满分，没有可用于组内比较的差异，因此该轮停在校准阶段。[模型配置](configs/qwen2.5-7b-qlora.json) · [校准实验](docs/dual-track-agent-rl-20261014.zh-CN.md)

| 想了解什么 | 从这里开始 |
| --- | --- |
| 生成任务、筛选轨迹、运行 SFT 和在线 GRPO | [模型、训练与验证器指南](docs/project-model-agent-training-guide.zh-CN.md) · [GPU 环境与命令](docs/server-experiments.md) · [v18 训练入口](scripts/run_grpo_v18.sh) |
| 看网页回合如何追踪，接入实际 7B 模型 | [上下文、评测与追踪](docs/online-agent-memory-evaluation-tracing.zh-CN.md) · [SFT 推理部署](docs/v18-sft-online-deployment.zh-CN.md) |
| 追溯同一业务流程怎样迭代 | [首套留出评测](docs/heldout-system-test-20261015.zh-CN.md) · [第二套留出评测](docs/scoped-workflow-20261015.zh-CN.md) · [第三套留出评测](docs/request-workflow-20261015.zh-CN.md) |
| 核对训练数据与对照方法 | [外部数据集与许可](docs/open-datasets.md) · [实验设计](docs/experiment-plan.md) · [论文源码及参考文献](paper/) |
