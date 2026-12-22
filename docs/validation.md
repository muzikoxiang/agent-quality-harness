# Evaluation record

## 离线可重复验证

- `python evaluate.py`：20 条脚本化业务及故障注入用例；既检查结果状态、数值、引用，也检查工具实际结果和执行路径。
- `python evaluate_retrieval.py`：TF-IDF 基线 8/8；Recall@1 0.917，Recall@3 1.000，MRR@3 1.000。指标计算排除 2 条标注无相关文档的查询。
- `python -m unittest discover -v`：29 项，包括会话隔离、重启恢复、历史预算、旧引用阻断、并发冲突、SSE、事务回滚。
- `python evaluate_sessions.py`：启动本地 demo HTTP 服务后执行 4 个脚本模型问答和 2 个历史检查。

具体输出见 [offline-validation.txt](offline-validation.txt)。

## 开发者 Mac 本地执行结果

下列数字来自开发过程中的终端输出或开发者确认，并非本仓库离线执行时重新调用真实模型得到：

| 版本/工具 | 范围 | 报告结果 |
|---|---|---|
| v2.1 `evaluate.py --live` | 7 个业务案例 | 7/7；tool protocol success 12/12 |
| `evaluate_retrieval.py --model-path ...` | 8 个检索场景（BGE-small-zh-v1.5 + FAISS） | 8/8；Recall@1=0.917；Recall@3=1.000；MRR@3=1.000 |
| v2.2 `evaluate.py --live --model-path ... --case retrieval --case retrieval_full_index` | 2 个真实模型与稠密检索专项 | 开发者报告通过；未提供完整报告 JSON |
| v2.3 `evaluate_sessions.py --live --output eval_sessions_live.json` | 4 个真实模型业务请求 + 2 个会话历史检查 | 6/6 |

v2.3 开发者提供的终端输出：

```text
PASS first_company {'revenue': 125}
PASS other_company {'profit_margin': 10.0}
PASS follow_up_a {'profit_margin': 16.0}
PASS follow_up_b {'profit_margin': 10.0}
PASS history_a
PASS history_b
6/6 passed
```

原始 API 和 FAISS 评测 JSON 仍保留在开发者本地，本仓库仅记录已提供的结果，不生成仿造的真实 API 报告。若发布原始报告，请先检查是否包含隐私或凭据。

## 不适合比较的数据

- v2.0 真实业务评测原为 5/6，失败原因是 evaluator 对本可用精确查询的普通请求强制要求 search_reports；v2.1 分离业务目标与指定工具测试后为 7/7。测试集合不同，不能称为同一基准上的准确率提升。
- v2.2 两条专项通过不等于新版全部 8 条真实业务案例均通过。
- 5 份虚构文档的检索得分不代表大规模真实知识库表现，不能泛化。
- 负载测试脚本仅请求 loopback 的 demo 服务，用注入的模拟延迟做短测，不测试真实 LLM 负载或公网吞吐。
