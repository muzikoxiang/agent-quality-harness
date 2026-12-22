# Financial Agent Quality Harness

**Python · DeepSeek · Function Calling · BGE · FAISS · FastAPI · SQLite**

一个面向财报问答的智能体执行与质量评测项目。重点不是让模型直接生成金融答案，而是通过可验证的工具调用、数据来源、计算结果、执行预算和回归测试约束 Agent 行为。财报全部为虚构数据，不用于真实投资决策。

## 核心能力

- **Agent Harness：** 对模型生成的工具请求进行白名单与参数校验；提供精确财报查询、文本检索和确定性财务指标计算；限制执行步数、工具次数与超时，记录执行 trace。
- **可验证 RAG：** 默认字符 n-gram TF-IDF 检索，可选 BGE embedding + FAISS IndexFlatIP；支持公司/年份元数据过滤。财务结构化数值与引用必须指向本轮已获得的证据或实际计算结果。
- **服务化：** FastAPI、线程池与有界并发准入，过载返回 429；SSE 推送执行事件，暴露进程内 metrics。
- **多轮会话：** SQLite WAL 持久化、会话隔离、有限历史上下文、同会话并发冲突控制（409）。恢复已完成对话，不恢复中途执行状态。
- **质量评测：** 业务结果与工具执行路径分开检验；覆盖错误参数、伪造引用、错误数值、预算超限、超时、检索与会话隔离。

## 架构

```mermaid
flowchart LR
    A["HTTP / SSE 客户端"] --> B["FastAPI / 有界准入"]
    B --> C["线程池 / Agent Harness"]
    C <-->|消息 / Function Calling| D["DeepSeek 或脚本模型"]
    C --> E["工具校验与执行"]
    E --> F["精确查询 / TF-IDF / FAISS"]
    E --> G["确定性指标计算"]
    F --> H["引用与数值守卫"]
    G --> H
    H --> C
    C <-->|完整轮次 / 有限历史| S[(SQLite)]
    C --> B
```

每轮工具状态独立；历史仅用于理解指代，不作为本轮财务证据。共享检索索引启动时构建一次。SSE 是执行事件流，并非模型逐 token 输出。

## 快速运行（无需 API Key）

Python 3.10+，macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py
python evaluate_retrieval.py
python -m unittest discover -v
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

打开 [Swagger UI](http://127.0.0.1:8000/docs)，或直接请求：

```bash
curl -s http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"北辰科技2025年营收是多少（百万元）？"}'
```

默认 demo 模式，使用确定性的脚本模型，只支持已列出的案例（`GET /demo/cases`）及固定会话追问。另开终端执行 `python evaluate_sessions.py` 验证多轮会话与隔离。

## 启用真实模型与 FAISS

将 Key 作为环境变量提供，不要写入源码或提交。以下命令使用真实 API，可能产生调用费用。

```bash
read -s DEEPSEEK_API_KEY
export DEEPSEEK_API_KEY
python -m pip install -r requirements-faiss.txt
```

自行准备本地 BGE 模型目录（例如 `BAAI/bge-small-zh-v1.5`），设置模型路径：

```bash
export FAISS_MODEL_PATH="/path/to/local/bge-small-zh-v1.5"
python evaluate_retrieval.py --model-path "$FAISS_MODEL_PATH"
python evaluate.py --live --model-path "$FAISS_MODEL_PATH" \
  --case retrieval --case retrieval_full_index
AGENT_MODE=live python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

另开终端运行 `python evaluate_sessions.py --live --output eval_sessions_live.json`。详见 [实现及复测指南](docs/implementation.md)。

## 验证结果

| 评测 | 结果 | 说明 |
|---|---|---|
| Agent 脚本化回归 | 20/20 | 验证工具、证据、异常与执行预算 |
| 单元测试 | 29/29 | 包含 API、SSE、并发、会话及传输协议 |
| BGE + FAISS 检索 | 8/8 | Recall@1 0.917、Recall@3 1.000、MRR@3 1.000 |
| Real DeepSeek v2.1 业务评测 | 7/7 | 小规模真实 API 评测 |
| v2.2 DeepSeek + FAISS 专项 | 2/2 | 两条专项用例由开发者报告通过 |
| v2.3 真实会话评测 | 6/6 | 4 个模型业务请求，2 个已提交历史检查 |

[评测口径与记录](docs/validation.md) · [本地离线回归输出](docs/offline-validation.txt)

仅 5 份虚构财报文档，检索指标针对 6 条有标注相关文档的查询；另有 2 条缺失数据用例。小样本通过率不是线上模型准确率或生产容量。上述真实 API / BGE 结果来自开发者在本地执行的报告；离线回归可通过本仓库直接复现。

## API 与代码入口

| API | 功能 |
|---|---|
| `POST /query` | JSON 问答（可带 session_id） |
| `POST /query/stream` | SSE 执行事件（可带 session_id） |
| `POST /sessions` | 创建会话 |
| `GET /sessions/{session_id}` | 读取最近已提交轮次 |
| `GET /health`、`GET /metrics` | 服务状态与进程内指标 |

```text
harness.py             # Agent 循环、模型适配器、工具及输出守卫
retrieval.py           # TF-IDF / FAISS 检索
server.py              # HTTP、SSE、并发准入与会话管理
session_store.py       # SQLite 事务与有界历史
evaluate.py            # Agent 质量回归（含真实模型可选评测）
evaluate_retrieval.py  # 检索标注评测
evaluate_sessions.py   # 多会话端到端评测
benchmark.py           # 仅本地 demo 模式压测
test_*.py              # 单元与集成回归
.github/workflows/     # 无需 API Key 的 CI 配置
docs/                  # 实现与测试文档
```

## 工程边界

- FAISS 使用精确内积检索（IndexFlatIP），不是 ANN；过滤时对候选向量精确打分。
- 验证器保证结构化字段的证据约束，不保证自由文本没有幻觉，也不判断全部用户意图。
- 目前为单进程、本地学习服务：没有用户鉴权、跨进程会话互斥、数据保留策略或任务级 checkpoint，不直接暴露到公网。
- 线程池中的阻塞模型调用不能被强行取消；离线压测不是线上 LLM 性能评测。
