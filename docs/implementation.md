# Financial Agent Quality Harness v2.3

面向财报问答的 AI 应用质量评测学习工程。核心目标：**不只验证答案，还验证工具执行、数据来源、异常处理、系统稳定性与质量门禁**。全部财报均为虚构样例，不用于投资决策。

从仓库根目录运行下列命令。

## 1. 快速运行（Mac/Linux，Python 3.10+）

在解压得到的 agent-quality-harness 目录下：
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py
python evaluate_retrieval.py
python -m unittest discover -v
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```
浏览器访问 http://127.0.0.1:8000/docs ，可直接使用 Swagger UI 输入 JSON 试用接口。

默认是 **demo 离线模式**，无需 API key。它仅能回答 /demo/cases 列出的脚本化样例，不是一个能处理任意问题的大模型。示例：
```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/demo/cases
curl -s http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"北辰科技2025年相对2024年的营收增长率是多少（百分数）？"}'
curl -N http://127.0.0.1:8000/query/stream \
  -H 'Content-Type: application/json' \
  -d '{"query":"北辰科技2025年相对2024年的营收增长率是多少（百分数）？"}'
curl -s http://127.0.0.1:8000/metrics
```

## 2. 接入真实 DeepSeek API（显式启用，可能产生 API 费用）

停止 demo 服务（Ctrl+C），在自己的终端输入 key。不要将 key 放到源码、日志或 Git 仓库，也不用发给别人。
```bash
echo "输入 DeepSeek API key（不会回显）："
read -s DEEPSEEK_API_KEY
echo
export DEEPSEEK_API_KEY
# 如实际账户需其他兼容 URL/模型名，可设置 DEEPSEEK_API_URL、DEEPSEEK_MODEL。
export AGENT_MODE=live
python evaluate.py --live --output eval_live.json
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```
真实模型评测只运行 8 条正常/边界业务用例，其余为故障注入回归。默认兼容端点与模型可以配置。**v2 开发者在 Mac 上完成真实模型评测 5/6；v2.1 新版评测 7/7 通过。v2.2 的两条 FAISS 联调专项用例已由开发者报告通过；完整 8 条真实模型评测尚无新版结果。** 本地假兼容 HTTP 服务已验证工具调用请求及工具结果回传。HTTP 单次 timeout 上限 20 秒，并根据剩余运行预算限制 timeout；不是严格硬实时总超时，阻塞中的线程不会强行结束。

## 3. 架构与技术决策

```text
HTTP /query 或 /query/stream
             |
FastAPI + 请求校验 + 有界并发准入 (429)
             |
ThreadPoolExecutor (max_workers == max_inflight)
             |
Agent Harness
   |-- 模型适配器（DeepSeek HTTP / 脚本化回归模型）
   |-- Function Calling + 工具白名单 + strict JSON 校验
   |-- 精确公司/年份 get_report
   |-- search_reports 检索索引（默认 TF-IDF；可选本地 FAISS）
   |-- Decimal 确定性指标计算 + 来源/数值守卫
   |-- 限制步数/工具次数、执行事件、取消检查
             |
    JSON / SSE 事件 / 进程内 metrics
```

- 每次请求独立工具执行状态；共享只读检索索引，一次初始化。可通过 session_id 恢复有限的对话上下文。
- 线程池和在途请求数绑定。达到上限直接拒绝新请求，不让任务堆积在无界等待队列。单个客户端断开时，不能把正在阻塞的模型调用当作已结束；在 SSE 断开或等待任务取消后检查取消标志，容量仍在 worker 真正退出后释放。
- SSE 是**执行事件流**（accepted/model_start/model_complete/tool/result），不是模型逐 token 输出。两次事件间长时间无数据时发送心跳；没有重连重放功能。
- 结构化数值必须由引用的财报或真实运行过的计算工具支持。只能约束结构化字段，不能证明自由文本回答完全忠实，也不能判定所有用户意图是否被满足。
- /metrics 统计进程内接收、拒绝、完成、异常状态、工具调用、最近 512 次运行延迟；不在全局状态存储用户请求内容、API key 或完整对话。
- API 使用本地 SQLite 保存完成的会话轮次；没有登录鉴权、跨进程会话互斥、多实例共享状态或数据保留策略。仅适合作为单进程本地学习工程，不直接暴露公网。

## 4. 检索与质量评测

默认 **char-ngram TF-IDF** 归一化稀疏向量余弦计算，可独立复测，不需要神经网络。严格按指定公司/年份过滤后排序。对于确定性结构化财报字段，保留 exact get_report；对于自然语言检索，暴露 search_reports 工具。

与已有 FAISS 项目整合时，可启用可选密集向量后端（需安装依赖并提供本地模型目录）：
```bash
python -m pip install -r requirements-faiss.txt
python evaluate_retrieval.py --model-path /path/to/local/bge-model --output faiss_retrieval_report.json
FAISS_MODEL_PATH=/path/to/local/bge-model python -m uvicorn server:app --host 127.0.0.1 --port 8000
```
该适配器使用 SentenceTransformer 的归一化 embedding，并以 FAISS IndexFlatIP 进行全库精确内积检索；有 metadata 过滤时在候选向量子集精确打分。非 ANN。只允许本地模型目录，不主动下载模型。**开发者已在 Mac 上实际运行密集检索评测，8/8 通过（Recall@1 0.917、Recall@3 1.000、MRR@3 1.000）。** 该仓库的离线验证不依赖 FAISS 或模型权重。

- evaluate.py：20 条脚本化回归，新增检索调用、正确引用但错误数值、未计算指标、缺少必要引用。检查状态、结果、引用、工具过程及阻断行为。
- evaluate_retrieval.py：6 条有相关文档的标注查询 + 2 条无结果查询，计算 Recall@1、Recall@3、MRR@3；缺失公司/年份不得返回无关数据。
- test_*.py：29 项 unittest，包括评测器反例、检索/取消、API 验证、SSE、并发过载、真实 HTTP 模型传输协议（本地假兼容端点）。
- .github/workflows/regression.yml：GitHub Actions 质量门禁配置，尚未推送执行。任何评测失败都返回非零退出码。

## 5. 本地负载测试

默认 benchmark.py 仅允许 loopback HTTP 且检查 demo 模式；绝不用于实时 API 压测。
```bash
AGENT_MODE=demo AGENT_MAX_INFLIGHT=4 AGENT_DEMO_STEP_DELAY_MS=15 \
  python -m uvicorn server:app --host 127.0.0.1 --port 8000
# 新终端，先激活同一个 venv
python benchmark.py --requests 40 --concurrency 4 --output benchmark_report_normal.json
python benchmark.py --requests 80 --concurrency 8 --output benchmark_report_overload.json
```
本地模拟延迟为每次模型调用 15 ms，不是大模型推理。成功吞吐、拒绝数及 P95 是本机短测数据，不代表线上系统性能。过载例中的请求快速连续提交，不做重试或退避，因此拒绝占比高是预期的快速拒绝行为。服务器指标是从进程启动至今累计统计量。

## 6. 本次验证结果

历史离线结果：20/20 场景回归、8/8 检索场景、20/20 unittest；仅 5 份虚构财报的小样本，不能作为真实业务准确率。真实 Uvicorn TCP HTTP 与 SSE 联调成功。测试中注入 15 ms/模型调用的模拟延迟，最大在途 4，4 并发 40 个请求全成功；8 并发 80 个突发请求通过 4 个、429 拒绝 76 个，无其他错误。两个负载场景为同一进程内连续单次短测。

## 7. v2.1：区分业务结果与工具路径

真实 v2 评测中，普通“检索北辰科技2025年财报”请求通过 get_report 精确定位，答案、引用、工具调用均正确，但 evaluator 强制 search_reports，因此错误归因为执行路径失败。

- lookup_route：保留原始普通业务请求，允许 get_report 或 search_reports；必须真实取得标注的公司、年份、来源 ID 及营收。
- retrieval：明确要求 search_reports，同时验证检索命中包含正确的记录。仅 get_report 不通过；调用 search_reports 却取得错误记录，再通过 get_report 得到正确答案也不通过。
- 增长率/净利率等业务用例同样允许等价的数据查询路径，但计算工具及来源证据仍然是硬条件。
- 新增 --case 参数支持只重跑指定用例，执行真实小规模回归时避免无谓的 API 调用。

本次离线回归通过；新评测集增加了 1 条用例，旧 5/6 与新版通过率不能直接比较。必须重测后再报告新版真实模型指标。

## 8. v2.2：真实模型 + FAISS 端到端评测

```bash
python evaluate.py --live --model-path ~/Desktop/agent/models/bge-small-zh-v1.5 \
  --case retrieval --case retrieval_full_index --output eval_live_faiss.json
```
传入 model-path 后显式构建一次 FAISS 后端并注入全部运行，不会自动退化成 TF-IDF。报告顶层记录 retrieval_backend，工具结果中记录 backend 和 search_scope。retrieval_full_index 要求不加元数据过滤，验证全库 IndexFlatIP 路径，而 retrieval 可测试带元数据过滤的路径；后者为候选子集精确内积，不保证直接调用全库 FAISS search。

v2.2 的两条真实模型 + FAISS 专项用例已由开发者报告通过。另有 Mac 验证 v2.1 DeepSeek 7/7 与独立 FAISS 检索 8/8；完整 v2.2 真实评测未报告。v2.2 离线回归 20/20，检索基线 8/8，unittest 20/20。指标仅来自 5 份虚构文档，不能泛化至真实业务。

## 9. v2.3：会话管理与 SQLite 持久化

- `POST /sessions` 创建独立会话并返回服务端生成的 session_id。
- `POST /query` 和 `POST /query/stream` 可选传 session_id；不传仍为原来的无状态调用。会话不存在返回 404。
- 每次执行从 SQLite 读取最近最多 4 个完整轮次，限制历史消息正文共 6000 字符（并非 token 预算），单条历史回答最多 1800 字符。使用正常 user/assistant 消息，不恢复旧工具调用和权限。当前轮重新检索和计算，才允许引用和结构化数值通过现有守卫。
- 仅保存 status 为 ok 或 insufficient_data 且存储前未发现取消的完整轮次。存储后才返回 persisted=true 和 turn 序号；其他结果不进入会话历史。写入失败返回 session_store_error 和 persisted=false。客户端断开不保证撤销已经完成的事务。
- SQLite 使用 WAL、每次操作独立连接、参数化 SQL、唯一 request_id 和原子事务分配轮次。默认 data/agent_sessions.sqlite3，可通过 AGENT_DB_PATH 设置。GET /sessions/{session_id} 返回最近 20 个已提交轮次，按时间顺序。
- 同一会话同时只能有一个运行中的请求（409）；不同会话可以并行但仍受全局在途上限约束（429）。会话占用在工作线程完成后释放。
- 这是单进程对话记忆，不是 Agent 执行 checkpoint。重启能恢复已提交对话，不能从中途工具节点恢复；无用户认证、跨进程会话锁、自动清理或历史加密，禁止公网部署。单机数据库记录也会随时间增长。
- demo 模式仅额外支持固定追问“那它2025年的净利率是多少？”，根据历史 user 消息选公司；不是通用多轮理解能力。

运行（先停止旧服务）：
```bash
# 在项目目录内，已激活虚拟环境且已 export DEEPSEEK_API_KEY
AGENT_MODE=live FAISS_MODEL_PATH="$HOME/Desktop/agent/models/bge-small-zh-v1.5" \
  python -m uvicorn server:app --host 127.0.0.1 --port 8000
# 另开一个终端，在同一项目目录内运行
python evaluate_sessions.py --live --output eval_sessions_live.json
```
不使用真实 API 时，启动 demo 服务，并运行 `python evaluate_sessions.py`（不加 --live）。评测会创建两个隔离会话，分别询问北辰、远帆并使用相同的代词追问，再检查已提交历史；只验证 4 个模型请求、2 个历史检查的小样本。下游工具和引用都要正确，不能仅以模型输出的文字判断通过。

本地验证：原 20/20 离线评测、8/8 检索基线、29/29 unittest。会话新增 9 项测试（历史隔离、关闭并重启应用、历史预算、旧引用阻断、404、同会话冲突、SSE 提交、错误不落库和事务回滚）。真实 Uvicorn HTTP + demo 会话评测 6/6。开发者在 Mac 上随后执行真实会话评测，报告 6/6（4 个业务请求、2 个历史检查），详见 [validation.md](validation.md)。
