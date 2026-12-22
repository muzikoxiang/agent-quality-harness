"""FastAPI service for the Agent Harness.

Run with python -m uvicorn server:app --host 127.0.0.1 --port 8000.
Default mode is scripted offline demo. Live mode is explicitly opt-in.
"""
from __future__ import annotations

import asyncio
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
import json
import math
import os
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from evaluate import ScriptedModel, cases, call, final, report
from harness import DeepSeekModel, REPORTS, RunResult, run
from retrieval import FaissIndex, LexicalIndex, documents_from_reports
from session_store import SessionStore


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=1024)
    session_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")

    @field_validator("query")
    @classmethod
    def not_blank(cls, value: str):
        if not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()


class Admission:
    """Single-event-loop admission control; no unbounded executor queue.

    A slot is released only when the worker actually finishes, not when
    the client disconnects or cancels its await.
    """
    def __init__(self, max_inflight):
        self.limit = max_inflight
        self.active = 0
        self.accepted = 0
        self.rejected = 0
        self.completed = Counter()
        self.recent_latency = deque(maxlen=512)
        self.total_tools = 0
        self.blocked_calls = 0

    def admit(self):
        if self.active >= self.limit:
            self.rejected += 1
            return False
        self.active += 1
        self.accepted += 1
        return True

    def release(self, result):
        self.active -= 1
        self.completed[result["result"]["status"]] += 1
        self.recent_latency.append(result["result"]["latency_ms"])
        self.total_tools += result["result"]["tool_calls"]
        self.blocked_calls += result["result"]["blocked_calls"]

    def snapshot(self):
        values = sorted(self.recent_latency)
        p95 = values[math.ceil(len(values)*0.95)-1] if values else None
        return {"max_inflight":self.limit, "active":self.active,
                "accepted":self.accepted, "rejected":self.rejected,
                "completed":sum(self.completed.values()), "statuses":dict(self.completed),
                "recent_latency_samples":len(values), "recent_latency_p95_ms":p95,
                "tool_calls":self.total_tools, "blocked_calls":self.blocked_calls}


DEMO_CASES = {c.query: c for c in cases() if c.live}


FOLLOW_UP = "那它2025年的净利率是多少？"


class FollowUpDemo:
    """A deterministic context-sensitive fixture, not general conversation AI."""
    def __init__(self):
        self.model = None

    def complete(self, messages, tools):
        if self.model is None:
            previous = [m["content"] for m in messages[:-1] if m["role"] == "user"]
            company = next((c for q in reversed(previous)
                            for c in ("北辰科技", "远帆科技") if c in q), None)
            if company is None:
                self.model = ScriptedModel([final(status="insufficient_data")])
            else:
                ident, margin = ("BC-2025", 16) if company == "北辰科技" else ("YF-2025", 10)
                self.model = ScriptedModel([report(company),
                    call("profit_margin", {"report_id":ident}, "call_2"),
                    final({"profit_margin":margin}, [ident])])
        return self.model.complete(messages, tools)


def demo_factory(query):
    if query == FOLLOW_UP:
        return FollowUpDemo()
    case = DEMO_CASES.get(query)
    if case is None:
        # A deterministic fixture, not an LLM that can answer arbitrary queries.
        return ScriptedModel([{"content":json.dumps(
            {"status":"error","answer":"离线演示仅支持 /demo/cases 中的示例题。",
             "values":{},"citations":[]},ensure_ascii=False)}])
    model = ScriptedModel(case.replies)
    delay = int(os.getenv("AGENT_DEMO_STEP_DELAY_MS", "0"))
    if not 0 <= delay <= 1000:
        raise ValueError("AGENT_DEMO_STEP_DELAY_MS must be 0..1000")
    if not delay:
        return model

    class DelayedDemo:
        def complete(self, messages, tools):
            time.sleep(delay/1000)
            return model.complete(messages, tools)

    return DelayedDemo()


def create_app(model_factory=None, index_factory=None, mode=None, max_inflight=None, db_path=None):
    mode = mode or os.getenv("AGENT_MODE", "demo")
    if mode not in ("demo", "live"):
        raise ValueError("AGENT_MODE must be demo or live")
    limit = max_inflight if max_inflight is not None else int(os.getenv("AGENT_MAX_INFLIGHT","4"))
    if not 1 <= limit <= 64:
        raise ValueError("AGENT_MAX_INFLIGHT must be between 1 and 64")

    @asynccontextmanager
    async def lifespan(app):
        records = documents_from_reports(REPORTS)
        if index_factory is not None:
            index = index_factory(records)
        elif os.getenv("FAISS_MODEL_PATH"):
            index = FaissIndex(records, os.environ["FAISS_MODEL_PATH"])
        else:
            index = LexicalIndex(records)
        factory = model_factory
        if factory is None:
            if mode == "live":
                key = os.getenv("DEEPSEEK_API_KEY")
                if not key:
                    raise RuntimeError("DEEPSEEK_API_KEY required with AGENT_MODE=live")
                url = os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")
                name = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
                factory = lambda _: DeepSeekModel(key, url, name)
            else:
                factory = demo_factory
        store = await asyncio.to_thread(SessionStore, db_path or os.getenv(
            "AGENT_DB_PATH", "data/agent_sessions.sqlite3"))
        app.state.store = store
        app.state.active_sessions = set()
        executor = ThreadPoolExecutor(max_workers=limit, thread_name_prefix="agent")
        admission = Admission(limit)
        app.state.index, app.state.factory = index, factory
        app.state.executor, app.state.admission = executor, admission
        try:
            yield
        finally:
            await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)

    app = FastAPI(title="Financial Agent Quality Harness", version="2.3", lifespan=lifespan)

    async def check_session(ident, state):
        if ident is not None:
            try:
                exists = await asyncio.to_thread(state.store.exists, ident)
            except Exception:
                raise HTTPException(503, "Session store unavailable")
            if not exists:
                raise HTTPException(404, "Session not found")

    async def submit(query: str, request: Request, events=None, session_id=None):
        state = request.app.state
        await check_session(session_id, state)
        admission = state.admission
        # From here to submission there is no await; reservation is atomic within
        # one event loop, including both JSON and SSE requests.
        if session_id is not None and session_id in state.active_sessions:
            raise HTTPException(409, "Session already has an active request")
        if not admission.admit():
            raise HTTPException(status_code=429, detail="Agent concurrency limit reached",
                                headers={"Retry-After":"1"})
        if session_id is not None:
            state.active_sessions.add(session_id)
        request_id = uuid.uuid4().hex
        cancelled = threading.Event()
        loop = asyncio.get_running_loop()

        def push(event):
            if events is not None:
                try:
                    loop.call_soon_threadsafe(events.put_nowait, event)
                except RuntimeError:
                    pass  # Application shutdown, not a worker failure.

        def worker():
            persisted = False
            turn = None
            try:
                history = state.store.history(session_id) if session_id else None
            except Exception:
                result = RunResult("session_store_error", "", {}, [], [], 0, 0, 0, 0, 0.0)
            else:
                try:
                    result = run(state.factory(query), query, index=state.index,
                                 on_event=push, cancelled=cancelled.is_set, history=history)
                except Exception:
                    result = RunResult("internal_error", "", {}, [], [], 0, 0, 0, 0, 0.0)
                if session_id and result.status in ("ok", "insufficient_data") and not cancelled.is_set():
                    try:
                        turn = state.store.append(session_id, request_id, query, result)
                        persisted = True
                    except Exception:
                        result.status = "session_store_error"
                        result.trace.append({"event":"session_store_error"})
            return {"request_id":request_id, "mode":mode, "session_id":session_id,
                    "persisted":persisted, "turn":turn,
                    "retrieval_backend":state.index.name, "result":asdict(result)}

        try:
            fut = loop.run_in_executor(state.executor, worker)
        except Exception:
            admission.active -= 1
            admission.accepted -= 1
            state.active_sessions.discard(session_id)
            raise

        def completed(finished):
            # This callback executes on the event loop.
            try:
                result = finished.result()
            except (Exception, asyncio.CancelledError):
                result = {"request_id":request_id,"mode":mode,
                          "session_id":session_id,"persisted":False,"turn":None,
                          "retrieval_backend":state.index.name,
                          "result":asdict(RunResult("internal_error","",{},[],[],0,0,0,0,0.0))}
            state.active_sessions.discard(session_id)
            admission.release(result)
            if events is not None:
                events.put_nowait({"event":"result","data":result})

        fut.add_done_callback(completed)
        return request_id, fut, cancelled

    @app.get("/health")
    async def health(request: Request):
        return {"status":"ok","mode":mode,"retrieval_backend":request.app.state.index.name}

    @app.get("/demo/cases")
    async def demo_cases():
        return {"queries":list(DEMO_CASES), "session_follow_up":FOLLOW_UP}

    @app.get("/metrics")
    async def metrics(request: Request):
        return {"mode":mode, **request.app.state.admission.snapshot()}

    @app.post("/sessions", status_code=201)
    async def create_session(request: Request):
        try:
            ident = await asyncio.to_thread(request.app.state.store.create)
        except Exception:
            raise HTTPException(503, "Session store unavailable")
        return {"session_id":ident}

    @app.get("/sessions/{session_id}")
    async def read_session(session_id: str, request: Request):
        state = request.app.state
        await check_session(session_id, state)
        try:
            turns = await asyncio.to_thread(state.store.read, session_id)
        except Exception:
            raise HTTPException(503, "Session store unavailable")
        return {"session_id":session_id, "turns":turns}

    @app.post("/query")
    async def query(body: QueryRequest, request: Request):
        _, future, cancel = await submit(body.query, request, session_id=body.session_id)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            cancel.set()
            raise

    @app.post("/query/stream")
    async def query_stream(body: QueryRequest, request: Request):
        # Each job emits at most 2*max_steps + max_tool_calls + terminal events,
        # so the queue remains bounded by the Harness budgets.
        events = asyncio.Queue()
        request_id, future, cancel = await submit(body.query, request, events, body.session_id)
        def frame(kind, payload):
            return f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        async def stream():
            try:
                yield frame("accepted", {"request_id":request_id, "mode":mode, "session_id":body.session_id})
                while True:
                    try:
                        event = await asyncio.wait_for(events.get(), timeout=5)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    kind = event["event"]
                    yield frame(kind, event.get("data", event))
                    if kind == "result":
                        return
            finally:
                if not future.done():
                    # A running model call cannot be forcibly interrupted.
                    # It still occupies a slot until the worker really exits.
                    cancel.set()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control":"no-cache",
                                          "X-Accel-Buffering":"no"})

    return app


app = create_app()
