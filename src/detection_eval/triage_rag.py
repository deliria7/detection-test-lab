"""Local graph for evidence-first regression diagnosis with MCP and RAG."""
from __future__ import annotations

import hashlib
import os
from contextlib import closing
import json
import sys
import time
from functools import lru_cache, partial
from pathlib import Path
from threading import Lock
from typing import TypedDict

import anyio
import numpy as np
import onnxruntime as ort
from langgraph.graph import END, START, StateGraph
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from qdrant_client import QdrantClient, models
from tokenizers import Tokenizer

from detection_eval.triage_agent import TriageAgent
from detection_eval.triage_tools import PROJECT_ROOT, TOOLS_SCHEMA

CACHE = PROJECT_ROOT / ".cache/triage"
MANUAL = PROJECT_ROOT / "docs/回归诊断手册.md"
MODEL_LOCK = Lock()


class State(TypedDict, total=False):
    question: str
    run_id: str
    jmeter_run_id: str
    root: Path
    result: dict
    tools: list[str]
    hits: list[dict]
    generation: dict


async def diagnose_mcp(state: State):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-X", "utf8", "-m", "detection_eval.triage_mcp", str(state["root"] / "reports")],
        env={"PYTHONPATH": str(PROJECT_ROOT / "src"), "PYTHONUTF8": "1"},
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        with anyio.fail_after(60):
            await session.initialize()
            names = sorted(t.name for t in (await session.list_tools()).tools)
            if set(names) != {t["function"]["name"] for t in TOOLS_SCHEMA}:
                raise RuntimeError("MCP 工具列表与归因工具定义不符")

            def dispatch(name, arguments):
                reply = anyio.from_thread.run(session.call_tool, name, arguments)
                if reply.isError:
                    return {"ok": False, "tool": name, "error": reply.content[0].text}
                return json.loads(reply.content[0].text)

            agent = TriageAgent(reports_dir=state["root"] / "reports", dispatcher=dispatch)
            report = await anyio.to_thread.run_sync(partial(
                agent.diagnose, state["question"], state["run_id"], state["jmeter_run_id"],
                provider_mode="deterministic",
            ))
            return {"result": report, "tools": names}


def has_evidence(state: State):
    report = state["result"]
    return bool(report["grounding_check"]["passed"] and report["evidence"]
                and report["verdict"] != "INSUFFICIENT_EVIDENCE"
                and all(t["found"] for t in report["tool_trace"]))


class Knowledge:
    def __init__(self, path: Path):
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        tok.enable_truncation(max_length=512)
        tok.enable_padding()
        self.tokenizer = tok
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.model = ort.InferenceSession(str(path / "model_quantized.onnx"), opts,
                                          providers=["CPUExecutionProvider"])

    def encode(self, texts):
        tokens = self.tokenizer.encode_batch(texts)
        fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
        inputs = {x.name: np.array([getattr(t, fields[x.name]) for t in tokens], dtype=np.int64)
                  for x in self.model.get_inputs()}
        vectors = self.model.run(None, inputs)[0][:, 0, :]
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def search(self, question, tools, manual=MANUAL, db_path=CACHE / "qdrant"):
        content = manual.read_text(encoding="utf-8")
        chunks = []
        for block in content.split("\n## ")[1:]:
            title, text = block.strip().split("\n", 1)
            tool, heading = title.split(" | ", 1)
            chunks.append(dict(tool=tool, title=heading, text=text.strip(),
                               source=f"docs/{manual.name}#{heading}"))
        version = hashlib.sha256(("bge-small-zh-v1.5:75c43b0:" + content).encode()).hexdigest()[:16]
        collection = "triage_" + version
        query = self.encode(["为这个句子生成表示以用于检索相关文章：" + question])[0]
        with closing(QdrantClient(path=str(db_path))) as db:
            if not db.collection_exists(collection):
                db.create_collection(collection, vectors_config=models.VectorParams(
                    size=len(query), distance=models.Distance.COSINE))
            if db.count(collection).count != len(chunks):
                vectors = self.encode([c["title"] + "。" + c["text"] for c in chunks])
                db.upsert(collection, [models.PointStruct(id=i, vector=v.tolist(), payload=c)
                                       for i, (v, c) in enumerate(zip(vectors, chunks))])
            matches = db.query_points(collection, query=query.tolist(), limit=2,
                                      query_filter=models.Filter(must=[models.FieldCondition(
                                          key="tool", match=models.MatchAny(any=tools))])).points
            return [dict(**p.payload, score=round(p.score, 4)) for p in matches]


@lru_cache(maxsize=1)
def knowledge():
    return Knowledge(CACHE / "bge-small-zh-v1.5")


def retrieve(state: State):
    report = state["result"]
    query = state["question"] + " " + report["summary"]
    tools = [t["tool"] for t in report["tool_trace"] if t["found"]]
    return {"hits": knowledge().search(query, tools)}


@lru_cache(maxsize=1)
def generator():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = CACHE / "qwen"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    # Keep interactive Spaces requests outside of the optional ZeroGPU probe.
    cuda = not os.environ.get("SPACE_ID") and torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float16 if cuda else torch.float32,
    ).to("cuda" if cuda else "cpu").eval()
    return tokenizer, model


def generate(state: State):
    import torch
    from transformers import GenerationConfig
    tok, model = generator()
    source = state["hits"][0]
    messages = [
        {"role": "system", "content": "你负责从参考手册中摘录操作步骤。只输出原文中的一个完整句子，保留句号，不改写，不解释。"},
        {"role": "user", "content": "诊断摘要：" + state["result"]["summary"] +
         "\n参考手册：" + source["text"] + "\n请原样摘录最适合当前诊断的一个完整句子。"},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    # Constrain decoding to sentences from the actual retrieved passage. The model
    # scores the next valid token; no generated number can overwrite report data.
    sentences = [s.strip() + "。" for s in source["text"].split("。") if s.strip()]
    options = [tok.encode(s, add_special_tokens=False) + [tok.eos_token_id] for s in sentences]
    offset = inputs.input_ids.shape[1]

    def allowed_tokens(batch, tokens):
        prefix = tokens[offset:].tolist()
        n = len(prefix)
        return sorted({seq[n] for seq in options if len(seq) > n and seq[:n] == prefix})

    config = GenerationConfig(max_new_tokens=max(map(len, options)), do_sample=False, eos_token_id=tok.eos_token_id,
                              pad_token_id=tok.pad_token_id)
    with torch.inference_mode():
        tokens = model.generate(**inputs, generation_config=config, prefix_allowed_tokens_fn=allowed_tokens)
    ids = tokens[0, inputs.input_ids.shape[1]:]
    answer = tok.decode(ids, skip_special_tokens=True).strip()
    fallback = answer not in sentences
    return {"generation": {"model": "Qwen2.5-0.5B-Instruct", "device": model.device.type,
                           "suggestion": source["text"] if fallback else answer,
                           "fallback": fallback, "source": source["source"]}}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("mcp", lambda state: anyio.run(diagnose_mcp, state))
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_edge(START, "mcp")
    graph.add_conditional_edges("mcp", has_evidence, {True: "retrieve", False: END})
    graph.add_conditional_edges("retrieve", lambda s: bool(s["hits"]), {True: "generate", False: END})
    graph.add_edge("generate", END)
    return graph.compile()


GRAPH = build_graph()


def diagnose_with_rag(question, run_id="default", jmeter_run_id="20261103-134816", root=PROJECT_ROOT):
    start = time.perf_counter()
    # One local GPU and embedded Qdrant store. Serialize access within the platform worker.
    with MODEL_LOCK:
        state = GRAPH.invoke(dict(question=question, run_id=run_id, jmeter_run_id=jmeter_run_id,
                                  root=Path(root)))
    report = state["result"]
    report["duration_ms"] = round((time.perf_counter() - start) * 1000, 2)
    report["rag"] = {"mcp_tools": state["tools"], "retrieved": state.get("hits", []),
                     "generation": state.get("generation"), "embedding": "BGE-small-zh-v1.5",
                     "database": "Qdrant"}
    return report
