"""FastAPI backend and single-page test UI for the University RAG Ingestion Pipeline."""

from __future__ import annotations

import os
import random
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from data.generate_docs import generate_corpus
from src.db import PipelineDB
from src.embeddings import EmbeddingGateway, FaultPolicy
from src.rag import GroundedRAG
from src.retriever import HybridRetriever
from src.worker import IngestionWorker

PROJECT_ROOT = Path(__file__).resolve().parent
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
EVAL_PATH = PROJECT_ROOT / "data" / "eval_set.jsonl"
DB_PATH = PROJECT_ROOT / "data" / "pipeline.db"


def _ensure_corpus_exists() -> None:
    if not (CORPUS_DIR / "manifest.json").exists():
        CORPUS_DIR.mkdir(parents=True, exist_ok=True)
        generate_corpus(CORPUS_DIR, EVAL_PATH, seed=42)


@asynccontextmanager
async def lifespan(_: FastAPI):
    _ensure_corpus_exists()
    yield


app = FastAPI(title="University RAG Pipeline UI", lifespan=lifespan)

_state_lock = threading.Lock()
_stop_event = threading.Event()
_ingest_thread: threading.Thread | None = None
_last_summary: dict[str, Any] | None = None
_last_fault_events: list[dict[str, str]] = []
_db = PipelineDB(DB_PATH)
_retriever = HybridRetriever(db=_db, gateway=EmbeddingGateway())


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=12)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=HTML_PAGE)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _suggest_solution(error_msg: str) -> str:
    msg = (error_msg or "").lower()
    if "400" in msg or "permanent" in msg:
        return "Fix malformed doc/payload, then reset & re-run."
    if "exhausted" in msg or "429" in msg or "503" in msg or "transient" in msg:
        return "Check API rate limits/health, then retry."
    return "Inspect last_error, fix source doc, and re-run."


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    counts = _db.get_status_counts()
    failed = [
        {**asdict(doc), "solution": _suggest_solution(doc.last_error or "")}
        for doc in _db.get_failed_documents()
    ]
    is_running = _ingest_thread is not None and _ingest_thread.is_alive()
    return {
        "db_path": str(DB_PATH),
        "counts": counts,
        "indexed_chunks": _retriever.chunk_count,
        "failed_documents": failed,
        "documents": [
            {"doc_id": d.doc_id, "title": d.title, "status": d.status}
            for d in _db.list_documents()
        ],
        "is_running": is_running,
        "last_summary": _last_summary,
        "fault_events": _last_fault_events,
    }


def _pick_random_faults() -> tuple[FaultPolicy, list[dict[str, str]]]:
    pending_docs = [d.doc_id for d in _db.get_pending_documents()]
    if not pending_docs and _db.get_status_counts()["total_docs"] == 0:
        # First run before registration: sample from corpus manifest IDs.
        manifest_path = CORPUS_DIR / "manifest.json"
        if manifest_path.exists():
            import json
            pending_docs = [item["doc_id"] for item in json.loads(manifest_path.read_text(encoding="utf-8"))]

    events: list[dict[str, str]] = []
    transient_map: dict[str, int] = {}
    permanent_set: set[str] = set()

    if len(pending_docs) >= 2:
        sample_count = min(3, len(pending_docs))
        chosen = random.sample(pending_docs, k=sample_count)
        # 1-2 transient docs that recover via bounded retries
        t_docs = chosen[: min(2, len(chosen) - 1)] if len(chosen) >= 2 else chosen
        for doc_id in t_docs:
            fails = random.choice([1, 2])
            transient_map[doc_id] = fails
            events.append(
                {
                    "doc_id": doc_id,
                    "kind": "transient",
                    "issue": f"Transient API error (429/503) hit {fails}x on {doc_id}",
                    "solution": "Retried with exponential backoff; recovered automatically.",
                }
            )
        # 1 permanent failure when enough pending docs remain
        if len(pending_docs) >= 5 and len(chosen) >= 2:
            p_doc = chosen[-1]
            permanent_set.add(p_doc)
            events.append(
                {
                    "doc_id": p_doc,
                    "kind": "permanent",
                    "issue": f"Permanent API error (400) on {p_doc}",
                    "solution": "Skipped retries & isolated doc; fix malformed doc and re-run.",
                }
            )

    return FaultPolicy(transient_failures=transient_map, permanent_fail_docs=permanent_set), events


def _run_ingest_worker(fault_policy: FaultPolicy, planned_events: list[dict[str, str]]) -> None:
    global _last_summary, _last_fault_events
    worker = IngestionWorker(db=_db, gateway=EmbeddingGateway(fault_policy=fault_policy))
    summary = worker.run(
        corpus_dir=CORPUS_DIR,
        stop_after=None,
        shuffle=True,
        seed=None,
        stop_event=_stop_event,
    )
    with _state_lock:
        _retriever.refresh()
        _last_summary = summary
        _last_fault_events = planned_events


@app.post("/api/ingest")
def run_ingest() -> dict[str, Any]:
    global _ingest_thread, _last_fault_events
    if not CORPUS_DIR.exists():
        raise HTTPException(status_code=400, detail=f"Corpus directory not found: {CORPUS_DIR}")

    with _state_lock:
        if _ingest_thread is not None and _ingest_thread.is_alive():
            raise HTTPException(status_code=409, detail="Ingestion is already running")
        _stop_event.clear()
        fault_policy, planned_events = _pick_random_faults()
        _last_fault_events = planned_events
        _ingest_thread = threading.Thread(
            target=_run_ingest_worker,
            args=(fault_policy, planned_events),
            daemon=True,
        )
        _ingest_thread.start()

    return {"started": True}


@app.post("/api/stop")
def stop_ingest() -> dict[str, Any]:
    _stop_event.set()
    if _ingest_thread is not None and _ingest_thread.is_alive():
        _ingest_thread.join(timeout=2.0)
    with _state_lock:
        _retriever.refresh()
    return {"stopping": True, "indexed_chunks": _retriever.chunk_count}


@app.post("/api/reset")
def reset_db() -> dict[str, Any]:
    global _db, _retriever, _last_summary
    if _ingest_thread is not None and _ingest_thread.is_alive():
        _stop_event.set()
        _ingest_thread.join(timeout=5.0)
    with _state_lock:
        for suffix in ("", "-wal", "-shm"):
            target = Path(f"{DB_PATH}{suffix}")
            if target.exists():
                target.unlink()
        _db = PipelineDB(DB_PATH)
        _retriever = HybridRetriever(db=_db, gateway=EmbeddingGateway())
        _last_summary = None
        _last_fault_events = []
        counts = _db.get_status_counts()
    return {"counts": counts, "indexed_chunks": _retriever.chunk_count}


@app.post("/api/query")
def run_query(req: QueryRequest) -> dict[str, Any]:
    with _state_lock:
        _retriever.refresh()
        rag = GroundedRAG(retriever=_retriever, top_k=req.top_k)
        resp = rag.answer(req.query)

    return {
        "query": resp.query,
        "answer": resp.answer,
        "abstained": resp.abstained,
        "abstention_reason": resp.abstention_reason,
        "citations": [asdict(c) for c in resp.citations],
        "retrieved_chunks": [
            {
                "chunk_id": ch.chunk_id,
                "doc_id": ch.doc_id,
                "chunk_index": ch.chunk_index,
                "title": ch.title,
                "bm25_score": round(ch.bm25_score, 4),
                "vector_score": round(ch.vector_score, 4),
                "rrf_score": round(ch.rrf_score, 5),
                "text": ch.text,
            }
            for ch in resp.retrieved_chunks
        ],
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>University RAG Pipeline — Test Console</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --green: #22c55e;
      --amber: #f59e0b;
      --red: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container { max-width: 1120px; margin: 0 auto; padding: 24px; }
    h1 { margin: 0 0 4px; font-size: 1.5rem; }
    .subtitle { color: var(--muted); margin: 0 0 20px; font-size: 0.92rem; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
    .panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
    }
    .panel h2 { margin: 0 0 14px; font-size: 1.1rem; color: var(--accent); }
    .stats {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-bottom: 14px;
    }
    .stat {
      background: #0f172a;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px;
      text-align: center;
    }
    .stat .val { font-size: 1.3rem; font-weight: 700; }
    .stat .lbl { font-size: 0.75rem; color: var(--muted); }
    .bar-wrap {
      background: #0f172a;
      border: 1px solid var(--border);
      border-radius: 999px;
      height: 12px;
      overflow: hidden;
      margin-bottom: 14px;
    }
    .bar-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--accent), var(--green));
      transition: width 0.25s ease;
    }
    label { display: block; font-size: 0.82rem; color: var(--muted); margin-bottom: 4px; }
    input[type="text"], input[type="number"], textarea {
      width: 100%;
      background: #0f172a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 0.92rem;
    }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px; }
    .checkbox-row { display: flex; align-items: center; gap: 8px; margin: 10px 0 14px; font-size: 0.9rem; }
    .btns { display: flex; gap: 10px; flex-wrap: wrap; }
    button {
      background: var(--accent);
      color: #0f172a;
      border: none;
      border-radius: 8px;
      padding: 9px 14px;
      font-weight: 600;
      cursor: pointer;
      font-size: 0.9rem;
    }
    button.secondary { background: #334155; color: var(--text); }
    button.danger { background: var(--red); color: #fff; }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .presets { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0; }
    .preset-btn {
      background: #0f172a;
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 5px 9px;
      font-size: 0.78rem;
      border-radius: 6px;
    }
    .preset-btn:hover { color: var(--text); border-color: var(--accent); }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
    }
    .badge.ok { background: rgba(34,197,94,0.18); color: var(--green); }
    .badge.warn { background: rgba(245,158,11,0.18); color: var(--amber); }
    .badge.err { background: rgba(239,68,68,0.18); color: var(--red); }
    .box {
      background: #0f172a;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      margin-top: 12px;
      font-size: 0.9rem;
    }
    .chunk-item {
      border-top: 1px solid var(--border);
      padding-top: 8px;
      margin-top: 8px;
      font-size: 0.83rem;
    }
    .chunk-item:first-child { border-top: none; padding-top: 0; margin-top: 0; }
    .scores { color: var(--muted); font-family: monospace; font-size: 0.78rem; }
  </style>
</head>
<body>
  <div class="container">
    <h1>University RAG Ingestion Pipeline</h1>
    <p class="subtitle">Test resumable SQLite ingestion in random order (stop &amp; resume anytime), retry recovery, and grounded Q&amp;A over indexed university documents.</p>

    <div class="grid">
      <!-- Left: Ingestion Panel -->
      <div class="panel">
        <h2>1. Resumable Ingestion Worker (Random Order)</h2>
        <div class="stats">
          <div class="stat"><div class="val" id="st-done">0</div><div class="lbl">Done</div></div>
          <div class="stat"><div class="val" id="st-pending">0</div><div class="lbl">Pending</div></div>
          <div class="stat"><div class="val" id="st-failed">0</div><div class="lbl">Failed</div></div>
          <div class="stat"><div class="val" id="st-chunks">0</div><div class="lbl">Indexed Chunks</div></div>
        </div>
        <div class="bar-wrap"><div class="bar-fill" id="progress-bar"></div></div>

        <div class="btns" style="margin-top:12px;">
          <button id="btn-ingest" onclick="runIngest()">Run / Resume Ingestion</button>
          <button id="btn-stop" class="secondary" onclick="stopIngest()" disabled>Stop</button>
          <button class="danger" onclick="resetDB()">Reset DB</button>
        </div>

        <div class="box" id="ingest-log" style="display:none;"></div>
        <div class="box" id="fault-events-box" style="display:none;"></div>
        <div class="box" id="failed-box" style="display:none;"></div>
        <div class="box" id="doc-list-box" style="display:none;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
            <strong>Document Status List:</strong>
            <div class="presets" style="margin:0;">
              <button class="preset-btn" onclick="setDocFilter('all')">All</button>
              <button class="preset-btn" onclick="setDocFilter('done')">Done</button>
              <button class="preset-btn" onclick="setDocFilter('pending')">Pending</button>
              <button class="preset-btn" onclick="setDocFilter('failed')">Failed</button>
            </div>
          </div>
          <div id="doc-list-items" style="max-height:200px;overflow-y:auto;margin-top:8px;"></div>
        </div>
      </div>

      <!-- Right: RAG Query Panel -->
      <div class="panel">
        <h2>2. Hybrid RAG Query &amp; Grounding</h2>
        <label for="query-input">Ask a question across completed university documents</label>
        <textarea id="query-input" rows="2" placeholder="e.g. What are the prerequisites for CS-301?"></textarea>

        <div class="presets">
          <button class="preset-btn" onclick="setQuery('What are the prerequisites for CS-301?')">Exact: CS-301</button>
          <button class="preset-btn" onclick="setQuery('How are late assignments penalized?')">Semantic: Late policy</button>
          <button class="preset-btn" onclick="setQuery('What are the prerequisites for BIO-499?')">Trap: BIO-499</button>
          <button class="preset-btn" onclick="setQuery('Who won the 2022 World Cup?')">Out-of-domain trap</button>
        </div>

        <div class="row" style="align-items:end;">
          <div>
            <label for="top-k">Top K Chunks</label>
            <input type="number" id="top-k" min="1" max="12" value="5" />
          </div>
          <div>
            <button id="btn-query" onclick="runQuery()" style="width:100%;">Search &amp; Answer</button>
          </div>
        </div>

        <div class="box" id="answer-box" style="display:none;"></div>
        <div class="box" id="chunks-box" style="display:none;"></div>
      </div>
    </div>
  </div>

  <script>
    let pollTimer = null;
    let docFilter = 'all';
    let latestDocs = [];

    function setDocFilter(filter) {
      docFilter = filter;
      renderDocList();
    }

    function renderDocList() {
      const box = document.getElementById('doc-list-box');
      const listEl = document.getElementById('doc-list-items');
      if (!latestDocs || latestDocs.length === 0) {
        box.style.display = 'none';
        return;
      }
      box.style.display = 'block';
      const filtered = docFilter === 'all'
        ? latestDocs
        : latestDocs.filter(d => d.status === docFilter || (docFilter === 'pending' && d.status === 'processing'));
      if (filtered.length === 0) {
        listEl.innerHTML = '<div style="color:var(--muted);font-size:0.82rem;">No documents in this state.</div>';
        return;
      }
      listEl.innerHTML = filtered.map(d => {
        const cls = d.status === 'done' ? 'ok' : (d.status === 'failed' ? 'err' : 'warn');
        return `<div class="chunk-item" style="display:flex;justify-content:space-between;gap:8px;">
          <span><strong>${d.doc_id}</strong> — ${escapeHtml(d.title)}</span>
          <span class="badge ${cls}">${d.status}</span>
        </div>`;
      }).join('');
    }

    async function refreshStatus() {
      const res = await fetch('/api/status');
      const data = await res.json();
      renderStatus(
        data.counts,
        data.indexed_chunks,
        data.failed_documents,
        data.is_running,
        data.last_summary,
        data.fault_events,
        data.documents
      );
    }

    function renderStatus(counts, indexedChunks, failedDocs, isRunning, lastSummary, faultEvents, documents) {
      document.getElementById('st-done').textContent = counts.done ?? 0;
      document.getElementById('st-pending').textContent = counts.pending ?? 0;
      document.getElementById('st-failed').textContent = counts.failed ?? 0;
      document.getElementById('st-chunks').textContent = indexedChunks ?? 0;

      const total = counts.total_docs || 100;
      const pct = Math.min(100, Math.round(((counts.done + counts.failed) / total) * 100));
      document.getElementById('progress-bar').style.width = pct + '%';

      document.getElementById('btn-ingest').disabled = Boolean(isRunning);
      document.getElementById('btn-ingest').textContent = isRunning ? 'Running...' : 'Run / Resume Ingestion';
      document.getElementById('btn-stop').disabled = !isRunning;

      if (!isRunning && pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }

      const log = document.getElementById('ingest-log');
      if (lastSummary) {
        log.style.display = 'block';
        log.innerHTML = `
          <div><strong>Run #${lastSummary.run_id}</strong> <span class="badge ${lastSummary.run_status === 'completed' ? 'ok' : 'warn'}">${lastSummary.run_status}</span></div>
          <div class="scores" style="margin-top:6px;">
            processed=${lastSummary.processed_this_run} | succeeded=${lastSummary.succeeded_this_run} | failed=${lastSummary.failed_this_run} | retries=${lastSummary.transient_retries} | dup_pairs=${lastSummary.db_counts.duplicate_chunk_pairs}
          </div>
        `;
      } else {
        log.style.display = 'none';
      }

      const eventsBox = document.getElementById('fault-events-box');
      if (faultEvents && faultEvents.length > 0) {
        eventsBox.style.display = 'block';
        eventsBox.innerHTML = '<strong>Issues Occurred (Random Faults) &amp; Solutions:</strong>' + faultEvents.map(ev =>
          `<div class="chunk-item">
            <span class="badge ${ev.kind === 'transient' ? 'warn' : 'err'}">${ev.kind}</span>
            <strong>${escapeHtml(ev.issue)}</strong>
            <div style="color:var(--green);margin-top:2px;">Solution: ${escapeHtml(ev.solution)}</div>
          </div>`
        ).join('');
      } else {
        eventsBox.style.display = 'none';
      }

      const failedBox = document.getElementById('failed-box');
      if (failedDocs && failedDocs.length > 0) {
        failedBox.style.display = 'block';
        failedBox.innerHTML = '<strong>Failed Documents (Isolated from RAG):</strong>' + failedDocs.map(d =>
          `<div class="chunk-item">
            <span class="badge err">${d.doc_id}</span> attempts=${d.attempts} — ${escapeHtml(d.last_error || '')}
            <div style="color:var(--green);margin-top:2px;">Solution: ${escapeHtml(d.solution || '')}</div>
          </div>`
        ).join('');
      } else {
        failedBox.style.display = 'none';
      }

      if (documents !== undefined) {
        latestDocs = documents;
        renderDocList();
      }
    }

    async function runIngest() {
      await fetch('/api/ingest', { method: 'POST' });
      if (!pollTimer) {
        pollTimer = setInterval(refreshStatus, 250);
      }
      refreshStatus();
    }

    async function stopIngest() {
      await fetch('/api/stop', { method: 'POST' });
      refreshStatus();
    }

    async function resetDB() {
      const res = await fetch('/api/reset', { method: 'POST' });
      const data = await res.json();
      renderStatus(data.counts, data.indexed_chunks, [], false, null, [], []);
      document.getElementById('answer-box').style.display = 'none';
      document.getElementById('chunks-box').style.display = 'none';
    }

    function setQuery(q) {
      document.getElementById('query-input').value = q;
      runQuery();
    }

    function formatAnswerHtml(answer, abstained) {
      if (abstained) {
        return `<div style="margin-top:8px;">${escapeHtml(answer)}</div>`;
      }
      const parts = answer.split(/(?<=\[DOC-\d+:\d+\])\s+/).filter(Boolean);
      const items = parts.map(part => {
        const cleaned = escapeHtml(part).replace(
          /\b(Document ID|Category|Course Code|Course Title|Department|Credit Hours|Instructor|Location|Office Hours|Prerequisites|Course Overview|Assessment and Grading Scheme|Policy ID|Policy Title|Issuing Authority|Effective Term|Policy Rule Summary):/g,
          '<br><strong>$1:</strong>'
        ).replace(/^<br>/, '');
        return `<div style="margin-top:8px;padding-left:10px;border-left:2px solid var(--border);">${cleaned}</div>`;
      }).join('');
      return `<div style="margin-top:6px;">${items}</div>`;
    }

    async function runQuery() {
      const q = document.getElementById('query-input').value.trim();
      if (!q) return;
      const topK = parseInt(document.getElementById('top-k').value || '5', 10);
      const res = await fetch('/api/query', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ query: q, top_k: topK })
      });
      const data = await res.json();

      const ansBox = document.getElementById('answer-box');
      ansBox.style.display = 'block';
      const badge = data.abstained
        ? `<span class="badge warn">Abstained (${escapeHtml(data.abstention_reason || 'unsupported')})</span>`
        : `<span class="badge ok">Grounded Answer</span>`;
      const cites = (data.citations || []).map(c =>
        `<div class="chunk-item"><strong>[${c.chunk_id}]</strong> ${escapeHtml(c.title)} <span class="scores">(RRF=${c.rrf_score.toFixed(4)}, BM25=${c.bm25_score.toFixed(2)}, Vec=${c.vector_score.toFixed(3)})</span></div>`
      ).join('');
      ansBox.innerHTML = `${badge}${formatAnswerHtml(data.answer, data.abstained)}${cites ? '<div style="margin-top:10px;"><strong>Citations:</strong>' + cites + '</div>' : ''}`;

      const chunksBox = document.getElementById('chunks-box');
      if (data.retrieved_chunks && data.retrieved_chunks.length > 0) {
        chunksBox.style.display = 'block';
        chunksBox.innerHTML = `<details>
          <summary style="cursor:pointer;font-weight:600;color:var(--accent);">Top Retrieved Chunks (BM25 + Vector → RRF) — ${data.retrieved_chunks.length} (click to expand)</summary>
          <div style="margin-top:10px;">` + data.retrieved_chunks.map(ch =>
          `<div class="chunk-item">
            <div><strong>${ch.chunk_id}</strong> — ${escapeHtml(ch.title)}</div>
            <div class="scores">RRF=${ch.rrf_score} | BM25=${ch.bm25_score} | Vector=${ch.vector_score}</div>
            <div style="color:var(--muted);margin-top:3px;">${escapeHtml(ch.text.slice(0, 180))}...</div>
          </div>`
        ).join('') + `</div></details>`;
      } else {
        chunksBox.style.display = 'none';
      }
    }

    function escapeHtml(str) {
      return String(str).replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
    }

    refreshStatus();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    uvicorn.run(app, host=host, port=port)
