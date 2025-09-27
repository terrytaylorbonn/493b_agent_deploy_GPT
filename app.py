# app.py (Phase 5-3: fine tune

import os
import uuid
import requests
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

import chromadb
from chromadb.utils import embedding_functions

# === NEW: FT imports ===
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

# ========= OpenAI client =========
client = OpenAI()

# ========= Minimal RAG setup =========
DB_PATH = os.getenv("RAG_DB_PATH", "./rag_db")
chroma_client = chromadb.PersistentClient(path=DB_PATH)
embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
faq_collection = chroma_client.get_or_create_collection(
    name="faq", embedding_function=embedder
)

def _chunk_text(txt: str, max_chars: int = 800, overlap: int = 120) -> List[str]:
    txt = " ".join(txt.split())
    out, i, n = [], 0, len(txt)
    while i < n:
        j = min(i + max_chars, n)
        k = txt.rfind(".", i, j)
        if k != -1 and k > i + 200:
            j = k + 1
        out.append(txt[i:j])
        i = max(j - overlap, i + 1)
    return [c for c in out if c.strip()]

def rag_context(query: str, k: int = 4) -> str:
    try:
        res = faq_collection.query(
            query_texts=[query],
            n_results=k,
            include=["documents"]
        )
        docs = res.get("documents", [[]])[0]
        return "\n\n".join(docs) if docs else ""
    except Exception:
        return ""

def _faq_query(query: str, k: int = 4):
    return faq_collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "distances", "metadatas"]
    )

# ========= Existing tools =========
def get_weather(city: str) -> str:
    demo_data = {
        "boston": "🌤️ 72°F, partly cloudy",
        "new york": "☔ 65°F, light rain",
        "san francisco": "☀️ 68°F, sunny",
    }
    return demo_data.get(city.lower(), f"Weather data not found for {city}")


def calculator(expression: str) -> str:
    try:
        result = eval(expression, {"__builtins__": {}})
        return str(result)
    except Exception as e:
        return f"Calculator error: {e}"

def read_file(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()[:500] + "..."
    except Exception as e:
        return f"File error: {e}"

def web_search_ddg(query: str) -> str:
    try:
        url = "https://api.duckduckgo.com/"
        params = {"q": query, "format": "json", "no_redirect": 1, "no_html": 1}
        resp = requests.get(url, params=params, timeout=10).json()
        if resp.get("AbstractText"):
            return resp["AbstractText"]
        elif resp.get("RelatedTopics"):
            topics = [t.get("Text", "") for t in resp["RelatedTopics"][:3] if t.get("Text")]
            return " | ".join(topics) if topics else "No detailed results."
        return f"No results found for {query}"
    except Exception as e:
        return f"DuckDuckGo error: {e}"

def web_search_tavily(query: str) -> str:
    try:
        api_key = os.environ.get("TAVILY_API_KEY")
        if not api_key:
            return "Tavily API key not set."
        url = "https://api.tavily.com/search"
        headers = {"Authorization": f"Bearer {api_key}"}
        data = {"query": query, "num_results": 3}
        resp = requests.post(url, headers=headers, json=data).json()
        if "results" in resp:
            return "\n".join([r.get("content", "") for r in resp["results"]])
        return f"No results found for {query}"
    except Exception as e:
        return f"Tavily error: {e}"

# ===== RAG tool (as simple string return) =====
def faq_search_tool(query: str) -> str:
    try:
        res = _faq_query(query, k=4)
        docs = res.get("documents", [[]])[0]
        dists = res.get("distances", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        if not docs:
            return "No FAQ hits."
        lines = []
        for t, d, m in zip(docs, dists, metas):
            src = (m or {}).get("source")
            lines.append(
                f"- ({d:.3f}) {t[:300]}{'...' if len(t)>300 else ''}"
                + (f"  [source: {src}]" if src else "")
            )
        return "Top FAQ matches:\n" + "\n".join(lines)
    except Exception as e:
        return f"FAQ search error: {e}"

TOOLS = {
    "get_weather": get_weather,
    "calculator": calculator,
    "read_file": read_file,
    "web_search_ddg": web_search_ddg,
    "web_search_tavily": web_search_tavily,
    "faq_search": faq_search_tool,  # <-- NEW
}

# ========= Agent logic (inject RAG context) =========
def agent_reply(user_message, history, max_steps=4):
    faq_ctx = rag_context(user_message, k=4)
    system_intro = (
        "You are a helpful assistant with access to tools.\n\n"
        "Available tools:\n"
        "- get_weather | <city>\n"
        "- calculator | <expression>\n"
        "- read_file | <path>\n"
        "- web_search_ddg | <query>\n"
        "- web_search_tavily | <query>\n"
        "- faq_search | <query>\n"
        "When you want to use a tool, respond EXACTLY as:\n"
        "TOOL: tool_name | argument\n\n"
        "Use the FAQ context to answer user questions when relevant. "
        "If the answer is not present in the FAQ context, say you don't know.\n"
        f"FAQ context:\n{(faq_ctx or '[no FAQ hits]')}\n"
    )

    messages = [{"role": "system", "content": system_intro}]
    for human, bot in history:
        if human is not None and bot is not None:
            messages.append({"role": "user", "content": human})
            messages.append({"role": "assistant", "content": bot})
    messages.append({"role": "user", "content": user_message})

    steps = []
    for step in range(max_steps):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
        )
        reply = response.choices[0].message.content

        if reply.startswith("TOOL:"):
            try:
                tool_call = reply.replace("TOOL:", "").strip()
                tool_name, arg = [x.strip() for x in tool_call.split("|", 1)]
                if tool_name in TOOLS:
                    result = TOOLS[tool_name](arg)
                    steps.append(f"[Step {step+1}] {tool_name}('{arg}') → {result}")
                    messages.append({"role": "assistant", "content": reply})
                    messages.append({"role": "system", "content": f"The tool {tool_name} returned: {result}"})
                    continue
                else:
                    steps.append(f"[Error] Unknown tool: {tool_name}")
                    return steps
            except Exception as e:
                steps.append(f"[Error] Tool parse error: {e}")
                return steps

        steps.append(f"[Step {step+1}] Final answer: {reply}")
        return steps

    steps.append("[Warning] Agent stopped without final answer.")
    return steps

# ========= FastAPI app + CORS =========
app = FastAPI()

ALLOW_ORIGINS = os.getenv("ALLOW_ORIGINS", "https://four93b-frontend.onrender.com").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in ALLOW_ORIGINS],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========= Chat I/O =========
class ChatRequest(BaseModel):
    message: str
    history: list[list[str]] = []

class ChatResponse(BaseModel):
    steps: list[str]

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    steps = agent_reply(req.message, req.history)
    return {"steps": steps}

@app.get("/")
def root():
    return {"message": "🤖 Multi-Tool Agent API is running!"}

# ========= RAG endpoints (ingest + search) =========
class IngestResponse(BaseModel):
    added_chunks: int
    doc_id: str
    source: str

@app.post("/ingest_faq", response_model=IngestResponse)
async def ingest_faq(file: UploadFile = File(...)):
    name = file.filename.lower()
    if not (name.endswith(".txt") or name.endswith(".md")):
        raise HTTPException(status_code=400, detail="Use .txt or .md for this demo.")
    text = (await file.read()).decode("utf-8", errors="ignore")
    chunks = _chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No text to index.")
    doc_id = str(uuid.uuid4())
    ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
    metas = [{"doc_id": doc_id, "source": file.filename, "i": i} for i in range(len(chunks))]
    faq_collection.add(ids=ids, documents=chunks, metadatas=metas)
    return IngestResponse(added_chunks=len(chunks), doc_id=doc_id, source=file.filename)

class Hit(BaseModel):
    text: str
    score: float
    source: Optional[str] = None
    doc_id: Optional[str] = None
    i: Optional[int] = None

class SearchResponse(BaseModel):
    query: str
    hits: List[Hit]

@app.get("/faq_search", response_model=SearchResponse)
def faq_search(q: str = Query(..., min_length=2), k: int = 4):
    res = _faq_query(q, k=k)
    docs = res.get("documents", [[]])[0]
    dists = res.get("distances", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    hits = []
    for t, d, m in zip(docs, dists, metas):
        hits.append(Hit(
            text=t, score=float(d),
            source=(m or {}).get("source"),
            doc_id=(m or {}).get("doc_id"),
            i=(m or {}).get("i"),
        ))
    return SearchResponse(query=q, hits=hits)

# ========= NEW: Fine-tuned model loader + endpoint =========
FT_BASE = os.getenv("FT_BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
FT_ADAPTERS = os.getenv("FT_ADAPTERS_DIR", "./ft_adapters")

try:
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    ft_tok = AutoTokenizer.from_pretrained(FT_ADAPTERS)
    ft_base = AutoModelForCausalLM.from_pretrained(FT_BASE)
    ft_model = PeftModel.from_pretrained(ft_base, FT_ADAPTERS)
    ft_model.eval().to(_device)
    ft_ready = True
    print(f"[FT] loaded on {_device}")
except Exception as e:
    ft_ready = False
    print(f"[FT] load skipped: {e}")

class FTChatRequest(BaseModel):
    message: str

class FTChatResponse(BaseModel):
    output: str

@app.post("/chat_ft", response_model=FTChatResponse)
def chat_ft(req: FTChatRequest):
    if not ft_ready:
        return {"output": "FT model not loaded."}
    prompt = (
        "### Instruction:\nAnswer as our support agent.\n\n"
        f"### Input:\n{req.message}\n\n### Response:\n"
    )
    ids = ft_tok(prompt, return_tensors="pt").input_ids.to(_device)
    with torch.no_grad():
        gen = ft_model.generate(
            ids, max_new_tokens=200, do_sample=False, eos_token_id=ft_tok.eos_token_id
        )
    text = ft_tok.decode(gen[0], skip_special_tokens=True)
    out = text.split("### Response:\n", 1)[-1].strip()
    return {"output": out}



# # app.py (Phase 5-3: fine tune

# import os
# import uuid
# import requests
# from typing import List, Optional

# from fastapi import FastAPI, UploadFile, File, HTTPException, Query
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel
# from openai import OpenAI

# import chromadb
# from chromadb.utils import embedding_functions

# # ========= OpenAI client =========
# client = OpenAI()

# # ========= Minimal RAG setup =========
# DB_PATH = os.getenv("RAG_DB_PATH", "./rag_db")
# chroma_client = chromadb.PersistentClient(path=DB_PATH)
# embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )
# faq_collection = chroma_client.get_or_create_collection(
#     name="faq", embedding_function=embedder
# )

# def _chunk_text(txt: str, max_chars: int = 800, overlap: int = 120) -> List[str]:
#     txt = " ".join(txt.split())
#     out, i, n = [], 0, len(txt)
#     while i < n:
#         j = min(i + max_chars, n)
#         k = txt.rfind(".", i, j)
#         if k != -1 and k > i + 200:
#             j = k + 1
#         out.append(txt[i:j])
#         i = max(j - overlap, i + 1)
#     return [c for c in out if c.strip()]

# def rag_context(query: str, k: int = 4) -> str:
#     try:
#         res = faq_collection.query(
#             query_texts=[query],
#             n_results=k,
#             include=["documents"]
#         )
#         docs = res.get("documents", [[]])[0]
#         return "\n\n".join(docs) if docs else ""
#     except Exception:
#         return ""

# def _faq_query(query: str, k: int = 4):
#     return faq_collection.query(
#         query_texts=[query],
#         n_results=k,
#         include=["documents", "distances", "metadatas"]
#     )

# # ========= Existing tools =========
# def get_weather(city: str) -> str:
#     demo_data = {
#         "boston": "🌤️ 72°F, partly cloudy",
#         "new york": "☔ 65°F, light rain",
#         "san francisco": "☀️ 68°F, sunny",
#     }
#     return demo_data.get(city.lower(), f"Weather data not found for {city}")

# def calculator(expression: str) -> str:
#     try:
#         result = eval(expression, {"__builtins__": {}})
#         return str(result)
#     except Exception as e:
#         return f"Calculator error: {e}"

# def read_file(path: str) -> str:
#     try:
#         with open(path, "r", encoding="utf-8", errors="ignore") as f:
#             return f.read()[:500] + "..."
#     except Exception as e:
#         return f"File error: {e}"

# def web_search_ddg(query: str) -> str:
#     try:
#         url = "https://api.duckduckgo.com/"
#         params = {"q": query, "format": "json", "no_redirect": 1, "no_html": 1}
#         resp = requests.get(url, params=params, timeout=10).json()
#         if resp.get("AbstractText"):
#             return resp["AbstractText"]
#         elif resp.get("RelatedTopics"):
#             topics = [t.get("Text", "") for t in resp["RelatedTopics"][:3] if t.get("Text")]
#             return " | ".join(topics) if topics else "No detailed results."
#         return f"No results found for {query}"
#     except Exception as e:
#         return f"DuckDuckGo error: {e}"

# def web_search_tavily(query: str) -> str:
#     try:
#         api_key = os.environ.get("TAVILY_API_KEY")
#         if not api_key:
#             return "Tavily API key not set."
#         url = "https://api.tavily.com/search"
#         headers = {"Authorization": f"Bearer {api_key}"}
#         data = {"query": query, "num_results": 3}
#         resp = requests.post(url, headers=headers, json=data).json()
#         if "results" in resp:
#             return "\n".join([r.get("content", "") for r in resp["results"]])
#         return f"No results found for {query}"
#     except Exception as e:
#         return f"Tavily error: {e}"

# # ===== RAG tool (as simple string return) =====
# def faq_search_tool(query: str) -> str:
#     try:
#         res = _faq_query(query, k=4)
#         docs = res.get("documents", [[]])[0]
#         dists = res.get("distances", [[]])[0]
#         metas = res.get("metadatas", [[]])[0]
#         if not docs:
#             return "No FAQ hits."
#         lines = []
#         for t, d, m in zip(docs, dists, metas):
#             src = (m or {}).get("source")
#             lines.append(f"- ({d:.3f}) {t[:300]}{'...' if len(t)>300 else ''}" + (f"  [source: {src}]" if src else ""))
#         return "Top FAQ matches:\n" + "\n".join(lines)
#     except Exception as e:
#         return f"FAQ search error: {e}"

# TOOLS = {
#     "get_weather": get_weather,
#     "calculator": calculator,
#     "read_file": read_file,
#     "web_search_ddg": web_search_ddg,
#     "web_search_tavily": web_search_tavily,
#     "faq_search": faq_search_tool,  # <-- NEW
# }

# # ========= Agent logic (inject RAG context) =========
# def agent_reply(user_message, history, max_steps=4):
#     faq_ctx = rag_context(user_message, k=4)
#     system_intro = (
#         "You are a helpful assistant with access to tools.\n\n"
#         "Available tools:\n"
#         "- get_weather | <city>\n"
#         "- calculator | <expression>\n"
#         "- read_file | <path>\n"
#         "- web_search_ddg | <query>\n"
#         "- web_search_tavily | <query>\n"
#         "- faq_search | <query>\n"
#         "When you want to use a tool, respond EXACTLY as:\n"
#         "TOOL: tool_name | argument\n\n"
#         "Use the FAQ context to answer user questions when relevant. "
#         "If the answer is not present in the FAQ context, say you don't know.\n"
#         f"FAQ context:\n{(faq_ctx or '[no FAQ hits]')}\n"
#     )

#     messages = [{"role": "system", "content": system_intro}]
#     for human, bot in history:
#         if human is not None and bot is not None:
#             messages.append({"role": "user", "content": human})
#             messages.append({"role": "assistant", "content": bot})
#     messages.append({"role": "user", "content": user_message})

#     steps = []
#     for step in range(max_steps):
#         response = client.chat.completions.create(
#             model="gpt-4o-mini",
#             messages=messages,
#         )
#         reply = response.choices[0].message.content

#         if reply.startswith("TOOL:"):
#             try:
#                 tool_call = reply.replace("TOOL:", "").strip()
#                 tool_name, arg = [x.strip() for x in tool_call.split("|", 1)]
#                 if tool_name in TOOLS:
#                     result = TOOLS[tool_name](arg)
#                     steps.append(f"[Step {step+1}] {tool_name}('{arg}') → {result}")
#                     messages.append({"role": "assistant", "content": reply})
#                     messages.append({"role": "system", "content": f"The tool {tool_name} returned: {result}"})
#                     continue
#                 else:
#                     steps.append(f"[Error] Unknown tool: {tool_name}")
#                     return steps
#             except Exception as e:
#                 steps.append(f"[Error] Tool parse error: {e}")
#                 return steps

#         steps.append(f"[Step {step+1}] Final answer: {reply}")
#         return steps

#     steps.append("[Warning] Agent stopped without final answer.")
#     return steps

# # ========= FastAPI app + CORS =========
# app = FastAPI()

# ALLOW_ORIGINS = os.getenv("ALLOW_ORIGINS", "https://four93b-frontend.onrender.com").split(",")
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=[o.strip() for o in ALLOW_ORIGINS],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # ========= Chat I/O =========
# class ChatRequest(BaseModel):
#     message: str
#     history: list[list[str]] = []

# class ChatResponse(BaseModel):
#     steps: list[str]

# @app.post("/chat", response_model=ChatResponse)
# def chat(req: ChatRequest):
#     steps = agent_reply(req.message, req.history)
#     return {"steps": steps}

# @app.get("/")
# def root():
#     return {"message": "🤖 Multi-Tool Agent API is running!"}

# # ========= RAG endpoints (ingest + search) =========
# class IngestResponse(BaseModel):
#     added_chunks: int
#     doc_id: str
#     source: str

# @app.post("/ingest_faq", response_model=IngestResponse)
# async def ingest_faq(file: UploadFile = File(...)):
#     name = file.filename.lower()
#     if not (name.endswith(".txt") or name.endswith(".md")):
#         raise HTTPException(status_code=400, detail="Use .txt or .md for this demo.")
#     text = (await file.read()).decode("utf-8", errors="ignore")
#     chunks = _chunk_text(text)
#     if not chunks:
#         raise HTTPException(status_code=400, detail="No text to index.")
#     doc_id = str(uuid.uuid4())
#     ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
#     metas = [{"doc_id": doc_id, "source": file.filename, "i": i} for i in range(len(chunks))]
#     faq_collection.add(ids=ids, documents=chunks, metadatas=metas)
#     return IngestResponse(added_chunks=len(chunks), doc_id=doc_id, source=file.filename)

# class Hit(BaseModel):
#     text: str
#     score: float
#     source: Optional[str] = None
#     doc_id: Optional[str] = None
#     i: Optional[int] = None

# class SearchResponse(BaseModel):
#     query: str
#     hits: List[Hit]

# @app.get("/faq_search", response_model=SearchResponse)
# def faq_search(q: str = Query(..., min_length=2), k: int = 4):
#     res = _faq_query(q, k=k)
#     docs = res.get("documents", [[]])[0]
#     dists = res.get("distances", [[]])[0]
#     metas = res.get("metadatas", [[]])[0]
#     hits = []
#     for t, d, m in zip(docs, dists, metas):
#         hits.append(Hit(
#             text=t, score=float(d),
#             source=(m or {}).get("source"),
#             doc_id=(m or {}).get("doc_id"),
#             i=(m or {}).get("i"),
#         ))
#     return SearchResponse(query=q, hits=hits)
