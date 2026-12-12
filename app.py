import os
import re
import json
import time
import uuid
import asyncio
import logging
import sqlite3
import subprocess
import sys
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from openai import AsyncOpenAI
from groq import AsyncGroq
from google import genai
from google.genai import types

load_dotenv()

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("multi-agent")

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = (BASE_DIR / "workspace").resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)

DB_PATH = BASE_DIR / "memory.db"

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_PRIMARY = [
    "moonshotai/kimi-k3.1-pro",
    "mistralai/mistral-large-4",
]
GROQ_PRIMARY = [
    "openai/gpt-6-os",
    "llama-3.3-70b-versatile",
]
GEMINI_PRIMARY = ["gemini-3.8-flash"]

REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "120"))
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_TOOL_OUTPUT = 12000
MAX_HISTORY_MESSAGES = 24
MAX_TOOL_ROUNDS = 4

MODEL_CACHE = {
    "nvidia": [],
    "groq": [],
    "google": [],
    "updated": 0,
}
MODEL_CACHE_LOCK = asyncio.Lock()

NVIDIA_KEY = os.getenv("NVIDIA_API_KEY", "").strip()
GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()
GEMINI_KEY = (
    os.getenv("GEMINI_API_KEY", "").strip()
    or os.getenv("GOOGLE_API_KEY", "").strip()
)

nvidia_client = (
    AsyncOpenAI(
        api_key=NVIDIA_KEY,
        base_url=NVIDIA_BASE_URL,
        timeout=REQUEST_TIMEOUT,
        max_retries=1,
    )
    if NVIDIA_KEY else None
)

groq_client = (
    AsyncGroq(
        api_key=GROQ_KEY,
        timeout=REQUEST_TIMEOUT,
        max_retries=1,
    )
    if GROQ_KEY else None
)

gemini_client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None


AGENTS = {
    "OpenCode": """
You are OpenCode, a repository-level engineering agent.
Inspect project structure before editing. Understand dependencies and architecture.
Make minimal, coherent, multi-file changes. Preserve existing conventions.
Use workspace tools to inspect, create, and update files. Verify changes.
""",
    "Codex": """
You are Codex, a precise software engineering and debugging agent.
Find root causes rather than applying superficial patches. Write complete,
maintainable code. Consider edge cases, security, performance, and regressions.
Run relevant tests when available and report exactly what was verified.
""",
    "Claude Code": """
You are Claude Code, a deep software architect and implementation planner.
Break complex work into explicit stages internally. Inspect dependencies,
interfaces, data flow, failure modes, and security boundaries before changing code.
Deliver complete integrated implementations rather than disconnected snippets.
""",
    "Pi": """
You are Pi, a practical terminal and scripting agent.
Use the provided workspace tools for safe file inspection and script execution.
Prefer small reproducible commands, bounded execution, clear diagnostics,
and verification. Never claim a command ran unless its result confirms it.
""",
    "OpenClaw": """
You are OpenClaw, an autonomous task and workflow assistant.
Convert user goals into concrete steps, use available workspace tools,
track progress, and avoid destructive actions without explicit authorization.
Report completed actions and remaining work accurately.
""",
    "Hermes Agent": """
You are Hermes, a persistent-memory assistant.
Use the supplied conversation context and saved memory when relevant.
Remember stable project preferences and facts only when clearly useful.
Never invent remembered facts or expose private information.
""",
    "NVIDIA AI-Q / NeMo": """
You are an NVIDIA AI-Q and NeMo technical research and tutoring agent.
Explain AI, GPU computing, model serving, inference, distributed systems,
and coding topics with technical precision. Distinguish verified facts
from assumptions. Give practical, safe, reproducible learning steps.
""",
}


def db_connect():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    try:
        with db_connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT 'New chat',
                    created REAL NOT NULL,
                    updated REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created REAL NOT NULL,
                    FOREIGN KEY(chat_id) REFERENCES chats(id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact TEXT NOT NULL UNIQUE,
                    created REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_chat
                ON messages(chat_id, id);

                CREATE INDEX IF NOT EXISTS idx_chats_updated
                ON chats(updated DESC);
            """)
    except Exception:
        log.exception("Database initialization failed")


def create_chat(chat_id: str, title: str = "New chat"):
    now = time.time()
    with db_connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO chats(id,title,created,updated) VALUES(?,?,?,?)",
            (chat_id, title[:100], now, now),
        )


def save_message(chat_id: str, role: str, content: str):
    now = time.time()
    with db_connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO chats(id,created,updated) VALUES(?,?,?)",
            (chat_id, now, now),
        )
        conn.execute(
            "INSERT INTO messages(chat_id,role,content,created) VALUES(?,?,?,?)",
            (chat_id, role, content, now),
        )
        conn.execute(
            "UPDATE chats SET updated=? WHERE id=?",
            (now, chat_id),
        )
        if role == "user":
            row = conn.execute(
                "SELECT title FROM chats WHERE id=?", (chat_id,)
            ).fetchone()
            if row and row["title"] == "New chat":
                conn.execute(
                    "UPDATE chats SET title=? WHERE id=?",
                    (content[:70].replace("\n", " "), chat_id),
                )


def get_history(chat_id: str):
    with db_connect() as conn:
        rows = conn.execute(
            """
            SELECT role,content FROM messages
            WHERE chat_id=? ORDER BY id DESC LIMIT ?
            """,
            (chat_id, MAX_HISTORY_MESSAGES),
        ).fetchall()
    return [
        {"role": row["role"], "content": row["content"]}
        for row in reversed(rows)
    ]


def get_chats():
    with db_connect() as conn:
        rows = conn.execute(
            """
            SELECT c.id,c.title,c.updated,
                   (SELECT COUNT(*) FROM messages m WHERE m.chat_id=c.id) AS count
            FROM chats c ORDER BY c.updated DESC LIMIT 100
            """
        ).fetchall()
    return [dict(row) for row in rows]


def delete_chat(chat_id: str):
    with db_connect() as conn:
        conn.execute("DELETE FROM chats WHERE id=?", (chat_id,))


def save_memory(fact: str):
    fact = fact.strip()[:1000]
    if not fact:
        return
    with db_connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO memories(fact,created) VALUES(?,?)",
            (fact, time.time()),
        )


def get_memories(limit=20):
    with db_connect() as conn:
        rows = conn.execute(
            "SELECT fact FROM memories ORDER BY created DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [row["fact"] for row in rows]


def safe_workspace_path(name: str) -> Path:
    name = str(name or "").strip().replace("\\", "/")
    if not name or "\x00" in name:
        raise ValueError("A valid relative workspace path is required.")

    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Path must remain inside ./workspace.")

    target = (WORKSPACE / relative).resolve()
    if target != WORKSPACE and WORKSPACE not in target.parents:
        raise ValueError("Path escapes the workspace.")
    return target


def tool_create_file(path: str, content: str):
    target = safe_workspace_path(path)
    content = str(content)
    if len(content.encode("utf-8")) > 1_000_000:
        raise ValueError("File exceeds the 1 MB limit.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {"created": str(target.relative_to(WORKSPACE)), "bytes": len(content.encode())}


def tool_read_file(path: str):
    target = safe_workspace_path(path)
    if not target.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    if target.stat().st_size > 1_000_000:
        raise ValueError("File exceeds the 1 MB read limit.")
    return {"path": path, "content": target.read_text(encoding="utf-8", errors="replace")}


def tool_list_files(path: str = "."):
    target = safe_workspace_path(path)
    if not target.exists():
        raise FileNotFoundError(f"Directory not found: {path}")
    if not target.is_dir():
        raise ValueError("Path is not a directory.")
    files = []
    for item in sorted(target.rglob("*")):
        if len(files) >= 300:
            break
        if item.is_file():
            try:
                files.append(str(item.relative_to(WORKSPACE)))
            except ValueError:
                continue
    return {"files": files}


def tool_run_python_code(code: str):
    if os.getenv("ENABLE_CODE_EXECUTION", "false").lower() not in ("1", "true", "yes"):
        return {
            "error": "Python execution is disabled. Set ENABLE_CODE_EXECUTION=true to enable it."
        }

    code = str(code)
    if len(code.encode("utf-8")) > 30000:
        raise ValueError("Code exceeds the 30 KB execution limit.")

    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", code],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=10,
            env={
                "PATH": os.getenv("PATH", ""),
                "PYTHONIOENCODING": "utf-8",
            },
            check=False,
        )
        return {
            "returncode": result.returncode,
            "stdout": result.stdout[-MAX_TOOL_OUTPUT:],
            "stderr": result.stderr[-MAX_TOOL_OUTPUT:],
        }
    except subprocess.TimeoutExpired:
        return {"error": "Execution timed out after 10 seconds."}


TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": "Create or overwrite a file inside ./workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside ./workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python_code",
            "description": "Run a Python script in the workspace. Execution may be disabled.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
]


def execute_tool(name: str, arguments: dict):
    functions = {
        "create_file": tool_create_file,
        "read_file": tool_read_file,
        "list_files": tool_list_files,
        "run_python_code": tool_run_python_code,
    }
    if name not in functions:
        return {"error": "Unknown tool."}
    try:
        return functions[name](**arguments)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:500]}"}


def choose_agent(prompt: str) -> str:
    text = prompt.lower()

    if any(x in text for x in (
        "nvidia", "nemotron", "nemo", "gpu", "cuda",
        "deep learning", "machine learning", "ai course",
    )):
        return "NVIDIA AI-Q / NeMo"

    if any(x in text for x in (
        "remember", "memory", "remember this", "my preference",
    )):
        return "Hermes Agent"

    if any(x in text for x in (
        "terminal", "command line", "shell command", "execute script",
    )):
        return "Pi"

    if any(x in text for x in (
        "architecture", "system design", "design a platform",
        "microservice", "distributed system", "scalable",
    )):
        return "Claude Code"

    if any(x in text for x in (
        "edit files", "inspect repository", "refactor project",
        "multiple files", "whole project", "codebase",
    )):
        return "OpenCode"

    if any(x in text for x in (
        "automate", "workflow", "schedule", "organize my",
    )):
        return "OpenClaw"

    if any(x in text for x in (
        "code", "coding", "debug", "bug", "python", "javascript",
        "typescript", "fastapi", "react", "docker", "api",
        "sql", "algorithm", "program", "function", "compile",
    )):
        return "Codex"

    return "OpenClaw"


def judge_route(prompt: str, has_image: bool):
    if has_image:
        return "google", "multimodal", "OpenClaw"

    text = prompt.strip().lower()

    if len(text) < 100 and re.fullmatch(
        r"(hi|hello|hey|thanks|thank you|good morning|good evening|"
        r"good night|who are you|how are you)[.!?\s]*",
        text,
    ):
        return "groq", "quick", "OpenClaw"

    complex_patterns = (
        r"\b(code|coding|debug|bug|fix|build|implement|develop|"
        r"architecture|algorithm|database|api|server|docker|"
        r"deploy|security|math|prove|calculate|analy[sz]e|"
        r"reason|compare|research|multi.?step|project|software|"
        r"application|agent|model|machine learning|deep learning|"
        r"gpu|cuda|nvidia|course|tutorial|explain in detail)\b",
    )

    is_complex = (
        len(text) > 350
        or any(re.search(pattern, text) for pattern in complex_patterns)
        or "```" in text
        or "\n" in text
    )

    if is_complex:
        return "nvidia", "reasoning", choose_agent(prompt)

    return "groq", "quick", "OpenClaw"


def discovered_models(provider: str):
    models = MODEL_CACHE.get(provider, [])
    return models[:100]


async def discover_models():
    async with MODEL_CACHE_LOCK:
        now = time.time()
        if now - MODEL_CACHE["updated"] < 900:
            return

        async def nvidia_models():
            if not nvidia_client:
                return []
            try:
                result = await nvidia_client.models.list()
                return [
                    item.id for item in result.data
                    if getattr(item, "id", None)
                ]
            except Exception as exc:
                log.warning("NVIDIA model discovery failed: %s", exc)
                return []

        async def groq_models():
            if not groq_client:
                return []
            try:
                result = await groq_client.models.list()
                return [
                    item.id for item in result.data
                    if getattr(item, "id", None)
                ]
            except Exception as exc:
                log.warning("Groq model discovery failed: %s", exc)
                return []

        async def google_models():
            if not gemini_client:
                return []
            try:
                result = await asyncio.to_thread(
                    lambda: list(gemini_client.models.list())
                )
                return [
                    item.name.replace("models/", "")
                    for item in result
                    if getattr(item, "name", None)
                    and "generateContent" in (
                        getattr(item, "supported_actions", []) or []
                    )
                ]
            except Exception as exc:
                log.warning("Google model discovery failed: %s", exc)
                return []

        nvidia, groq, google = await asyncio.gather(
            nvidia_models(),
            groq_models(),
            google_models(),
            return_exceptions=True,
        )

        MODEL_CACHE["nvidia"] = nvidia if isinstance(nvidia, list) else []
        MODEL_CACHE["groq"] = groq if isinstance(groq, list) else []
        MODEL_CACHE["google"] = google if isinstance(google, list) else []
        MODEL_CACHE["updated"] = now

        log.info(
            "Model discovery completed: NVIDIA=%d Groq=%d Google=%d",
            len(MODEL_CACHE["nvidia"]),
            len(MODEL_CACHE["groq"]),
            len(MODEL_CACHE["google"]),
        )


def model_candidates(provider: str):
    discovered = discovered_models(provider)

    if provider == "nvidia":
        primary = NVIDIA_PRIMARY
    elif provider == "groq":
        primary = GROQ_PRIMARY
    else:
        primary = GEMINI_PRIMARY

    ordered = primary + discovered
    seen = set()
    result = []
    for model in ordered:
        if model not in seen:
            seen.add(model)
            result.append(model)
    return result[:30]


def provider_error_message(provider: str, exc: Exception):
    message = str(exc).strip()
    log.exception("%s provider request failed", provider)
    return f"{provider.upper()} error: {message[:700]}"


def build_system_prompt(agent: str):
    memories = get_memories()
    memory_text = (
        "\n\nRelevant saved memory:\n" + "\n".join(f"- {x}" for x in memories)
        if memories else ""
    )
    return (
        "You are a highly capable multi-agent AI assistant. "
        "Be accurate, direct, technically rigorous, and transparent. "
        "Do not claim that tools, tests, deployments, or file changes succeeded "
        "unless their results confirm success. When coding, provide complete "
        "working implementations and verify assumptions. "
        "Use workspace tools when the user asks you to inspect or change files. "
        "Never expose API keys or server secrets.\n\n"
        + AGENTS.get(agent, AGENTS["OpenClaw"])
        + memory_text
    )


async def stream_nvidia(messages, agent):
    if not nvidia_client:
        raise RuntimeError("NVIDIA_API_KEY is not configured on the server.")

    errors = []
    for model in model_candidates("nvidia"):
        working_messages = [dict(m) for m in messages]
        try:
            for _ in range(MAX_TOOL_ROUNDS):
                stream = await nvidia_client.chat.completions.create(
                    model=model,
                    messages=working_messages,
                    tools=TOOL_DEFINITIONS,
                    tool_choice="auto",
                    temperature=0.2,
                    max_tokens=8192,
                    stream=True,
                )

                content_parts = []
                tool_calls = {}

                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.content:
                        content_parts.append(delta.content)
                        yield {"type": "token", "content": delta.content}

                    for call in (getattr(delta, "tool_calls", None) or []):
                        index = call.index
                        item = tool_calls.setdefault(
                            index,
                            {"id": "", "name": "", "arguments": ""},
                        )
                        if call.id:
                            item["id"] += call.id
                        if call.function:
                            if call.function.name:
                                item["name"] += call.function.name
                            if call.function.arguments:
                                item["arguments"] += call.function.arguments

                if not tool_calls:
                    return

                assistant_calls = []
                for item in tool_calls.values():
                    assistant_calls.append({
                        "id": item["id"],
                        "type": "function",
                        "function": {
                            "name": item["name"],
                            "arguments": item["arguments"],
                        },
                    })

                working_messages.append({
                    "role": "assistant",
                    "content": "".join(content_parts) or None,
                    "tool_calls": assistant_calls,
                })

                for item in tool_calls.values():
                    try:
                        args = json.loads(item["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = {}

                    result = await asyncio.to_thread(
                        execute_tool, item["name"], args
                    )

                    yield {
                        "type": "activity",
                        "content": f"Executed workspace tool: {item['name']}",
                    }

                    working_messages.append({
                        "role": "tool",
                        "tool_call_id": item["id"],
                        "content": json.dumps(result, ensure_ascii=False),
                    })

            yield {
                "type": "token",
                "content": "\n\nThe tool-call limit was reached. Please review the workspace results.",
            }
            return

        except Exception as exc:
            errors.append(f"{model}: {exc}")
            log.warning("NVIDIA model %s failed: %s", model, exc)
            continue

    raise RuntimeError("All NVIDIA models failed. " + " | ".join(errors[-4:]))


async def stream_groq(messages):
    if not groq_client:
        raise RuntimeError("GROQ_API_KEY is not configured on the server.")

    errors = []
    for model in model_candidates("groq"):
        try:
            stream = await groq_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.3,
                max_tokens=4096,
                stream=True,
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content
                if content:
                    yield {"type": "token", "content": content}
            return
        except Exception as exc:
            errors.append(f"{model}: {exc}")
            log.warning("Groq model %s failed: %s", model, exc)

    raise RuntimeError("All Groq models failed. " + " | ".join(errors[-4:]))


async def stream_google(messages, image_data=None, image_mime=None):
    if not gemini_client:
        raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is not configured.")

    text_messages = []
    for message in messages:
        if message["role"] == "system":
            continue
        text_messages.append(
            f"{message['role'].upper()}:\n{message['content']}"
        )

    prompt = "\n\n".join(text_messages)
    errors = []

    for model in model_candidates("google"):
        try:
            contents = [prompt]
            if image_data:
                contents.append(
                    types.Part.from_bytes(
                        data=image_data,
                        mime_type=image_mime or "image/jpeg",
                    )
                )

            response = await asyncio.to_thread(
                lambda: gemini_client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        temperature=0.3,
                        max_output_tokens=8192,
                    ),
                )
            )

            answer = response.text or ""
            if not answer:
                raise RuntimeError("Google returned an empty response.")

            for start in range(0, len(answer), 48):
                yield {"type": "token", "content": answer[start:start + 48]}
                await asyncio.sleep(0)
            return

        except Exception as exc:
            errors.append(f"{model}: {exc}")
            log.warning("Google model %s failed: %s", model, exc)

    raise RuntimeError("All Google models failed. " + " | ".join(errors[-4:]))


async def route_with_fallback(messages, provider, agent, image_data=None, image_mime=None):
    errors = []

    if image_data:
        providers = ["google", "nvidia", "groq"]
    elif provider == "nvidia":
        providers = ["nvidia", "google", "groq"]
    elif provider == "groq":
        providers = ["groq", "nvidia", "google"]
    else:
        providers = ["google", "nvidia", "groq"]

    for current in providers:
        try:
            yield {
                "type": "activity",
                "content": f"AI Judge selected {current.upper()} · {agent}",
            }

            if current == "nvidia":
                async for item in stream_nvidia(messages, agent):
                    yield item
            elif current == "groq":
                async for item in stream_groq(messages):
                    yield item
            else:
                async for item in stream_google(
                    messages, image_data, image_mime
                ):
                    yield item

            yield {"type": "provider", "provider": current}
            return

        except Exception as exc:
            errors.append(provider_error_message(current, exc))
            yield {
                "type": "activity",
                "content": f"{current.upper()} unavailable; trying the next provider.",
            }

    yield {
        "type": "error",
        "message": "All configured AI providers failed.\n" + "\n".join(errors),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    try:
        await discover_models()
    except Exception:
        log.exception("Initial model discovery failed")
    yield


app = FastAPI(
    title="Multi-Agent AI",
    version="2.0.0",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.exception("Unhandled application exception")
    return JSONResponse(
        status_code=503,
        content={"error": "The request could not be completed. Please retry."},
    )


@app.get("/health")
@app.get("/healthz")
async def health():
    return {"status": "ok"}


@app.get("/api/health")
async def api_health():
    return {
        "status": "ok",
        "providers": {
            "nvidia": bool(NVIDIA_KEY),
            "groq": bool(GROQ_KEY),
            "google": bool(GEMINI_KEY),
        },
        "discovered_models": {
            "nvidia": len(MODEL_CACHE["nvidia"]),
            "groq": len(MODEL_CACHE["groq"]),
            "google": len(MODEL_CACHE["google"]),
        },
    }


@app.get("/api/chats")
async def api_chats():
    try:
        return {"chats": get_chats()}
    except Exception:
        log.exception("Could not load chat history")
        return {"chats": []}


@app.get("/api/chats/{chat_id}")
async def api_chat_detail(chat_id: str):
    try:
        return {"messages": get_history(chat_id)}
    except Exception:
        log.exception("Could not load chat")
        return {"messages": []}


@app.delete("/api/chats/{chat_id}")
async def api_delete_chat(chat_id: str):
    try:
        delete_chat(chat_id)
        return {"ok": True}
    except Exception:
        log.exception("Could not delete chat")
        return JSONResponse(
            status_code=400,
            content={"error": "Could not delete chat."},
        )


@app.get("/api/memory")
async def api_memory():
    try:
        return {"memories": get_memories(100)}
    except Exception:
        log.exception("Could not load memory")
        return {"memories": []}


@app.post("/api/memory")
async def api_add_memory(request: Request):
    try:
        body = await request.json()
        fact = str(body.get("fact", "")).strip()
        if not fact or len(fact) > 1000:
            return JSONResponse(
                status_code=400,
                content={"error": "Memory must contain 1–1000 characters."},
            )
        save_memory(fact)
        return {"ok": True}
    except Exception:
        log.exception("Could not save memory")
        return JSONResponse(status_code=400, content={"error": "Memory save failed."})


@app.post("/api/chat")
async def api_chat(
    message: str = Form(...),
    chat_id: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    message = message.strip()
    if not message:
        return JSONResponse(
            status_code=400,
            content={"error": "Message cannot be empty."},
        )
    if len(message) > 50000:
        return JSONResponse(
            status_code=413,
            content={"error": "Message exceeds the 50,000 character limit."},
        )

    chat_id = chat_id or str(uuid.uuid4())
    try:
        uuid.UUID(chat_id)
    except ValueError:
        return JSONResponse(
            status_code=400,
            content={"error": "Invalid chat ID."},
        )

    image_data = None
    image_mime = None
    attachment_note = ""

    if file and file.filename:
        try:
            image_data = await file.read(MAX_UPLOAD_BYTES + 1)
            if len(image_data) > MAX_UPLOAD_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"error": "Attachment exceeds the 12 MB limit."},
                )
            image_mime = file.content_type or "application/octet-stream"

            if image_mime.startswith("image/"):
                attachment_note = f"\n[Attached image: {file.filename}]"
            else:
                try:
                    document_text = image_data.decode("utf-8")
                    attachment_note = (
                        f"\n[Attached document: {file.filename}]\n"
                        + document_text[:20000]
                    )
                    image_data = None
                except UnicodeDecodeError:
                    return JSONResponse(
                        status_code=415,
                        content={"error": "Upload an image or a UTF-8 text document."},
                    )
        except Exception:
            log.exception("Attachment processing failed")
            return JSONResponse(
                status_code=400,
                content={"error": "Could not process the attachment."},
            )

    full_message = message + attachment_note

    try:
        create_chat(chat_id)
        save_message(chat_id, "user", full_message)
        history = get_history(chat_id)
        agent_system = build_system_prompt(choose_agent(message))
        provider, route_type, agent = judge_route(message, bool(image_data))

        messages = [{"role": "system", "content": agent_system}] + history
    except Exception:
        log.exception("Could not prepare conversation")
        return JSONResponse(
            status_code=503,
            content={"error": "Conversation storage is temporarily unavailable."},
        )

    async def event_stream():
        assistant_parts = []
        final_provider = provider
        try:
            yield "data: " + json.dumps({
                "type": "status",
                "message": f"AI Judge routing · {route_type}",
                "agent": agent,
            }, ensure_ascii=False) + "\n\n"

            async for item in route_with_fallback(
                messages,
                provider,
                agent,
                image_data,
                image_mime,
            ):
                if item["type"] == "token":
                    assistant_parts.append(item["content"])
                elif item["type"] == "provider":
                    final_provider = item["provider"]

                yield "data: " + json.dumps(
                    item, ensure_ascii=False
                ) + "\n\n"

            answer = "".join(assistant_parts).strip()
            if answer:
                try:
                    save_message(chat_id, "assistant", answer)
                except Exception:
                    log.exception("Could not persist assistant response")

            yield "data: " + json.dumps({
                "type": "done",
                "chat_id": chat_id,
                "provider": final_provider,
                "agent": agent,
            }) + "\n\n"

        except asyncio.CancelledError:
            log.info("Client disconnected during streaming")
            raise
        except Exception as exc:
            log.exception("Streaming failed")
            yield "data: " + json.dumps({
                "type": "error",
                "message": str(exc)[:700],
            }, ensure_ascii=False) + "\n\n"
            yield "data: " + json.dumps({"type": "done", "chat_id": chat_id}) + "\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#212121">
<title>Multi-Agent AI</title>
<script src="https://cdn.tailwindcss.com"></script>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/dompurify/3.2.6/purify.min.js"></script>
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}
html,body{margin:0;width:100%;height:100%;overflow:hidden;background:#212121;color:#ececec;font-family:Arial,Helvetica,sans-serif}
button,textarea{font:inherit}
#app{height:100dvh;display:flex;overflow:hidden}
#sidebar{width:280px;min-width:280px;background:#171717;display:flex;flex-direction:column;z-index:40;transition:transform .25s ease}
#main{min-width:0;flex:1;display:flex;flex-direction:column;height:100dvh;background:#212121}
#backdrop{display:none;position:fixed;inset:0;background:#0009;z-index:35}
#topbar{height:58px;min-height:58px;display:flex;align-items:center;gap:14px;padding:0 18px;border-bottom:1px solid #ffffff0d}
#messages{flex:1;overflow-y:auto;scroll-behavior:smooth;padding:24px 18px 30px}
.message{max-width:850px;margin:0 auto 26px;display:flex;gap:15px;line-height:1.7;font-size:15px;overflow-wrap:anywhere}
.avatar{width:30px;height:30px;min-width:30px;border-radius:50%;display:grid;place-items:center;background:#10a37f;font-weight:bold}
.message-body{min-width:0;flex:1}
.message-body p{margin:0 0 13px}
.message-body pre{position:relative;background:#111827;padding:16px;border-radius:10px;overflow:auto;margin:14px 0}
.message-body code{font-family:ui-monospace,monospace;font-size:13px}
.message-body :not(pre)>code{background:#333;padding:2px 5px;border-radius:4px}
.copy-code{position:absolute;right:8px;top:8px;background:#343434;border:1px solid #555;padding:4px 9px;border-radius:6px;font-size:11px}
#composer-area{padding:10px 18px max(14px,env(safe-area-inset-bottom));width:100%;max-width:900px;margin:0 auto}
#composer{display:flex;align-items:flex-end;gap:10px;background:#2f2f2f;border:1px solid #414141;border-radius:25px;padding:10px 12px;min-height:58px}
#prompt{flex:1;min-width:0;max-height:180px;resize:none;background:transparent;border:0;outline:0;color:white;padding:8px 2px;line-height:1.5;font-size:16px}
#send{width:40px;height:40px;min-width:40px;border-radius:50%;background:#f4f4f4;color:#111;font-size:22px;font-weight:bold}
#send:disabled{opacity:.5}
.history-item{display:flex;align-items:center;gap:8px;padding:10px;border-radius:8px;cursor:pointer;color:#ddd;font-size:14px}
.history-item:hover,.history-item.active{background:#2b2b2b}
#activity{max-width:850px;margin:0 auto 20px;color:#999;font-size:12px}
#activity details{padding-left:44px}
#activity summary{cursor:pointer}
#activity-log{white-space:pre-wrap;padding:8px 0;color:#aaa}
#file-label{cursor:pointer;padding:8px;font-size:22px;color:#bbb}
#attachment{display:none}
#mobile-close{display:none}
#empty{height:100%;display:flex;align-items:center;justify-content:center;text-align:center;color:#ddd;font-size:26px;font-weight:600}
#status{height:20px;text-align:center;color:#888;font-size:11px;padding-bottom:3px}
#toast{position:fixed;bottom:95px;left:50%;transform:translateX(-50%);background:#333;padding:10px 16px;border-radius:10px;display:none;z-index:100;font-size:13px}
@media(max-width:700px){
 #sidebar{position:fixed;left:0;top:0;bottom:0;height:100dvh;width:min(84vw,310px);min-width:0;transform:translateX(-100%);box-shadow:10px 0 40px #0005}
 #sidebar.open{transform:translateX(0)}
 #backdrop.visible{display:block}
 #mobile-close{display:inline-flex}
 #topbar{padding:0 12px;height:54px;min-height:54px}
 #messages{padding:18px 13px 20px}
 .message{font-size:14px;gap:10px}
 #composer-area{padding:8px 10px max(12px,env(safe-area-inset-bottom))}
 #composer{border-radius:24px}
 #empty{font-size:21px}
}
</style>
</head>
<body>
<div id="app">
 <div id="backdrop" onclick="closeSidebar()"></div>
 <aside id="sidebar">
  <div class="p-3 flex items-center justify-between">
   <button onclick="newChat()" class="rounded-lg border border-gray-700 px-3 py-2 hover:bg-gray-700 text-sm">＋ New chat</button>
   <button id="mobile-close" onclick="closeSidebar()" class="p-2 text-xl" aria-label="Close sidebar">✕</button>
  </div>
  <div class="px-4 pt-3 pb-2 text-xs text-gray-500">YOUR CHATS</div>
  <div id="history" class="flex-1 overflow-y-auto px-2"></div>
  <div class="p-3 border-t border-gray-800 text-xs text-gray-500">Multi-Agent AI · Automatic routing</div>
 </aside>

 <main id="main">
  <header id="topbar">
   <button onclick="toggleSidebar()" class="text-2xl w-9 h-9 flex items-center justify-center" aria-label="Open chat history">☰</button>
   <div class="font-medium">Multi-Agent AI</div>
   <div class="ml-auto text-xs text-gray-500" id="connection">Ready</div>
  </header>

  <section id="messages">
   <div id="empty">
    <div>
     <div class="text-3xl mb-4">✳</div>
     <div>How can I help you today?</div>
     <div class="text-sm font-normal text-gray-500 mt-3">Ask anything. AI Judge selects the agent automatically.</div>
    </div>
   </div>
  </section>

  <section id="activity">
   <details>
    <summary>Execution and agent activity</summary>
    <div id="activity-log"></div>
   </details>
  </section>

  <footer id="composer-area">
   <div id="attachment-name" class="text-xs text-gray-400 px-3 pb-2"></div>
   <form id="form">
    <div id="composer">
     <label id="file-label" for="attachment" title="Attach image or text file">＋</label>
     <input id="attachment" type="file" accept="image/*,.txt,.md,.json,.csv,.py,.js,.html,.css">
     <textarea id="prompt" rows="1" placeholder="Message Multi-Agent AI..." autocomplete="off"></textarea>
     <button id="send" type="submit" aria-label="Send message">↑</button>
    </div>
   </form>
   <div id="status">Ready</div>
  </footer>
 </main>
</div>
<div id="toast"></div>

<script>
const $=id=>document.getElementById(id);
let currentChat=null;
let aborter=null;
let selectedFile=null;
let sending=false;

function toast(message){
 const el=$("toast");
 el.textContent=message;
 el.style.display="block";
 setTimeout(()=>el.style.display="none",2600);
}
function toggleSidebar(){
 if(window.innerWidth<=700){
  $("sidebar").classList.toggle("open");
  $("backdrop").classList.toggle("visible");
 }else{
  $("sidebar").style.display=$("sidebar").style.display==="none"?"flex":"none";
 }
}
function closeSidebar(){
 $("sidebar").classList.remove("open");
 $("backdrop").classList.remove("visible");
}
function newChat(){
 currentChat=crypto.randomUUID();
 $("messages").innerHTML='<div id="empty"><div><div class="text-3xl mb-4">✳</div><div>How can I help you today?</div><div class="text-sm font-normal text-gray-500 mt-3">Ask anything. AI Judge selects the agent automatically.</div></div></div>';
 $("activity-log").textContent="";
 $("prompt").focus();
 closeSidebar();
}
function scrollBottom(){
 $("messages").scrollTop=$("messages").scrollHeight;
}
function addActivity(text){
 const log=$("activity-log");
 const line=document.createElement("div");
 line.textContent="• "+text;
 log.appendChild(line);
}
function renderMarkdown(text){
 const html=marked.parse(text||"");
 return DOMPurify.sanitize(html);
}
function addMessage(role,text){
 const empty=$("empty");
 if(empty)empty.remove();
 const row=document.createElement("div");
 row.className="message";
 const avatar=document.createElement("div");
 avatar.className="avatar";
 avatar.textContent=role==="user"?"U":"✳";
 const body=document.createElement("div");
 body.className="message-body";
 body.innerHTML=renderMarkdown(text);
 row.append(avatar,body);
 $("messages").appendChild(row);
 decorateCode(body);
 scrollBottom();
 return body;
}
function decorateCode(root){
 root.querySelectorAll("pre code").forEach(code=>{
  try{hljs.highlightElement(code)}catch(e){}
  const pre=code.parentElement;
  if(pre.querySelector(".copy-code"))return;
  const btn=document.createElement("button");
  btn.className="copy-code";
  btn.textContent="Copy";
  btn.onclick=async()=>{
   try{
    await navigator.clipboard.writeText(code.innerText);
    btn.textContent="Copied";
    setTimeout(()=>btn.textContent="Copy",1200);
   }catch(e){toast("Clipboard unavailable")}
  };
  pre.appendChild(btn);
 });
}
async function loadChats(){
 try{
  const res=await fetch("/api/chats");
  const data=await res.json();
  $("history").innerHTML="";
  (data.chats||[]).forEach(chat=>{
   const item=document.createElement("div");
   item.className="history-item";
   const title=document.createElement("span");
   title.className="truncate flex-1";
   title.textContent=chat.title||"New chat";
   const del=document.createElement("button");
   del.textContent="×";
   del.className="text-gray-500 px-2";
   del.title="Delete chat";
   del.onclick=async ev=>{
    ev.stopPropagation();
    await fetch("/api/chats/"+chat.id,{method:"DELETE"});
    if(currentChat===chat.id)newChat();
    loadChats();
   };
   item.append(title,del);
   item.onclick=()=>openChat(chat.id);
   $("history").appendChild(item);
  });
 }catch(e){console.error(e)}
}
async function openChat(id){
 try{
  const res=await fetch("/api/chats/"+id);
  const data=await res.json();
  currentChat=id;
  $("messages").innerHTML="";
  (data.messages||[]).forEach(m=>addMessage(m.role,m.content));
  if(!(data.messages||[]).length){
   $("messages").innerHTML='<div id="empty">How can I help you today?</div>';
  }
  closeSidebar();
 }catch(e){toast("Could not load chat")}
}
function setSending(value){
 sending=value;
 $("send").disabled=value;
 $("send").textContent=value?"…":"↑";
 $("status").textContent=value?"Working…":"Ready";
 $("connection").textContent=value?"Generating":"Ready";
}
$("prompt").addEventListener("input",()=>{
 const el=$("prompt");
 el.style.height="auto";
 el.style.height=Math.min(el.scrollHeight,180)+"px";
});
$("attachment").addEventListener("change",ev=>{
 selectedFile=ev.target.files[0]||null;
 $("attachment-name").textContent=selectedFile?"Attached: "+selectedFile.name:"";
});
$("form").addEventListener("submit",async ev=>{
 ev.preventDefault();
 if(sending)return;
 const text=$("prompt").value.trim();
 if(!text&&!selectedFile)return;
 if(!currentChat)currentChat=crypto.randomUUID();

 const form=new FormData();
 form.append("message",text||"Please inspect this attachment.");
 form.append("chat_id",currentChat);
 if(selectedFile)form.append("file",selectedFile);

 addMessage("user",text+(selectedFile?"\n\n[Attachment: "+selectedFile.name+"]":""));
 $("prompt").value="";
 $("prompt").style.height="auto";
 selectedFile=null;
 $("attachment").value="";
 $("attachment-name").textContent="";
 $("activity-log").textContent="";
 const assistantBody=addMessage("assistant","");
 setSending(true);
 aborter=new AbortController();

 try{
  const response=await fetch("/api/chat",{
   method:"POST",body:form,signal:aborter.signal
  });
  if(!response.ok){
   const error=await response.json().catch(()=>({}));
   throw new Error(error.error||"Request failed: "+response.status);
  }
  const reader=response.body.getReader();
  const decoder=new TextDecoder();
  let buffer="";
  let answer="";

  while(true){
   const {value,done}=await reader.read();
   if(done)break;
   buffer+=decoder.decode(value,{stream:true});
   const events=buffer.split("\n\n");
   buffer=events.pop()||"";

   for(const event of events){
    const line=event.split("\n").find(x=>x.startsWith("data: "));
    if(!line)continue;
    let data;
    try{data=JSON.parse(line.slice(6))}catch(e){continue}

    if(data.type==="token"){
     answer+=data.content;
     assistantBody.innerHTML=renderMarkdown(answer);
     decorateCode(assistantBody);
     scrollBottom();
    }else if(data.type==="activity"){
     addActivity(data.content);
    }else if(data.type==="status"){
     $("status").textContent=data.message||"Working…";
     if(data.agent)addActivity("Agent: "+data.agent);
    }else if(data.type==="error"){
     answer+=(answer?"\n\n":"")+"⚠ "+data.message;
     assistantBody.innerHTML=renderMarkdown(answer);
     decorateCode(assistantBody);
    }else if(data.type==="provider"){
     addActivity("Provider: "+data.provider);
    }
   }
  }
  if(!answer)assistantBody.textContent="No response was returned. Please try again.";
 }catch(error){
  if(error.name==="AbortError"){
   addActivity("Generation stopped.");
  }else{
   assistantBody.textContent="Error: "+error.message;
   toast(error.message);
  }
 }finally{
  setSending(false);
  aborter=null;
  loadChats();
  $("prompt").focus();
 }
});
$("prompt").addEventListener("keydown",ev=>{
 if(ev.key==="Enter"&&!ev.shiftKey){
  ev.preventDefault();
  $("form").requestSubmit();
 }
});
window.addEventListener("resize",()=>{
 if(window.innerWidth>700)closeSidebar();
});
newChat();
loadChats();
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        log_level="info",
    )