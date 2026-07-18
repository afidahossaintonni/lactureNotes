
import html as html_lib
import json
import re
import sqlite3
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from audio_read import transcribe_audio, unload_model, warmup as warmup_whisper
from pdf_read import extract_from_pdf, warmup as warmup_glm
from notes_llm import generate_notes

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
DB_PATH = BASE_DIR / "data" / "tokito.db"
JOBS = {}

UPLOADS_DIR.mkdir(exist_ok=True)
DB_PATH.parent.mkdir(exist_ok=True)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            created_at TEXT,
            title TEXT,
            status TEXT,
            error TEXT,
            notes TEXT,
            meta TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_job(job):
    meta = {
        "audio_path": job.get("audio_path"),
        "pdf_paths": job.get("pdf_paths", []),
        "question_paths": job.get("question_paths", []),
        "questions": job.get("questions", []),
    }

    notes = None
    if job.get("notes"):
        notes = json.dumps(job["notes"])

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT OR REPLACE INTO jobs "
        "(job_id, created_at, title, status, error, notes, meta) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            job["job_id"],
            job["created_at"],
            job.get("title"),
            job.get("status"),
            job.get("error"),
            notes,
            json.dumps(meta),
        ),
    )
    conn.commit()
    conn.close()

def load_jobs():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC").fetchall()
    conn.close()

    for row in rows:
        job = dict(row)

        if job["notes"]:
            job["notes"] = json.loads(job["notes"])
        else:
            job["notes"] = None

        if job["meta"]:
            meta = json.loads(job["meta"])
        else:
            meta = {}
        job.update(meta)
        del job["meta"]

        if job.get("status") == "processing":
            job["status"] = "failed"
            job["error"] = "Server stopped during processing."
            save_job(job)

        JOBS[job["job_id"]] = job

def esc(s):
    if s is None:
        return ""
    return html_lib.escape(str(s))


def format_answer(s):
    out = esc(s)
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"(?m)^\s*\*\s+", "&bull; ", out)
    out = out.replace("\n", "<br>")
    return out

def render_page(page_title, css_file, active, body):
    links = [("/", "Home"), ("/upload", "Upload"), ("/history", "History")]
    nav = ""
    for href, label in links:
        cls = "nav-button"
        if href == active:
            cls = "nav-button active"
        nav += '<a class="' + cls + '" href="' + href + '">' + label + '</a>'

    page = "<!DOCTYPE html>\n"
    page += '<html lang="en">\n<head>\n'
    page += '<meta charset="UTF-8">\n'
    page += '<meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
    page += "<title>" + esc(page_title) + "</title>\n"
    page += '<link rel="stylesheet" href="/assets/common.css">\n'
    page += '<link rel="stylesheet" href="/assets/' + css_file + '">\n'
    page += "</head>\n<body>\n"
    page += '<header><div class="container topbar">'
    page += '<a class="logo" href="/">Tokito</a>'
    page += "<nav>" + nav + "</nav>"
    page += "</div></header>\n"
    page += '<main class="container"><section class="page active">\n'
    page += body
    page += "\n</section></main>\n"
    page += "</body>\n</html>\n"
    return page


def build_notes_html(notes):
    if not notes:
        return '<div class="paper"><div class="paper-head"><h1>Notes not ready</h1></div></div>'

    body = '<div class="paper">'
    body += '<div class="paper-head"><h1>' + esc(notes.get("title")) + "</h1>"
    body += '<p class="muted small">' + esc(notes.get("date")) + "</p></div>"

    if notes.get("summary"):
        body += '<div class="note-section"><h3>Summary</h3><p>' + format_answer(notes["summary"]) + "</p></div>"

    for s in notes.get("sections", []):
        body += '<div class="note-section"><h3>' + esc(s.get("heading")) + "</h3><ul>"
        for p in s.get("points", []):
            body += "<li>" + format_answer(p) + "</li>"
        body += "</ul></div>"

    concepts = notes.get("key_concepts", [])
    if concepts:
        body += '<div class="note-section"><h3>Key concepts</h3><ul>'
        for c in concepts:
            body += "<li><strong>" + esc(c.get("term")) + "</strong> — " + format_answer(c.get("definition")) + "</li>"
        body += "</ul></div>"

    examples = notes.get("examples", [])
    if examples:
        body += '<div class="note-section"><h3>Examples</h3>'
        for e in examples:
            body += '<div class="example"><h4>' + esc(e.get("title")) + "</h4><pre>" + esc(e.get("content")) + "</pre></div>"
        body += "</div>"

    body += '<div class="note-section"><h3>Questions</h3><ol>'
    for q in notes.get("questions", []):
        if isinstance(q, dict):
            body += "<li><strong>Q:</strong> " + esc(q.get("q")) + "<br><strong>A:</strong> " + format_answer(q.get("a")) + "</li>"
        else:
            body += "<li>" + esc(q) + "</li>"
    body += "</ol></div>"

    body += "</div>"
    return body

def build_history_html(items, q):
    body = '<div class="section-head with-action">'
    body += "<div><h2>History</h2><p>Previously processed lectures</p></div>"
    body += '<form method="get" action="/history">'
    body += '<input type="search" name="q" value="' + esc(q) + '" placeholder="Search">'
    body += "</form></div>"

    body += '<div id="history-list">'
    if not items:
        body += '<p class="muted">No history yet. Upload a lecture to get started.</p>'
    else:
        for item in items:
            body += '<a class="history-item" href="/notes?job=' + esc(item["job_id"]) + '">'
            body += "<h3>" + esc(item["title"]) + "</h3>"
            body += '<p><span class="badge badge-' + esc(item["status"]) + '">' + esc(item["status"]) + "</span>"
            body += "<span>" + esc(item["created_display"]) + "</span></p>"
            body += "</a>"
    body += "</div>"
    return body

def run_pipeline(job):
    try:
        transcript = ""
        if job.get("audio_path"):
            transcript = transcribe_audio(job["audio_path"])
            unload_model()

        pdf_text = ""
        for path in job.get("pdf_paths", []):
            pages = extract_from_pdf(path)
            for page_num in pages:
                pdf_text += pages[page_num] + "\n"

        questions = []
        for q in job.get("questions") or []:
            questions.append(q)
        for qpath in job.get("question_paths", []):
            if qpath.lower().endswith(".pdf"):
                pages = extract_from_pdf(qpath)
                text = ""
                for page_num in pages:
                    text += pages[page_num] + "\n"
                questions.append(text.strip())

        try:
            llm = generate_notes(job["title"], transcript, pdf_text, questions)
        except Exception as e:
            llm = {
                "title": job["title"],
                "summary": "LLM step failed: " + str(e),
                "sections": [],
                "key_concepts": [],
                "examples": [],
                "questions": [],
            }
            if transcript:
                llm["sections"].append({"heading": "Transcript", "points": [transcript]})
            if pdf_text:
                llm["sections"].append({"heading": "Slides / PDFs", "points": [pdf_text]})
            for q in questions:
                if q:
                    llm["questions"].append({"q": q, "a": ""})

        notes = {
            "title": job["title"],
            "date": datetime.utcnow().strftime("%Y-%m-%d"),
            "summary": llm.get("summary", ""),
            "sections": llm.get("sections", []),
            "key_concepts": llm.get("key_concepts", []),
            "examples": llm.get("examples", []),
            "questions": llm.get("questions", []),
        }
        if llm.get("title"):
            notes["title"] = llm["title"]

        job["notes"] = notes
        job["status"] = "completed"

    except Exception as e:
        job["status"] = "failed"
        job["error"] = str(e)

    save_job(job)

init_db()
load_jobs()

@asynccontextmanager
async def lifespan(app):
    def warm():
        warmup_whisper()
        warmup_glm()
    threading.Thread(target=warm, daemon=True).start()
    yield

app = FastAPI(lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=BASE_DIR / "src"), name="assets")


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "src" / "index.html")


@app.get("/upload")
def upload_page():
    return FileResponse(BASE_DIR / "src" / "upload.html")


@app.post("/upload")
async def do_upload(request: Request):
    form = await request.form()
    audio = form.get("audio")
    pdf_files = form.getlist("pdf_files")
    question_files = form.getlist("question_files")

    has_audio = False
    if audio is not None and audio.filename:
        has_audio = True

    real_pdfs = []
    for f in pdf_files:
        if f.filename:
            real_pdfs.append(f)

    if not has_audio and not real_pdfs:
        return RedirectResponse(url="/upload", status_code=303)

    job_id = str(uuid.uuid4())
    job_dir = UPLOADS_DIR / job_id
    job_dir.mkdir()

    audio_path = None
    title = None
    if has_audio:
        audio_name = Path(audio.filename).name
        path = job_dir / audio_name
        path.write_bytes(await audio.read())
        audio_path = str(path)
        title = Path(audio_name).stem

    pdf_paths = []
    for f in real_pdfs:
        p = job_dir / Path(f.filename).name
        p.write_bytes(await f.read())
        pdf_paths.append(str(p))

    if not title and pdf_paths:
        title = Path(pdf_paths[0]).stem

    question_paths = []
    question_texts = []
    for f in question_files:
        if not f.filename:
            continue
        data = await f.read()
        name = Path(f.filename).name
        if name.lower().endswith(".pdf"):
            p = job_dir / name
            p.write_bytes(data)
            question_paths.append(str(p))
        else:
            question_texts.append(data.decode("utf-8", errors="ignore"))

    if not title:
        title = "Untitled"

    job = {
        "job_id": job_id,
        "title": title,
        "status": "processing",
        "error": None,
        "notes": None,
        "created_at": datetime.utcnow().isoformat(),
        "audio_path": audio_path,
        "pdf_paths": pdf_paths,
        "question_paths": question_paths,
        "questions": question_texts,
    }
    JOBS[job_id] = job
    save_job(job)

    await run_in_threadpool(run_pipeline, job)

    return RedirectResponse(url="/notes?job=" + job_id, status_code=303)


@app.get("/notes")
def notes_page(job: str = ""):
    j = JOBS.get(job)

    notes = None
    if j and j.get("notes"):
        notes = j["notes"]

    body = build_notes_html(notes)
    return HTMLResponse(render_page("Notes — Tokito", "notes.css", "", body))


@app.get("/history")
def history_page(q: str = ""):
    items = list(JOBS.values())
    items.sort(key=lambda x: x["created_at"], reverse=True)

    query = q.lower()

    view = []
    for it in items:
        title = it.get("title") or "Untitled"
        if query and query not in title.lower():
            continue

        created = it.get("created_at") or ""
        display = created
        try:
            display = datetime.fromisoformat(created).strftime("%Y-%m-%d %H:%M")
        except Exception:
            pass

        view.append({
            "job_id": it["job_id"],
            "title": title,
            "status": it.get("status") or "pending",
            "created_display": display,
        })

    body = build_history_html(view, q)
    return HTMLResponse(render_page("History — Tokito", "history.css", "/history", body))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, timeout_keep_alive=600)
