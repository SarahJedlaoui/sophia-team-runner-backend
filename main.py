# backend/main.py
import json
import os
import io
import asyncio
from typing import Dict, List, Optional, Set, Tuple
from fastapi import FastAPI, WebSocket, Query
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
load_dotenv()
import openai
from fastapi import Depends, HTTPException
from sqlmodel import select, Session
from db import engine
import boto3
from fastapi.responses import Response
from fastapi.responses import StreamingResponse, JSONResponse
from db import init_db, get_session
from models import Checkin, CheckinQuestion, CheckinResponse
from schemas import CheckinCreate, CheckinListItem, CheckinDetail, ResponseCreate

from amazon_transcribe.client import TranscribeStreamingClient
from amazon_transcribe.model import TranscriptEvent
from starlette.websockets import WebSocketState
import datetime, hashlib, hmac
from urllib.parse import quote

from starlette.websockets import WebSocketDisconnect
from pydantic import BaseModel
from xml.sax.saxutils import escape

app = FastAPI(title="Sophia Backend (Milestone 1)")

@app.on_event("startup")
def _startup():
    init_db()

openai.api_key = os.getenv("OPENAI_API_KEY")
origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
# Allow local dev front-end
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],      # for first deploy you can use "*" then tighten
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

POLLY_REGION = os.getenv("AWS_REGION", "us-east-1")
_polly = boto3.client("polly", region_name=POLLY_REGION)


# ---------- In-memory state (single team prototype) ----------
TEAM_ID = "team1"

class ClientMeta:
    def __init__(self, ws: WebSocket, name: str, role: str, team_id: str):
        self.ws = ws
        self.name = name
        self.role = role  # "manager" | "team"
        self.team_id = team_id

class ConnectionManager:
    def __init__(self):
        # team_id -> set of WebSocket
        self.rooms: Dict[str, Set[WebSocket]] = {}
        # WebSocket -> meta
        self.clients: Dict[WebSocket, ClientMeta] = {}

    async def connect(self, websocket: WebSocket, name: str, role: str, team_id: str):
        await websocket.accept()
        self.rooms.setdefault(team_id, set()).add(websocket)
        self.clients[websocket] = ClientMeta(websocket, name, role, team_id)
        # announce join
        await self.broadcast(team_id, {
            "type": "system",
            "text": f"{name} ({role}) joined."
        })

    def disconnect(self, websocket: WebSocket):
        meta = self.clients.get(websocket)
        if not meta:
            return
        if meta.team_id in self.rooms:
            self.rooms[meta.team_id].discard(websocket)
        self.clients.pop(websocket, None)

    async def send_to(self, websocket: WebSocket, payload: dict):
        await websocket.send_text(json.dumps(payload))

    async def broadcast(self, team_id: str, payload: dict):
        for conn in list(self.rooms.get(team_id, [])):
            try:
                await conn.send_text(json.dumps(payload))
            except Exception:
                # drop dead connections
                self.disconnect(conn)

    async def broadcast_to_role(self, team_id: str, role: str, payload: dict):
        for conn in list(self.rooms.get(team_id, [])):
            meta = self.clients.get(conn)
            if meta and meta.role == role:
                try:
                    await conn.send_text(json.dumps(payload))
                except Exception:
                    self.disconnect(conn)

    def get_meta(self, websocket: WebSocket) -> Optional[ClientMeta]:
        return self.clients.get(websocket)

manager = ConnectionManager()

# A single "check-in session" per team (prototype)
class CheckinSession:
    def __init__(self):
        self.active: bool = False
        self.checkin_id: Optional[int] = None
        self.question: Optional[str] = None
        self.question_id: Optional[int] = None


sessions: Dict[str, CheckinSession] = {TEAM_ID: CheckinSession()}

@app.get("/ping")
def ping():
    return {"ok": True}


async def gpt_summarize(question: str, responses: List[Tuple[str, str]]) -> str:
    if not responses:
        return "No responses were received."
    # Build a concise prompt
    joined = "\n".join([f"- {name}: {txt}" for name, txt in responses])
    prompt = (
        "You are Sophia, an assistant. Summarize the team's updates concisely.\n"
        f"Question asked: \"{question}\"\n"
        "Team responses:\n"
        f"{joined}\n\n"
        "Produce 4-7 bullet points highlighting progress, blockers, and patterns."
    )

    completion = await asyncio.to_thread(
        openai.chat.completions.create,
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return completion.choices[0].message.content.strip()

async def gpt_rewrite_question(original_ask: str) -> str:
    prompt = (
        "Rewrite the manager's ask into ONE clear, polite team prompt, "
        "max 1-2 sentences, keep it practical and specific.\n\n"
        f"Manager ask: \"{original_ask}\""
    )
    completion = await asyncio.to_thread(
        openai.chat.completions.create,
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return completion.choices[0].message.content.strip()

@app.websocket("/ws/team/{team_id}")
async def ws_endpoint(websocket: WebSocket, team_id: str):
    name = websocket.query_params.get("name", "Anon")
    role = websocket.query_params.get("role", "team")
    await manager.connect(websocket, name, role, team_id)

    try:
        while True:
            # ✅ generic receive: don't assume text
            message = await websocket.receive()

            # connection closed?
            if message["type"] == "websocket.disconnect":
                break

            # TEXT frame?
            if "text" in message and message["text"] is not None:
                try:
                    msg = json.loads(message["text"])
                except Exception:
                    await manager.send_to(websocket, {"type": "error", "text": "Invalid JSON"})
                    continue

                meta = manager.get_meta(websocket)
                if not meta:
                    continue

                mtype = msg.get("type")

                if mtype == "chat":
                    await manager.broadcast(meta.team_id, {
                        "type": "chat",
                        "from": meta.name,
                        "role": meta.role,
                        "text": msg.get("text", "")
                    })

                elif mtype == "start_checkin" and meta.role == "manager":
                    original_ask = msg.get("ask", "").strip()
                    if not original_ask:
                        await manager.send_to(websocket, {"type": "error", "text": "Please provide what you want to ask the team."})
                        continue

                    from sqlmodel import Session as _Session
                    with _Session(engine) as s:
                        chk = Checkin(team_id=meta.team_id, title=original_ask, created_by=meta.name)
                        s.add(chk); s.commit(); s.refresh(chk)

                        q = CheckinQuestion(checkin_id=chk.id, idx=1, text=original_ask)
                        s.add(q); s.commit(); s.refresh(q)

                        # capture primitives before session closes
                        chk_id = chk.id
                        chk_title = chk.title
                        chk_created_at = chk.created_at.isoformat()
                        chk_status = chk.status
                        q_id = q.id

                    sess = sessions.setdefault(meta.team_id, CheckinSession())
                    sess.active = True
                    sess.checkin_id = chk_id
                    sess.question = original_ask
                    sess.question_id = q_id

                    await manager.broadcast(meta.team_id, {
                        "type": "new_checkin",
                        "checkin": {
                            "id": chk_id,
                            "title": chk_title,
                            "created_at": chk_created_at,
                            "status": chk_status,
                            "question_count": 1
                        }
                    })
                    await manager.broadcast_to_role(meta.team_id, "manager", {
                        "type": "system",
                        "text": f'Check-in created (#{chk_id}) and sent to team.'
                    })

                elif mtype == "team_response" and meta.role == "team":
                    sess = sessions.get(meta.team_id)
                    if not sess or not sess.active or not sess.checkin_id or not sess.question_id:
                        await manager.send_to(websocket, {"type": "error", "text": "No active check-in right now."})
                        continue

                    answer = msg.get("text", "").strip()
                    if not answer:
                        continue

                    from sqlmodel import Session as _Session, select as _select
                    with _Session(engine) as s:
                        chk = s.get(Checkin, sess.checkin_id)
                        if not chk or chk.status != "open":
                            await manager.send_to(websocket, {"type": "error", "text": "Check-in closed."})
                            continue

                        r = CheckinResponse(
                            checkin_id=sess.checkin_id,
                            question_id=sess.question_id,
                            user_name=meta.name,
                            text=answer
                        )
                        s.add(r); s.commit()

                        total = len(s.exec(_select(CheckinResponse).where(CheckinResponse.checkin_id == sess.checkin_id)).all())

                    await manager.broadcast_to_role(meta.team_id, "manager", {
                        "type": "new_response",
                        "checkin_id": sess.checkin_id,
                        "from": meta.name,
                        "question_id": sess.question_id,
                        "text": answer,
                        "count": total
                    })

                    await manager.send_to(websocket, {"type": "system", "text": "Thanks! Your response was recorded."})

                elif mtype == "summarize_now" and meta.role == "manager":
                    sess = sessions.get(meta.team_id)
                    if not sess or not sess.active or not sess.checkin_id:
                        await manager.send_to(websocket, {"type": "error", "text": "No active check-in to summarize."})
                        continue

                    from sqlmodel import Session as _Session, select as _select
                    with _Session(engine) as s:
                        chk = s.get(Checkin, sess.checkin_id)
                        if not chk:
                            await manager.send_to(websocket, {"type": "error", "text": "Check-in not found."})
                            continue
                        questions = s.exec(_select(CheckinQuestion).where(CheckinQuestion.checkin_id == chk.id).order_by(CheckinQuestion.idx)).all()
                        responses = s.exec(_select(CheckinResponse).where(CheckinResponse.checkin_id == chk.id)).all()
                        summary_text = _build_simple_summary(questions, responses)
                        chk.status = "closed"; chk.summary = summary_text
                        s.add(chk); s.commit()

                    total_responses = len(responses)
                    sess.active = False

                    await manager.broadcast_to_role(meta.team_id, "manager", {
                        "type": "summary",
                        "question": sess.question,
                        "summary": summary_text,
                        "total_responses": total_responses
                    })
                    await manager.broadcast_to_role(meta.team_id, "team", {
                        "type": "system",
                        "text": "Check-in closed. Thanks for responding!"
                    })

                elif mtype == "config":
                    # If a voice client ever hits this socket by mistake, ignore it
                    continue

                else:
                    await manager.send_to(websocket, {"type": "error", "text": f"Unknown or unauthorized message type: {mtype}"})

            # BYTES frame? (ignore safely)
            elif "bytes" in message and message["bytes"] is not None:
                # This socket doesn't accept binary; ignore instead of crashing.
                continue

    except WebSocketDisconnect:
        meta = manager.get_meta(websocket)
        manager.disconnect(websocket)
        if meta:
            await manager.broadcast(meta.team_id, {"type": "system", "text": f"{meta.name} ({meta.role}) left."})


# ---- naive summary for Milestone 1  ----
def simple_summary(question: Optional[str], responses: List[Tuple[str, str]]) -> str:
    if not responses:
        return "No responses were received."
    lines = [f"Summary of {len(responses)} response(s):"]
    # very basic: bullet the responses; GPT will come next
    for name, txt in responses:
        lines.append(f"- {name}: {txt}")
    return "\n".join(lines)

def _build_simple_summary(questions, responses) -> str:
    if not responses:
        return "No responses were received."
    by_q = {q.id: [] for q in questions}
    for r in responses:
        by_q.setdefault(r.question_id, []).append((r.user_name, r.text))
    lines = []
    for q in sorted(questions, key=lambda x: x.idx):
        lines.append(f"Q{q.idx}: {q.text}")
        items = by_q.get(q.id, [])
        if not items:
            lines.append("- No responses.")
        else:
            for name, txt in items:
                lines.append(f"- {name}: {txt}")
        lines.append("")
    return "\n".join(lines).strip()


@app.post("/checkins")
async def create_checkin(body: CheckinCreate, session: Session = Depends(get_session)):
    chk = Checkin(team_id=TEAM_ID, title=body.title.strip(), created_by=body.created_by.strip())
    session.add(chk); session.commit(); session.refresh(chk)

    qtexts = [q.strip() for q in body.questions if q.strip()]
    for i, q in enumerate(qtexts, start=1):
        session.add(CheckinQuestion(checkin_id=chk.id, idx=i, text=q))
    session.commit()

    # 🔁 replace create_task(...) with a direct await
    await manager.broadcast(TEAM_ID, {
        "type": "new_checkin",
        "checkin": {
            "id": chk.id,
            "title": chk.title,
            "created_at": chk.created_at.isoformat(),
            "status": chk.status,
            "question_count": len(qtexts)
        }
    })

    return {"ok": True, "checkin_id": chk.id}

@app.get("/checkins")
def list_checkins(status: Optional[str] = None, session: Session = Depends(get_session)):
    query = select(Checkin).where(Checkin.team_id == TEAM_ID)
    if status:
        query = query.where(Checkin.status == status)
    rows = session.exec(query.order_by(Checkin.created_at.desc())).all()

    items: list[CheckinListItem] = []
    for c in rows:
        qcount = len(session.exec(select(CheckinQuestion).where(CheckinQuestion.checkin_id == c.id)).all())
        rcount = len(session.exec(select(CheckinResponse).where(CheckinResponse.checkin_id == c.id)).all())
        items.append(CheckinListItem(
            id=c.id,
            title=c.title,
            status=c.status,
            created_at=c.created_at.isoformat(),
            question_count=qcount,
            response_count=rcount,
            summary=c.summary
        ))
    return {"items": [i.dict() for i in items]}

@app.get("/checkins/{cid}")
def get_checkin(
    cid: int,
    for_user: Optional[str] = None,
    include_responses: bool = False,
    session: Session = Depends(get_session),
):
    c = session.get(Checkin, cid)
    if not c:
        raise HTTPException(404, "Check-in not found")

    questions = session.exec(
        select(CheckinQuestion).where(CheckinQuestion.checkin_id == cid).order_by(CheckinQuestion.idx)
    ).all()
    all_res = session.exec(
        select(CheckinResponse).where(CheckinResponse.checkin_id == cid)
    ).all()

    my = []
    if for_user:
        my = [
            {"question_id": r.question_id, "text": r.text, "created_at": r.created_at.isoformat(), "user_name": r.user_name}
            for r in all_res if r.user_name == for_user
        ]

    # If manager asks for responses, include them grouped by question
    responses_by_question = None
    if include_responses:
        by_q: dict[int, list[dict]] = {q.id: [] for q in questions}
        for r in all_res:
            by_q.setdefault(r.question_id, []).append({
                "user_name": r.user_name,
                "text": r.text,
                "created_at": r.created_at.isoformat(),
                "question_id": r.question_id,
            })
        responses_by_question = {
            str(q.id): by_q.get(q.id, [])
            for q in sorted(questions, key=lambda x: x.idx)
        }

    detail = CheckinDetail(
        id=c.id,
        title=c.title,
        status=c.status,
        created_at=c.created_at.isoformat(),
        summary=c.summary,
        questions=[{"id": q.id, "idx": q.idx, "text": q.text} for q in questions],
        responses_count=len(all_res),
        my_responses=my
    ).dict()

    if include_responses:
        detail["responses_by_question"] = responses_by_question

    return detail

@app.post("/checkins/{cid}/responses")
async def add_response(cid: int, body: ResponseCreate, session: Session = Depends(get_session)):
    c = session.get(Checkin, cid)
    if not c:
        raise HTTPException(404, "Check-in not found")
    if c.status != "open":
        raise HTTPException(400, "Check-in is closed")

    q = session.get(CheckinQuestion, body.question_id)
    if not q or q.checkin_id != cid:
        raise HTTPException(400, "Invalid question_id")

    r = CheckinResponse(
        checkin_id=cid,
        question_id=body.question_id,
        user_name=body.user_name.strip(),
        text=body.text.strip()
    )
    session.add(r); session.commit(); session.refresh(r)

    total = len(
        session.exec(
            select(CheckinResponse).where(CheckinResponse.checkin_id == cid)
        ).all()
    )

    # 🔁 await instead of create_task
    await manager.broadcast_to_role(TEAM_ID, "manager", {
        "type": "new_response",
        "checkin_id": cid,
        "from": r.user_name,
        "question_id": r.question_id,
        "text": r.text,
        "count": total
    })

    return {"ok": True, "response_id": r.id}

@app.post("/checkins/{cid}/close")
async def close_checkin(cid: int, session: Session = Depends(get_session)):
    c = session.get(Checkin, cid)
    if not c:
        raise HTTPException(404, "Check-in not found")
    if c.status == "closed":
        # still broadcast so UI can refresh
        await manager.broadcast_to_role(TEAM_ID, "manager", {
            "type": "summary",
            "question": c.title,
            "summary": c.summary or "",
            "total_responses": session.exec(select(CheckinResponse).where(CheckinResponse.checkin_id == cid)).count()
        })
        return {"ok": True, "summary": c.summary}

    questions = session.exec(
        select(CheckinQuestion).where(CheckinQuestion.checkin_id == cid).order_by(CheckinQuestion.idx)
    ).all()
    responses = session.exec(
        select(CheckinResponse).where(CheckinResponse.checkin_id == cid)
    ).all()

    summary = _build_simple_summary(questions, responses)
    c.status = "closed"; c.summary = summary
    session.add(c); session.commit()

    # Broadcast the actual summary
    await manager.broadcast_to_role(TEAM_ID, "manager", {
        "type": "summary",
        "question": c.title,
        "summary": summary,
        "total_responses": len(responses)
    })

    return {"ok": True, "summary": summary}



# ------------------ PRODUCTION STT (AWS Transcribe) ------------------

@app.websocket("/ws/stt")
async def stt_stream(websocket: WebSocket):
    # Accept once
    if websocket.application_state == WebSocketState.DISCONNECTED:
        return
    try:
        await websocket.accept()
    except RuntimeError:
        return

    # Notify client
    try:
        await websocket.send_text(json.dumps({"type": "stt_ready", "language": "en-US"}))
    except RuntimeError:
        return

    # Optional config
    language_code = "en-US"
    try:
        init = await asyncio.wait_for(websocket.receive_text(), timeout=0.5)
        try:
            data = json.loads(init)
            if isinstance(data, dict) and data.get("type") == "config":
                language_code = data.get("language_code", language_code)
        except Exception:
            pass
    except asyncio.TimeoutError:
        pass

    # AWS Transcribe client (needs AWS_* env + AWS_REGION)
    client = TranscribeStreamingClient(region=os.getenv("AWS_REGION", "us-east-1"))

    # Start bidirectional stream
    stream = await client.start_stream_transcription(
        language_code=language_code,
        media_sample_rate_hz=16000,
        media_encoding="pcm",
        enable_partial_results_stabilization=False,
    )

    async def forward_audio():
        """Browser -> Transcribe"""
        try:
            while True:
                msg = await websocket.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if "bytes" in msg and msg["bytes"] is not None:
                    await stream.input_stream.send_audio_event(audio_chunk=msg["bytes"])
                elif "text" in msg and msg["text"] is not None:
                    try:
                        d = json.loads(msg["text"])
                        if d.get("type") == "stop":
                            break
                    except Exception:
                        pass
        finally:
            await stream.input_stream.end_stream()

    async def relay_transcripts():
        """Transcribe -> Browser"""
        async for event in stream.output_stream:
            if isinstance(event, TranscriptEvent):
                for res in event.transcript.results:
                    if not res.alternatives:
                        continue
                    text = res.alternatives[0].transcript
                    is_final = not res.is_partial
                    if websocket.application_state != WebSocketState.DISCONNECTED:
                        await websocket.send_text(json.dumps({
                            "type": "stt",
                            "final": is_final,
                            "text": text
                        }))

    try:
        await asyncio.gather(forward_audio(), relay_transcripts())
    except WebSocketDisconnect:
        pass
    finally:
        if websocket.application_state != WebSocketState.DISCONNECTED:
            try:
                await websocket.close()
            except RuntimeError:
                pass

# -----test-----
@app.get("/tts")
def tts(
    text: str = Query(..., min_length=1, max_length=3000),
    voice_id: str = "Joanna",      # popular en-US neural voice
    engine: str = "neural",        # "neural" or "standard"
    format: str = "mp3",
    sample_rate: str = "22050",    # 22050 | 24000 (depends on voice/format)
):
    """
    Return an MP3 of the spoken text using Amazon Polly.
    If you pass SSML (<speak>...</speak>), it auto-detects and sets TextType=ssml.
    """
    region = os.getenv("AWS_REGION", "us-east-1")
    if not (os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY")):
        raise HTTPException(500, "AWS credentials not configured on server")

    polly = boto3.client("polly", region_name=region)

    kwargs = {
        "Text": text,
        "OutputFormat": format,
        "VoiceId": voice_id,
        "Engine": engine,
        "SampleRate": sample_rate,
    }
    if text.strip().startswith("<speak"):
        kwargs["TextType"] = "ssml"

    try:
        resp = polly.synthesize_speech(**kwargs)
    except Exception as e:
        # Common causes: unsupported engine for this voice, too-long text, bad SSML
        raise HTTPException(400, f"Polly error: {e}")

    audio = resp["AudioStream"].read()
    return Response(content=audio, media_type="audio/mpeg")


@app.post("/tts")
async def synthesize_tts(payload: dict):
    """
    Body JSON:
      {
        "text": "Okay Sarah — check-in sent.",
        "voice": "Olivia",                # any Neural-capable voice (Joanna, Matthew, Lupe, Arthur, …)
        "style": "conversational"         # or "news", "long-form" (Polly domains)
      }
    Returns: audio/mpeg stream (MP3)
    """
    text  = (payload.get("text") or "").strip()
    voice = (payload.get("voice") or "Olivia").strip()
    style = (payload.get("style") or "conversational").strip()

    if not text:
        return JSONResponse({"error": "Missing text"}, status_code=400)

    # If user already sent SSML <speak>…</speak>, pass it through.
    # Otherwise, wrap in Polly’s conversational domain for a more human tone.
    if "<speak" in text:
        ssml = text
    else:
        ssml = f'<speak><amazon:domain name="{escape(style)}">{escape(text)}</amazon:domain></speak>'

    # Prefer Neural; fall back to Standard only if really needed.
    try:
        resp = _polly.synthesize_speech(
            Text=ssml,
            TextType="ssml",
            VoiceId=voice,
            Engine="neural",
            OutputFormat="mp3",
            SampleRate="22050",
        )
    except _polly.exceptions.EngineNotSupportedException:
        # Voice doesn’t support Neural — try Standard
        resp = _polly.synthesize_speech(
            Text=ssml,
            TextType="ssml",
            VoiceId=voice,
            Engine="standard",
            OutputFormat="mp3",
            SampleRate="22050",
        )
    except _polly.exceptions.InvalidSsmlException:
        return JSONResponse({"error": "Invalid SSML"}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

    audio = io.BytesIO(resp["AudioStream"].read())
    audio.seek(0)
    return StreamingResponse(audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


class IntentIn(BaseModel):
    text: str
    user: Optional[str] = None  # e.g., "Sarah"

class IntentOut(BaseModel):
    intent: str                  # "create_checkin" | "unknown"
    question: Optional[str] = None   # normalized check-in question (if any)
    speak: str                   # what Sophia should say

def _intent_prompt(user_text: str) -> str:
    return f"""
You are Sophia, a helpful team assistant. Parse the manager's utterance into a JSON action.

Valid intents:
- "create_checkin": the manager wants to create/send a check-in to the team.
- "unknown": cannot map to a known action.

Rules:
- If "create_checkin", extract a single, clear question that the team should answer, in 1 sentence.
- Keep it practical and specific.
- Always return valid JSON with keys: intent, question (may be null), speak.

Examples:
User: "Sophia, add a check-in and ask what did they do today and any blockers."
JSON: {{"intent":"create_checkin","question":"Share what you accomplished today and any blockers.","speak":"Okay — I’ll ask the team about progress and blockers now."}}

User: "Hey Sophia can you remind me to book flights"
JSON: {{"intent":"unknown","question":null,"speak":"I didn’t catch a check-in request. Do you want me to ask the team something?"}}

Now parse this:
User: "{user_text}"
Return JSON only.
""".strip()

async def infer_intent(user_text: str) -> IntentOut:
    prompt = _intent_prompt(user_text)
    completion = await asyncio.to_thread(
        openai.chat.completions.create,
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    raw = completion.choices[0].message.content.strip()

    # Extract JSON safely
    parsed = None
    try:
        # find first { ... }
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            parsed = json.loads(raw[start:end+1])
    except Exception:
        parsed = None

    if not isinstance(parsed, dict):
        return IntentOut(intent="unknown", question=None, speak="Sorry — I didn’t catch that. Do you want me to ask the team something?")

    intent = parsed.get("intent") or "unknown"
    question = parsed.get("question")
    speak = parsed.get("speak") or ("Okay — creating the check-in." if intent == "create_checkin" else "I didn’t catch a check-in request. Do you want me to ask the team something?")
    return IntentOut(intent=intent, question=question, speak=speak)

@app.post("/sophia/intent")
async def parse_intent(body: IntentIn) -> IntentOut:
    if not body.text or not body.text.strip():
        raise HTTPException(400, "Missing text")
    return await infer_intent(body.text.strip())



class DraftMsg(BaseModel):
    role: str  # "user" | "assistant"
    content: str

class DraftState(BaseModel):
    title: str | None = None
    questions: list[str] = []

class DraftRequest(BaseModel):
    messages: list[DraftMsg]
    current: DraftState | None = None

class DraftResponse(BaseModel):
    reply: str
    title: str | None = None
    questions: list[str] = []

@app.post("/assistant/draft", response_model=DraftResponse)
async def assistant_draft(body: DraftRequest):
    """
    Takes chat messages + current draft, returns (assistant reply, possibly refined title/questions).
    """
    cur = body.current or DraftState()
    # If OpenAI key is set, use it for smarter shaping. Otherwise fall back to a heuristic.
    if openai.api_key:
        sys = (
            "You are Sophia, a helpful operations assistant that helps a manager craft a daily team check-in.\n"
            "Keep responses concise, friendly, and proactive. When the manager states intent, propose a clear title\n"
            "and 3-6 crisp follow-up questions. If they ask for changes, update the list. Return questions that are\n"
            "specific and action-oriented. Avoid long paragraphs. Do not add code blocks."
        )
        messages = [{"role": "system", "content": sys}]
        if cur.title or cur.questions:
            messages.append({
                "role": "system",
                "content": f"Current draft title: {cur.title or ''}\nCurrent questions:\n" +
                           "\n".join([f"- {q}" for q in cur.questions])
            })
        for m in body.messages:
            messages.append({"role": m.role, "content": m.content})

        # Small, cheap & fast model for this loop
        completion = await asyncio.to_thread(
            openai.chat.completions.create,
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.3,
        )
        reply = completion.choices[0].message.content.strip()

        # Very light extraction: look for lines that look like questions
        new_qs: list[str] = []
        for line in reply.splitlines():
            line = line.strip(" -•\t").strip()
            if not line:
                continue
            if line.endswith("?") and len(line) <= 180:
                new_qs.append(line)

        # Update title if the assistant mentions something like: Title: ...
        new_title = cur.title
        for line in reply.splitlines():
            if line.lower().startswith("title:"):
                t = line.split(":", 1)[1].strip()
                if t:
                    new_title = t
                    break

        # If we didn’t detect anything, keep existing
        if not new_qs:
            new_qs = cur.questions

        return DraftResponse(reply=reply, title=new_title, questions=new_qs)

    # ---- Heuristic fallback (no OpenAI key) ----
    user_text = body.messages[-1].content if body.messages else ""
    reply = (
        "Got it. I’ll help you shape this check-in. "
        "Here’s a tight set of follow-ups you can tweak:"
    )
    seed = [
        "What did you work on today?",
        "Any blockers or risks I should know about?",
        "What will you focus on next?",
    ]
    # keep any typed questions first, then merge unique defaults
    merged = list(dict.fromkeys([*(cur.questions or []), *seed]))
    title = cur.title or "Daily check-in"
    return DraftResponse(reply=reply, title=title, questions=merged)