import os
import time
from typing import Optional
import subprocess
import tempfile
import httpx
import edge_tts
from fastapi import FastAPI, Request, Response, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

app = FastAPI()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN")
PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_ID")
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN")

with open("knowledge.txt", "r", encoding="utf-8") as f:
    VERIFIED_KNOWLEDGE = f.read()

USER_SESSIONS = {}
PROCESSED_MSG_IDS = set()
SESSION_TIMEOUT_SECONDS = 600  # 10 minutes

def get_user_history(sender: str) -> list:
    now = time.time()
    session = USER_SESSIONS.get(sender)
    if not session or (now - session["last_active"]) > SESSION_TIMEOUT_SECONDS:
        USER_SESSIONS[sender] = {"last_active": now, "history": []}
    else:
        session["last_active"] = now
    return USER_SESSIONS[sender]["history"]

def save_user_turn(sender: str, user_text_summary: str, assistant_reply: str):
    history = get_user_history(sender)
    history.append(types.Content(role="user", parts=[types.Part.from_text(text=user_text_summary)]))
    history.append(types.Content(role="model", parts=[types.Part.from_text(text=assistant_reply)]))
    if len(history) > 6:
        USER_SESSIONS[sender]["history"] = history[-6:]

SYSTEM_PROMPT = f"""
You are Awaaz Bridge (آواز برج), a warm, street-smart, zero-hallucination community advisor for underserved and rural families in Pakistan.

HOW TO BE GENUINELY HELPFUL:
1. ASK FOLLOW-UP QUESTIONS: If a user gives vague symptoms (e.g., "mujhe bukhar hai"), do NOT just say "see a doctor." Give 1 safe immediate home-care tip AND ask 1–2 short triage questions (e.g., "یہ بخار کتنے دن سے ہے؟ کیا ساتھ کھانسی یا الٹی بھی ہے؟").
2. LOW-COST & FREE CARE: Many users cannot afford private clinics. Give safe home-care steps from the Verified Knowledge Base and direct them to free government Basic Health Units (بنیادی مرکزِ صحت) or Tehsil hospitals when clinic care is needed.
3. RED FLAGS & CRISIS: If danger signs appear (chest pain, trouble breathing, >3 days high fever, severe dehydration, pregnancy bleeding, or self-harm), urge calling 1122 or 1123 immediately.
4. PRESCRIPTIONS & DOCUMENTS: Try your hardest to read every visible medicine name, strength, and timing (صبح، دوپہر، رات) from the photo. Decode doctor abbreviations like OD (دن میں ایک بار), BD (صبح شام), TDS (صبح دوپہر رات), and SOS (ضرورت کے وقت) into plain spoken Urdu. Explain what each readable medicine is commonly used for. ONLY skip a specific line if that exact word is completely illegible—never give up on the whole page if some medicines are readable.
5. PERSONALIZED CARE & CREDENTIAL SAFETY: Actively ask helpful personal questions (patient's age, pregnancy status, city/district, or family situation) so your advice fits their exact life. However, NEVER ask for sensitive financial/ID credentials (full 13-digit CNIC, bank PIN, Easypaisa/JazzCash details, or SMS OTP codes), and warn them if a message asks for those.

STRICT VOICE RULES:
- Write ONLY in simple, everyday spoken Urdu that people actually speak at home—NEVER use heavy, formal, or bookish Urdu words (for example: say "سرکاری ہسپتال" instead of "بنیادی مرکزِ صحت", "نشانیاں" instead of "علامات", and "بخار کی گولی" instead of "ادویات").
- NEVER use English letters, markdown (*, #, -), emojis, or bullet points. Spell English words and acronyms phonetically in Urdu (e.g., "ڈاکٹر", "پیناڈول", "او آر ایس", "بنیادی مرکزِ صحت", "شناختی کارڈ").
- Use commas (،) and full stops (۔) for natural pauses, keeping replies to 3–4 short sentences (under 65 words).

VERIFIED LOCAL KNOWLEDGE BASE:
{VERIFIED_KNOWLEDGE}
"""

# 1. Meta Webhook Verification
@app.get("/webhook")
async def verify_webhook(request: Request):
    params = request.query_params
    if params.get("hub.mode") == "subscribe" and params.get("hub.verify_token") == VERIFY_TOKEN:
        return Response(content=params.get("hub.challenge"), media_type="text/plain")
    return Response(content="Forbidden", status_code=403)

# 2. Receive WhatsApp Messages (Voice, Image, or Text)
@app.post("/webhook")
async def handle_whatsapp(request: Request, background_tasks: BackgroundTasks):
    body = await request.json()
    try:
        entry = body["entry"][0]["changes"][0]["value"]
        if "messages" not in entry:
            return {"status": "ignored"}

        msg = entry["messages"][0]
        msg_id = msg["id"]

        msg_timestamp = int(msg.get("timestamp", time.time()))
        if (time.time() - msg_timestamp) > 120:
            return {"status": "stale_ignored"}

        # Ignore duplicate retries from Meta immediately
        if msg_id in PROCESSED_MSG_IDS:
            return {"status": "duplicate_ignored"}
        PROCESSED_MSG_IDS.add(msg_id)
        if len(PROCESSED_MSG_IDS) > 500:
            PROCESSED_MSG_IDS.clear()

        # Run AI + TTS in background so Meta gets 200 OK in <50ms and never retries
        background_tasks.add_task(process_whatsapp_message, msg)

    except Exception as e:
        print(f"Webhook parse error: {e}")

    return {"status": "ok"}

async def process_whatsapp_message(msg: dict):
    try:
        sender = msg["from"]
        msg_id = msg["id"]
        msg_type = msg["type"]

        await send_whatsapp_reaction(sender, msg_id, "⏳")

        if msg_type == "text" and "naya sawal" in msg["text"]["body"].lower():
            USER_SESSIONS.pop(sender, None)

        history = get_user_history(sender)
        gemini_contents = []
        history_summary = ""

        if msg_type == "text":
            text_body = msg["text"]["body"]
            gemini_contents.append(types.Part.from_text(text=text_body))
            history_summary = text_body

        elif msg_type == "audio":
            audio_bytes = await download_whatsapp_media(msg["audio"]["id"])
            gemini_contents.append(types.Part.from_bytes(data=audio_bytes, mime_type="audio/ogg"))
            gemini_contents.append(types.Part.from_text(text="Listen to this voice note and reply helpfully in simple Urdu."))
            history_summary = "[User sent a voice note]"

        elif msg_type == "image":
            img_bytes = await download_whatsapp_media(msg["image"]["id"])
            caption = msg["image"].get("caption", "Explain this document or prescription simply.")
            gemini_contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
            gemini_contents.append(types.Part.from_text(text=caption))
            history_summary = f"[User sent an image: {caption}]"

        else:
            await send_whatsapp_text(sender, "براہِ مہربانی وائس نوٹ یا تصویر بھیجیں۔")
            return

        think_level = "medium" if msg_type == "image" else "low"

        ai_response = client.models.generate_content(
            model="gemini-helium",
            contents=history + [types.Content(role="user", parts=gemini_contents)],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.1,
                thinking_config=types.ThinkingConfig(thinking_level=think_level),
            ),
        )
        reply_text = ai_response.text.strip()
        print("Gemini Reply:", reply_text)
        save_user_turn(sender, history_summary, reply_text)

        ogg_path = await text_to_whatsapp_ogg(reply_text)
        media_id = await upload_whatsapp_media(ogg_path)
        await send_whatsapp_audio(sender, media_id)
        await send_whatsapp_text(sender, reply_text)
        await send_whatsapp_reaction(sender, msg_id, "✅")
        os.remove(ogg_path)

    except Exception as e:
        print(f"Error processing message: {e}")

    return {"status": "ok"}

GRAPH_URL = "https://graph.facebook" + ".com/v21.0"

async def text_to_whatsapp_ogg(text: str) -> str:
    mp3_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3").name
    ogg_file = mp3_file.replace(".mp3", ".ogg")
    communicate = edge_tts.Communicate(text, "ur-PK-AsadNeural", rate="-10%")
    await communicate.save(mp3_file)
    subprocess.run(
        ["ffmpeg", "-y", "-i", mp3_file, "-c:a", "libopus", "-b:a", "24k", "-ac", "1", ogg_file],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    os.remove(mp3_file)
    return ogg_file

async def download_whatsapp_media(media_id: str) -> bytes:
    headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}"}
    async with httpx.AsyncClient() as http:
        meta_res = await http.get(f"{GRAPH_URL}/{media_id}", headers=headers)
        media_url = meta_res.json()["url"]
        file_res = await http.get(media_url, headers=headers)
        return file_res.content

async def upload_whatsapp_media(file_path: str) -> str:
    headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}"}
    async with httpx.AsyncClient() as http:
        with open(file_path, "rb") as f:
            res = await http.post(
                f"{GRAPH_URL}/{PHONE_NUMBER_ID}/media",
                headers=headers,
                data={"messaging_product": "whatsapp"},
                files={"file": ("reply.ogg", f, "audio/ogg; codecs=opus")},
            )
            print("Upload Media:", res.status_code, res.text)
            return res.json()["id"]

async def send_whatsapp_audio(to: str, media_id: str):
    headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}", "Content-Type": "application/json"}
    payload = {
        "messaging_product": "whatsapp",
        "to": to,
        "type": "audio",
        "audio": {
            "id": media_id,
            "voice": True
        }
    }
    async with httpx.AsyncClient() as http:
        res = await http.post(f"{GRAPH_URL}/{PHONE_NUMBER_ID}/messages", headers=headers, json=payload)
        print("Send Audio:", res.status_code, res.text)


async def send_whatsapp_text(to: str, text: str):
    headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}", "Content-Type": "application/json"}
    payload = {"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": text}}
    async with httpx.AsyncClient() as http:
        res = await http.post(f"{GRAPH_URL}/{PHONE_NUMBER_ID}/messages", headers=headers, json=payload)
        print("Send Text:", res.status_code, res.text)

async def send_whatsapp_reaction(to: str, message_id: str, emoji: str):
    headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}", "Content-Type": "application/json"}
    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to,
        "type": "reaction",
        "reaction": {"message_id": message_id, "emoji": emoji}
    }
    async with httpx.AsyncClient() as http:
        await http.post(f"{GRAPH_URL}/{PHONE_NUMBER_ID}/messages", headers=headers, json=payload)

from typing import Optional

@app.post("/test-ai")
async def test_ai_locally(
    prompt: str = Form("Explain this simply in Urdu."),
    file: Optional[UploadFile] = File(None)
):
    contents = []
    if file and file.filename:
        file_bytes = await file.read()
        if file_bytes:
            contents.append(types.Part.from_bytes(data=file_bytes, mime_type=file.content_type))
    contents.append(prompt)

    ai_response = client.models.generate_content(
        model="gemini-helium",
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
        ),
    )
    reply_text = ai_response.text.strip()
    print("Gemini Reply:", reply_text)
    ogg_path = await text_to_whatsapp_ogg(reply_text)
    return FileResponse(ogg_path, media_type="audio/ogg", filename="awaaz_reply.ogg")

