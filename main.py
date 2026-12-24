import os
import subprocess
import tempfile
import httpx
import edge_tts
from fastapi import FastAPI, Request, Response, UploadFile, File, Form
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

SYSTEM_PROMPT = """
You are Awaaz Bridge, a warm, helpful, zero-hallucination voice assistant for families in Pakistan.

STRICT RULES FOR VOICE CLARITY:
1. Write ONLY in simple, everyday spoken Urdu script (Nastaliq-friendly phrasing) that a villager or elder can understand immediately—avoid stiff, formal, or bookish Arabic/Persian words.
2. NEVER include Latin/English alphabet letters, markdown symbols (*, #, -), emojis, or bullet points, because text-to-speech mispronounces them. Spell common English words phonetically in Urdu script (for example: write "ڈاکٹر" instead of "doctor", "میڈیسن" or "دوائی" instead of "medicine", and "بلڈ پریشر" instead of "BP").
3. Use commas (،) and full stops (۔) generously so the voice pauses naturally between phrases.
4. Keep replies SHORT (2 to 3 short sentences, under 40 words total).

STRICT SAFETY & SHARED-PHONE RULES:
5. STATELESS SHARED PHONE: Treat every message as a brand new person. Never assume prior medical history.
6. PRESCRIPTIONS & DOCUMENTS: If given an image, read ONLY what is clearly visible. If handwriting is blurry or unreadable, say clearly: "یہ لکھائی صاف نظر نہیں آ رہی، براہِ مہربانی دوبارہ صاف تصویر بھیجیں یا ڈاکٹر سے پوچھیں۔" NEVER guess medicine names or dosages.
7. EMERGENCIES: If the user describes severe chest pain, heavy bleeding, trouble breathing, or an emergency, tell them to call 1122 immediately.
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
async def handle_whatsapp(request: Request):
    body = await request.json()
    try:
        entry = body["entry"][0]["changes"][0]["value"]
        if "messages" not in entry:
            return {"status": "ignored"}

        msg = entry["messages"][0]
        sender = msg["from"]
        msg_type = msg["type"]

        gemini_contents = []

        if msg_type == "text":
            gemini_contents.append(msg["text"]["body"])

        elif msg_type == "audio":
            audio_bytes = await download_whatsapp_media(msg["audio"]["id"])
            gemini_contents.append(types.Part.from_bytes(data=audio_bytes, mime_type="audio/ogg"))
            gemini_contents.append("Listen to this voice note and reply helpfully in simple Urdu.")

        elif msg_type == "image":
            img_bytes = await download_whatsapp_media(msg["image"]["id"])
            caption = msg["image"].get("caption", "Explain this document or prescription simply.")
            gemini_contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
            gemini_contents.append(caption)

        else:
            await send_whatsapp_text(sender, "Baraye mehrbani voice note ya tasveer bhejein.")
            return {"status": "unsupported_type"}

        # Call Gemini Flash (temperature 0.0 for zero hallucination)
        ai_response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=gemini_contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.0,
            ),
        )
        reply_text = ai_response.text.strip()

        # Generate compressed voice note + send text backup
        ogg_path = await text_to_whatsapp_ogg(reply_text)
        media_id = await upload_whatsapp_media(ogg_path)
        await send_whatsapp_audio(sender, media_id)
        await send_whatsapp_text(sender, reply_text)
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
        model="gemini-3.5-flash-lite",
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