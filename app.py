# app.py — Groq tabanlı düzeltici + sohbet API (Swagger'da Authorize garantili)
import os, json, hmac
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel, Field, ValidationError
from fastapi.openapi.utils import get_openapi  # 👈 Swagger şemasını özelleştirmek için

# ── Config ──────────────────────────────────────────────────────────────
# .env dosyasını app.py ile aynı klasörden yükle
load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

ENV = os.getenv("ENV", "dev")
API_SECRET = (os.getenv("API_SECRET") or "dev-secret").strip()
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*")
PORT = int(os.getenv("PORT", "8080"))

GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "mixtral-8x7b-32768").strip()

# ── FastAPI ─────────────────────────────────────────────────────────────
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
app = FastAPI(title="ingilizce-ai (Groq)", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if ALLOWED_ORIGINS == "*" else [ALLOWED_ORIGINS],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Swagger şemasına güvenlik şemasını ELLE ekle (Authorize butonu garanti) ──
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title=app.title,
        version="1.0.0",
        description="ingilizce-ai API (Groq tabanlı)",
        routes=app.routes,
    )
    openapi_schema.setdefault("components", {}).setdefault("securitySchemes", {})["ApiKeyAuth"] = {
        "type": "apiKey",
        "in": "header",
        "name": "X-API-Key",
    }
    # Global security ekliyoruz ki docs’ta her zaman kalkan/Authorize görünsün
    openapi_schema["security"] = [{"ApiKeyAuth": []}]
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

# ── API Key doğrulama yardımcıları ───────────────────────────────────────
def _assert_key(x_api_key: Optional[str]) -> None:
    expected = API_SECRET
    incoming = (x_api_key or "").strip()
    if not expected:
        raise HTTPException(status_code=500, detail="Server API secret missing")
    if not incoming:
        raise HTTPException(status_code=401, detail="Missing X-API-Key header")
    # Zaman sabitli kıyaslama
    if not hmac.compare_digest(incoming, expected):
        print(f"[AUTH] Invalid key: received_len={len(incoming)} expected_len={len(expected)}")
        raise HTTPException(status_code=401, detail="Unauthorized")

# ── Schemas (Correct) ───────────────────────────────────────────────────
class CorrectIn(BaseModel):
    text: str = Field(..., min_length=1, description="Düzeltilecek cümle")
    target_words: Optional[list[str]] = Field(
        default=None,
        description="(Opsiyonel) Şu kelimeleri doğal biçimde cümleye dahil etmeye çalış"
    )

class CorrectOut(BaseModel):
    corrected: str
    explanation: str

# ── Schemas (Conversation) ──────────────────────────────────────────────
class ChatRequest(BaseModel):
    text: str = Field(..., description="Kullanıcının yazdığı cümle")
    target_words: Optional[list[str]] = Field(
        default=None,
        description="(Opsiyonel) Cevapta doğalca kullanılmasını istediğin kelimeler"
    )

class ChatOut(BaseModel):
    input: str
    reply: str
    corrected: str
    explanation: str

# ── System Prompt (Correct) ─────────────────────────────────────────────
SYS = (
    "You are an English grammar corrector. "
    "Always return STRICT JSON with exactly two keys: "
    "`corrected` (string) and `explanation` (string). "
    "No markdown, no extra text, no extra keys. JSON ONLY."
)

# ── Yardımcılar: Groq çağrıları ─────────────────────────────────────────
async def _call_groq(user_content: str) -> dict:
    """Katı JSON zorlamadan genel çağrı (correct için)."""
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY missing")
    messages = [
        {"role": "system", "content": SYS},
        {"role": "user", "content": user_content},
    ]
    body = {"model": GROQ_MODEL, "messages": messages, "temperature": 0.2}
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    url = "https://api.groq.com/openai/v1/chat/completions"

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(url, headers=headers, json=body)
        resp.raise_for_status()
        data = resp.json()
    return data

async def _call_groq_json(system_prompt: str, user_prompt: str, temperature: float = 0.3) -> dict:
    """Sıkı JSON dayatmalı çağrı (conversation için)."""
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY missing")
    body = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    url = "https://api.groq.com/openai/v1/chat/completions"
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(url, headers=headers, json=body)
        resp.raise_for_status()
        return resp.json()

# ── Health/Debug ────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"ok": True, "env": ENV, "model": GROQ_MODEL, "api_key_set": bool(GROQ_API_KEY)}

@app.get("/whoami")
def whoami(x_api_key: Optional[str] = Security(api_key_header)):
    return {
        "received_header": bool(x_api_key),
        "match_with_env": ((x_api_key or "").strip() == API_SECRET),
        "env_secret_len": len(API_SECRET) if API_SECRET else 0,
    }

@app.get("/routes")
def routes():
    return sorted([getattr(r, "path", str(r)) for r in app.router.routes])

@app.get("/protected")
def protected(x_api_key: Optional[str] = Security(api_key_header)):
    _assert_key(x_api_key)
    return {"ok": True, "msg": "authorized"}

# ── Ana Uç: /correct ────────────────────────────────────────────────────
@app.post("/correct", response_model=CorrectOut)
async def correct(payload: CorrectIn, x_api_key: Optional[str] = Security(api_key_header)):
    _assert_key(x_api_key)

    # Kullanıcı içeriğini oluştur
    user_content = payload.text
    if payload.target_words:
        user_content += f"\nTry to naturally include these words: {', '.join(payload.target_words)}."

    # 1. deneme
    try:
        data = await _call_groq(user_content)
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        out = CorrectOut(**parsed)
        return out
    except json.JSONDecodeError:
        # 2. deneme: daha katı talimat
        harder = SYS + " Return ONLY a JSON object. No code fences. No explanations."
        user_content_retry = user_content  # aynı içerik
        try:
            messages = [
                {"role": "system", "content": harder},
                {"role": "user", "content": user_content_retry},
            ]
            body = {"model": GROQ_MODEL, "messages": messages, "temperature": 0.0}
            headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
            url = "https://api.groq.com/openai/v1/chat/completions"
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                data2 = resp.json()
            content2 = data2["choices"][0]["message"]["content"]
            parsed2 = json.loads(content2)
            out2 = CorrectOut(**parsed2)
            return out2
        except Exception:
            raise HTTPException(status_code=502, detail=f"Model JSON üretmedi: {data}")
    except ValidationError as ve:
        raise HTTPException(status_code=502, detail=f"Şema hatası: {ve.errors()}")
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Groq çağrısı hatası: {e}")

# ── Ana Uç: /conversation ───────────────────────────────────────────────
@app.post("/conversation", response_model=ChatOut)
async def conversation(req: ChatRequest, x_api_key: Optional[str] = Security(api_key_header)):
    _assert_key(x_api_key)

    # 1) Sistem talimatı: katı JSON
    SYS_CONV = (
        "You are an English teacher and conversation partner. "
        "Always reply in STRICT JSON with exactly these keys: "
        "`reply` (natural English response that tries to use target words), "
        "`corrected` (the corrected version of the student's sentence, or repeat if already correct), "
        "`explanation` (short Turkish explanation of the correction). "
        "No markdown, no extra text, no code fences, JSON ONLY."
    )

    # 2) Kullanıcı prompt’u
    user = f"Kullanıcı cümlesi: {req.text}"
    if req.target_words:
        user += f"\nHedef kelimeler: {', '.join(req.target_words)}"

    # 3) İlk deneme
    try:
        data = await _call_groq_json(SYS_CONV, user, temperature=0.3)
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return ChatOut(input=req.text, **parsed)
    except json.JSONDecodeError:
        # 4) İkinci, daha katı deneme
        harder = SYS_CONV + " Return ONLY a single JSON object. No explanations outside JSON. No code fences."
        try:
            data2 = await _call_groq_json(harder, user, temperature=0.0)
            content2 = data2["choices"][0]["message"]["content"]
            parsed2 = json.loads(content2)
            return ChatOut(input=req.text, **parsed2)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Model JSON üretmedi: {str(e)}")
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Groq çağrısı hatası: {e}")
