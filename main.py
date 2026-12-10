import os

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from typing import Literal

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
APP_API_KEY = os.getenv("API_KEY", "").strip()
MAX_HISTORY = int(os.getenv("MAX_HISTORY", "12"))
SYSTEM_PROMPT = (
    "أنت مساعد برمجة خبير، متخصص في C++ الحديثة C++17/20 وتعرف بقية لغات البرمجة. "
    "ساعد المستخدم في الكتابة والشرح وتصحيح الأخطاء وتحسين الأداء والتصميم. "
    "أجب مباشرة بكود كامل وقابل للتشغيل مع شرح مختصر، واكتب بالعربية إذا كتب المستخدم بالعربية."
)

app = FastAPI(title="C++ AI Assistant API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["*"])

class Msg(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)

class Req(BaseModel):
    messages: list[Msg] = Field(min_length=1, max_length=30)
    max_new_tokens: int = Field(default=512, ge=32, le=2048)

    @field_validator("messages")
    @classmethod
    def must_have_user_message(cls, messages):
        if not any(m.role == "user" for m in messages):
            raise ValueError("يجب أن تحتوي الرسائل على رسالة مستخدم واحدة على الأقل")
        return messages

@app.get("/")
def health():
    return {"status": "ok", "provider": "deepseek", "model": DEEPSEEK_MODEL,
            "api_key_configured": bool(DEEPSEEK_API_KEY)}

@app.post("/chat")
async def chat(req: Req, x_api_key: str = Header(default="")):
    if APP_API_KEY and x_api_key != APP_API_KEY:
        raise HTTPException(status_code=401, detail="مفتاح التطبيق غير صحيح")
    if not DEEPSEEK_API_KEY:
        raise HTTPException(status_code=503, detail="لم يتم ضبط DEEPSEEK_API_KEY في Railway")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [m.model_dump() for m in req.messages[-MAX_HISTORY:]]
    payload = {"model": DEEPSEEK_MODEL, "messages": messages,
               "max_tokens": req.max_new_tokens, "temperature": 0.4, "stream": False}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=15.0)) as client:
            response = await client.post(DEEPSEEK_URL, headers={
                "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                "Content-Type": "application/json"}, json=payload)
        if response.status_code >= 400:
            detail = response.text[:1000]
            raise HTTPException(status_code=502, detail=f"DeepSeek API: {detail}")
        data = response.json()
        reply = data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        if not reply:
            raise HTTPException(status_code=502, detail="DeepSeek أعاد استجابة بلا نص")
        return {"reply": reply, "provider": "deepseek", "model": DEEPSEEK_MODEL}
    except HTTPException:
        raise
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="انتهت مهلة الاتصال بـ DeepSeek") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"تعذر الاتصال بـ DeepSeek: {exc}") from exc
