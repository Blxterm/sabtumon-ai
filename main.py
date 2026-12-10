import os
from functools import lru_cache
from typing import Literal

import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
LORA_DIR = os.getenv("LORA_DIR", "lora_out")
API_KEY = os.getenv("API_KEY", "").strip()
MAX_HISTORY = int(os.getenv("MAX_HISTORY", "12"))
SYSTEM_PROMPT = (
    "أنت مساعد برمجة خبير، متخصص في C++ الحديثة C++17/20 وتعرف بقية لغات البرمجة. "
    "ساعد المستخدم في الكتابة والشرح وتصحيح الأخطاء وتحسين الأداء والتصميم. "
    "أجب مباشرة بكود كامل وقابل للتشغيل مع شرح مختصر، واكتب بالعربية إذا كتب المستخدم بالعربية."
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

@lru_cache(maxsize=1)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=DTYPE)
    if os.path.isdir(LORA_DIR):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, LORA_DIR)
    model.to(DEVICE).eval()
    return tokenizer, model

app = FastAPI(title="C++ AI Assistant API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["*"])

class Msg(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)

class Req(BaseModel):
    messages: list[Msg] = Field(min_length=1, max_length=30)
    max_new_tokens: int = Field(default=512, ge=32, le=1024)

    @field_validator("messages")
    @classmethod
    def must_have_user_message(cls, messages):
        if not any(m.role == "user" for m in messages):
            raise ValueError("يجب أن تحتوي الرسائل على رسالة مستخدم واحدة على الأقل")
        return messages

@app.get("/")
def health():
    return {"status": "ok", "device": DEVICE, "model": BASE,
            "model_loaded": load_model.cache_info().currsize > 0}

@app.post("/chat")
def chat(req: Req, x_api_key: str = Header(default="")):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="مفتاح API غير صحيح")
    try:
        tokenizer, model = load_model()
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [m.model_dump() for m in req.messages[-MAX_HISTORY:]]
        input_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            output = model.generate(input_ids, max_new_tokens=req.max_new_tokens,
                                    do_sample=True, temperature=0.4, top_p=0.9,
                                    pad_token_id=tokenizer.eos_token_id)
        reply = tokenizer.decode(output[0][input_ids.shape[1]:],
                                 skip_special_tokens=True).strip()
        return {"reply": reply or "لم أتمكن من توليد إجابة."}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"فشل تشغيل النموذج: {exc}") from exc
