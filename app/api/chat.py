import os
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

router = APIRouter()


class ChatRequest(BaseModel):
    input: str = Field(min_length=1, examples=["Hello!"])


@lru_cache
def get_chat_model() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured")
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite",
        api_key=api_key,
    )


@router.post("/chat")
async def chat_endpoint(request: ChatRequest) -> dict[str, str]:
    response = await get_chat_model().ainvoke(request.input)
    return {"response": response.text}
