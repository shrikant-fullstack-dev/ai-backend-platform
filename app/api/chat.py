import json
import logging
import os
from collections.abc import AsyncIterator
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

router = APIRouter()
logger = logging.getLogger(__name__)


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


@router.post("/api/v1/chat/stream")
async def stream_chat(request: ChatRequest) -> StreamingResponse:
    try:
        model = get_chat_model()
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not initialize chat provider")
        raise HTTPException(status_code=503, detail="Chat provider is unavailable") from exc

    async def provider_events() -> AsyncIterator[str]:
        async for chunk in model.astream(request.input):
            if text := chunk.text:
                yield f"data: {json.dumps({'response': text})}\n\n"

    events = provider_events()
    try:
        # Prepare the first visible event before StreamingResponse commits HTTP 200.
        first_event = await anext(events, None)
    except Exception as exc:
        logger.exception("Chat provider failed before streaming started")
        raise HTTPException(
            status_code=502,
            detail="Chat provider failed before streaming started",
        ) from exc

    async def response_events() -> AsyncIterator[str]:
        if first_event is None:
            return
        yield first_event
        try:
            async for event in events:
                yield event
        except Exception:
            logger.exception("Chat provider failed during streaming")
            yield (
                "event: error\n"
                f"data: {json.dumps({'error': 'Chat provider failed while streaming'})}\n\n"
            )

    return StreamingResponse(
        response_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
