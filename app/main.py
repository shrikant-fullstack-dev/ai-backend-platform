from dotenv import load_dotenv
from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.api.rag import router as rag_router

load_dotenv()
app = FastAPI(title="AI Backend Platform")
app.include_router(chat_router)
app.include_router(health_router)
app.include_router(rag_router)


@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "AI Backend Platform API is running"}
