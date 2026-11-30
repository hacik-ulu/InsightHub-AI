from fastapi import FastAPI

from .ai_analyst import router as analyst_router
from .deployment import configure_cors
from .upload import router as upload_router

app = FastAPI(title="InsightHub AI")
app.include_router(upload_router)
app.include_router(analyst_router)

configure_cors(app)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
