from fastapi import FastAPI

from .upload import router as upload_router

app = FastAPI(title="InsightHub AI")
app.include_router(upload_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
