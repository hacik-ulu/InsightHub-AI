from fastapi import FastAPI

app = FastAPI(title="InsightHub AI")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
