from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from .ai_analyst import router as analyst_router
from .deployment import configure_cors
from .knowledge import router as knowledge_router
from .upload import router as upload_router

app = FastAPI(title="InsightHub AI")
# FastAPI app = new FastAPI(title: "InsightHub AI");
app.include_router(upload_router)
app.include_router(analyst_router)
app.include_router(knowledge_router)

configure_cors(app)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
