import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse

from .ai_analyst import router as analyst_router
from .deployment import configure_cors
from .knowledge import router as knowledge_router
from .upload import router as upload_router
from .sales_storage import purge_expired_datasets


async def _purge_sales_sessions() -> None:
    while True:
        await asyncio.sleep(60)
        try:
            await asyncio.to_thread(purge_expired_datasets)
        except Exception as error:
            logging.getLogger(__name__).warning("Sales dataset cleanup failed (%s)", type(error).__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(_purge_sales_sessions())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


app = FastAPI(title="InsightHub AI", lifespan=lifespan)
# FastAPI app = new FastAPI(title: "InsightHub AI");
app.include_router(upload_router)
app.include_router(analyst_router)
app.include_router(knowledge_router)

configure_cors(app)


@app.middleware("http")
async def prevent_sales_caching(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.rstrip("/") in {"/upload", "/sales/analytics", "/sales/dataset", "/ai/ask"}:
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
