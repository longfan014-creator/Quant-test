"""Local HTTP interface. Keep analytical imports off the server startup path."""
import datetime as dt
import math
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import actions, journal, microstructure, queries

STATIC = Path(__file__).with_name("static")
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
scheduler = actions.Scheduler()


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str):
        return actions.redact(value)
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, dt.date):
        return value.isoformat()
    return value


@app.middleware("http")
async def local_only(request: Request, call_next):
    if request.method == "POST":
        origin = request.headers.get("origin")
        if origin and origin != f"http://{request.headers.get('host')}":
            return JSONResponse({"detail": "仅限本地页面操作"}, 403)
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return JSONResponse({"detail": "请提交 JSON"}, 415)
    try:
        response = await call_next(request)
    except queries.Busy:
        return JSONResponse({"detail": "采集正在使用数据库，请稍后刷新"}, 503)
    except Exception:
        # Never reflect arbitrary DB, process, or validation text into logs/responses.
        return JSONResponse({"detail": "请检查本地数据文件及格式"}, 500)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
    response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api/") else "no-cache"
    return response


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse({"detail": "请检查日期、单行复盘内容、评分或请求参数"}, 422)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/overview")
def overview():
    return JSONResponse(clean(queries.overview()))


@app.get("/api/crypto/chart")
def chart(symbol: Literal["BTCUSDT", "ETHUSDT", "SOLUSDT"] = "BTCUSDT",
          bars: int = Query(240, ge=1, le=2000)):
    return JSONResponse(clean(queries.crypto(symbol, bars)))


@app.get("/api/crypto/microstructure")
async def micro(symbol: Literal["BTCUSDT", "ETHUSDT", "SOLUSDT"] = "BTCUSDT"):
    try:
        return JSONResponse(clean(await microstructure.snapshot(symbol)))
    except Exception:
        # Never reflect upstream URLs, errors, or a corrupt cache into the desk.
        return JSONResponse(microstructure.response(symbol, {}))


@app.get("/api/etf/radar")
def radar():
    return JSONResponse(clean(queries.radar()))


@app.get("/api/sentiment/hithink")
def sentiment(days: int = Query(20, ge=1, le=365)):
    return JSONResponse(clean(queries.sentiment(days)))


@app.get("/api/journal")
def records():
    return JSONResponse(clean({"entries": journal.entries()}))


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    execution_note: str = Field(max_length=2000)
    discipline_score: int = Field(ge=1, le=5)
    summary: str = Field(max_length=2000)

    @field_validator("date")
    @classmethod
    def valid_date(cls, value):
        dt.date.fromisoformat(value)
        return value

    @field_validator("execution_note", "summary")
    @classmethod
    def single_line(cls, value):
        if ("<!--" in value or "-->" in value or actions.redact(value) != value
                or any(c in value for c in "\r\n\x00\v\f\x85\u2028\u2029")):
            raise ValueError
        return value.strip()


@app.post("/api/journal/review")
def review(data: Review):
    if not scheduler.writer.acquire(blocking=False):
        raise HTTPException(409, "正在执行写入任务，请稍后再试")
    try:
        journal.update(data.date, data.execution_note, data.discipline_score, data.summary)
    except FileNotFoundError:
        raise HTTPException(404, "没有对应日期的日报")
    except journal.Conflict as exc:
        raise HTTPException(409, str(exc))
    finally:
        scheduler.writer.release()
    return {"saved": True, "date": data.date}


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["daily_brief", "hithink_collect", "etf_settle_open"]


@app.post("/api/actions/run", status_code=202)
def run(data: Run):
    if not scheduler.start(data.action):
        raise HTTPException(409, "已有任务正在执行")
    return clean(scheduler.status())


@app.get("/api/actions/status")
def status():
    return clean(scheduler.status())


app.mount("/static", StaticFiles(directory=STATIC), name="static")
