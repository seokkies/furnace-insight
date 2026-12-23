"""결과 표를 읽기 전용으로 내는 API. 조회와 검증은 store 가 하고 여기서는 주소와 오류 코드만 맞춘다.

    python -m furnace.api    # http://127.0.0.1:8000, 주소 목록은 /docs
"""
from typing import Annotated

import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse

from furnace import store

app = FastAPI(title="furnace-insight")


def _fail(status):
    return lambda request, error: JSONResponse({"detail": str(error)}, status)


app.add_exception_handler(store.BadQuery, _fail(422))
app.add_exception_handler(store.NotFound, _fail(404))
app.add_exception_handler(FileNotFoundError, _fail(503))


@app.get("/events")
def get_events(
    start: str | None = None,
    end: str | None = None,
    channel: str | None = None,
    flag: str | None = None,
    kind: str | None = None,
    limit: int = 100,
):
    return store.events(start, end, channel, flag, kind, limit)


@app.get("/samples/{sample_id}")
def get_sample(sample_id: str, reveal: bool = False):
    return store.sample(sample_id, reveal)


@app.get("/comparisons")
def get_comparison(sample_id: str, reveal: bool = False):
    return store.comparison(sample_id, reveal)


@app.get("/neighbors")
def get_neighbors(sample_id: str, window: int = 24, exclude_extreme: bool = True, reveal: bool = False):
    return store.neighbors(sample_id, window, exclude_extreme, reveal)


@app.get("/evidence")
def get_evidence(start: str, end: str, channel: Annotated[list[str] | None, Query()] = None):
    return store.evidence(start, end, channel)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
