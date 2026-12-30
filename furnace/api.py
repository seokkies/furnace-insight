"""결과 표를 읽기 전용으로 내는 API와 화면. 조회와 검증은 store 가 하고 여기서는 주소와 오류 코드만 맞춘다.

    python -m furnace.api    # 화면은 http://127.0.0.1:8000, 주소 목록은 /docs
"""
import mimetypes
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from furnace import store

SCREEN = Path(__file__).resolve().parents[1] / "screen" / "dist"
mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("text/javascript", ".js")  # 윈도우 레지스트리가 .js 를 text/plain 으로 바꿔 두면 브라우저가 모듈을 거부한다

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


@app.get("/screen")
def get_screen():
    return store.screen()


@app.get("/", include_in_schema=False)
def get_index():
    if not (SCREEN / "index.html").is_file():
        raise FileNotFoundError("화면 묶음이 없다. screen 폴더에서 npm install 과 npm run build 를 실행해야 한다")
    return FileResponse(SCREEN / "index.html")


@app.get("/assets/{path:path}", include_in_schema=False)
async def get_asset(path: str, request: Request):
    # 폴더 밖 경로는 StaticFiles 가 404 로 막는다. 요청마다 열어 서버를 켠 뒤 빌드한 화면도 나간다
    return await StaticFiles(directory=SCREEN / "assets", check_dir=False).get_response(path, request.scope)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
