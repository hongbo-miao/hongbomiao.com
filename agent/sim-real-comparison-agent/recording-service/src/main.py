"""
HTTP service that builds Rerun recordings on demand and serves them to the Rerun viewer.

GET /open?real=...&sim=...&experiment=...&signals=a,b   build or reuse, then redirect to the viewer
GET /api/recordings?...                                  the same, answered with JSON links
GET /recordings/<key>.rrd                                the recording, for the viewer
"""

import re
from collections.abc import Iterator

import recordings
import store
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import (
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route

KEY_PATTERN = re.compile(r"^[0-9a-f]{32}$")
CHUNK_BYTES = 1 << 20
# The viewer is served from another origin, so it needs CORS to fetch a recording
CORS_HEADERS = {"Access-Control-Allow-Origin": "*"}


def recording_for(request: Request) -> tuple[dict[str, str], str]:
    parameters = request.query_params
    try:
        episodes = recordings.resolve_episodes(
            parameters.get("real", ""),
            parameters.get("sim", ""),
            parameters.get("experiment", ""),
        )
        signals = [s for s in parameters.get("signals", "").split(",") if s]
        return episodes, recordings.ensure_recording(episodes, signals or None)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


def open_recording(request: Request) -> Response:
    _, key = recording_for(request)
    return RedirectResponse(recordings.viewer_url(key), status_code=303)


def describe_recording(request: Request) -> Response:
    episodes, key = recording_for(request)
    return JSONResponse(
        {
            "key": key,
            "episodes": episodes,
            "recording_url": recordings.recording_url(key),
            "viewer_url": recordings.viewer_url(key),
        },
    )


def recording_file(request: Request) -> Response:
    key = request.path_params["key"]
    if not KEY_PATTERN.match(key):
        raise HTTPException(status_code=404, detail="Unknown recording")
    filesystem, _ = store.filesystem()
    try:
        source = filesystem.open_input_stream(recordings.recording_path(key))
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Unknown recording") from error

    def chunks() -> Iterator[bytes]:
        with source:
            while chunk := source.read(CHUNK_BYTES):
                yield chunk

    return StreamingResponse(
        chunks(),
        media_type="application/octet-stream",
        headers=CORS_HEADERS,
    )


def health(_: Request) -> Response:
    return PlainTextResponse("ok")


app = Starlette(
    routes=[
        Route("/open", open_recording),
        Route("/api/recordings", describe_recording),
        Route("/recordings/{key}.rrd", recording_file),
        Route("/healthz", health),
    ],
)
