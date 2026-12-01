from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Body, Depends, FastAPI, HTTPException, Request

from api.config import Settings
from api.schemas import (
    AlgorithmsResponse,
    ErrorResponse,
    HealthResponse,
    RootResponse,
    SegmentResponse,
)
from dobermann import (
    Document,
    Embedder,
    GraphSeg,
    Segmenter,
    SentenceTransformerEmbedder,
    TextTiling,
)


def build_segmenters(embedder: Embedder) -> dict[str, Segmenter]:
    """Build the available segmenters around one shared embedder."""
    return {
        "text_tiling": TextTiling.default(embedder=embedder),
        "graph_seg": GraphSeg.default(embedder=embedder),
    }


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Read the settings and load the model once, before the first request.

    Invalid settings or a model that fails to load stop the server at
    startup instead of failing the first request.
    """
    settings = Settings.from_env()
    embedder = SentenceTransformerEmbedder.default(device=settings.device)
    app.state.embedder = embedder
    app.state.segmenters = build_segmenters(embedder)
    yield


app = FastAPI(lifespan=lifespan)


def get_segmenters(request: Request) -> dict[str, Segmenter]:
    """Return the segmenters loaded at startup."""
    return request.app.state.segmenters


def get_embedder(request: Request) -> SentenceTransformerEmbedder:
    """Return the embedder loaded at startup."""
    return request.app.state.embedder


@app.get("/")
def root() -> RootResponse:
    return RootResponse(message="Dobermann API is running")


@app.get("/health")
def health(
    embedder: Annotated[SentenceTransformerEmbedder, Depends(get_embedder)],
) -> HealthResponse:
    return HealthResponse(status="ok", device=embedder.device)


@app.get("/algorithms")
def algorithms(
    segmenters: Annotated[dict[str, Segmenter], Depends(get_segmenters)],
) -> AlgorithmsResponse:
    return AlgorithmsResponse(algorithms=list(segmenters))


@app.post(
    "/segment",
    responses={400: {"model": ErrorResponse, "description": "Invalid request"}},
)
def segment(
    algorithm: str,
    text: Annotated[str, Body()],
    segmenters: Annotated[dict[str, Segmenter], Depends(get_segmenters)],
) -> SegmentResponse:
    if algorithm not in segmenters:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown algorithm: {algorithm}. "
                f"Available algorithms: {', '.join(segmenters)}"
            ),
        )

    document = Document.from_text(text)

    if not document.sentences:
        raise HTTPException(
            status_code=400,
            detail="Text contains no sentences",
        )

    result = segmenters[algorithm].segment(document.sentences)

    return SegmentResponse(segments=[" ".join(segment) for segment in result.segments])
