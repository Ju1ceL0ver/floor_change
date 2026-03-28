import io
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

from app.pipeline import get_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    service = get_service()
    await run_in_threadpool(service.load)
    yield


app = FastAPI(
    title="Floor Change API",
    version="1.0.0",
    summary="Deterministic floor replacement with Mask2Former layout segmentation",
    lifespan=lifespan,
)


def _read_image(payload: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(payload)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image") from exc


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": get_service().describe()}


@app.post(
    "/generate",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
async def generate(
    images: list[UploadFile] = File(..., description="Exactly 2 images: [room, floor reference]"),
) -> Response:
    request_id = uuid.uuid4().hex[:8]
    LOGGER.info(
        "Request %s: received /generate with %s file(s): %s",
        request_id,
        len(images),
        [image.filename for image in images],
    )
    if len(images) != 2:
        raise HTTPException(status_code=400, detail="Exactly 2 files must be sent in the images field")

    LOGGER.info("Request %s: decoding uploaded images", request_id)
    room_image = _read_image(await images[0].read())
    floor_reference = _read_image(await images[1].read())
    LOGGER.info(
        "Request %s: images decoded room=%sx%s floor_ref=%sx%s",
        request_id,
        room_image.width,
        room_image.height,
        floor_reference.width,
        floor_reference.height,
    )
    service = get_service()
    try:
        image_bytes = await run_in_threadpool(
            service.generate,
            room_image,
            floor_reference,
            request_id,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    LOGGER.info("Request %s: sending PNG response", request_id)
    return Response(content=image_bytes, media_type="image/png")


@app.post(
    "/generate/hf",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
async def generate_hf(
    images: list[UploadFile] = File(..., description="Exactly 2 images: [room, floor reference]"),
) -> Response:
    request_id = uuid.uuid4().hex[:8]
    LOGGER.info(
        "Request %s: received /generate/hf with %s file(s): %s",
        request_id,
        len(images),
        [image.filename for image in images],
    )
    if len(images) != 2:
        raise HTTPException(status_code=400, detail="Exactly 2 files must be sent in the images field")

    LOGGER.info("Request %s: decoding uploaded images for HF route", request_id)
    room_image = _read_image(await images[0].read())
    floor_reference = _read_image(await images[1].read())
    service = get_service()

    try:
        image_bytes = await run_in_threadpool(
            service.generate_hf,
            room_image,
            floor_reference,
            request_id,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    LOGGER.info("Request %s: sending PNG response from HF route", request_id)
    return Response(content=image_bytes, media_type="image/png")
