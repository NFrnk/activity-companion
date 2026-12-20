"""Local card scanner: the browser captures webcam photos, the server recognises the card
and stores what you confirm in the review.

Run with `nix run .#scan` and open http://localhost:8000 in a browser on the same machine
(browsers allow camera access on localhost only, or over HTTPS).
"""

import os
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from pipeline.scanner import storage
from pipeline.scanner.recognize import MODES_BY_ROW, CardNotFoundError, recognize

HERE = Path(__file__).parent
MAX_PHOTO_BYTES = 20 * 1024 * 1024


class Confirmation(BaseModel):
    number: int | None
    points: int = Field(ge=3, le=5)
    texts: list[str]


def create_app(scans_dir: Path) -> FastAPI:
    app = FastAPI(title="Activity Kartenscanner")
    templates = Jinja2Templates(directory=HERE / "templates")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "scanner.html",
            {"confirmed": len(storage.load_cards(scans_dir)), "modes": MODES_BY_ROW},
        )

    @app.post("/scans")
    def create_scan(
        photo: Annotated[UploadFile, File()],
        scan: Annotated[int | None, Form()] = None,  # set for a retake
    ) -> dict:
        data = photo.file.read(MAX_PHOTO_BYTES + 1)
        if len(data) > MAX_PHOTO_BYTES:
            raise HTTPException(413, "photo too large")
        scan_id = scan or storage.next_scan_id(scans_dir)
        try:
            storage.save_photo(scans_dir, scan_id, data)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        try:
            card = recognize(image)
        except CardNotFoundError as e:
            return {"scan": scan_id, "error": str(e)}
        cv2.imwrite(str(storage.scan_path(scans_dir, scan_id, ".card.jpg")), card.card_image)
        result = {
            "scan": scan_id,
            "number": card.number,
            "terms": [t.__dict__ for t in card.terms],
        }
        storage.save_json(scans_dir, scan_id, ".ocr.json", result)
        return result | {"duplicates": _duplicates(card.number, scan_id)}

    @app.get("/scans/{scan}/card.jpg")
    def card_image(scan: int) -> FileResponse:
        path = storage.scan_path(scans_dir, scan, ".card.jpg")
        if not path.exists():
            raise HTTPException(404)
        return FileResponse(path, headers={"Cache-Control": "no-store"})

    @app.get("/scans/{scan}/duplicates")
    def duplicates(scan: int, number: int) -> list[int]:
        return _duplicates(number, scan)

    @app.put("/scans/{scan}")
    def confirm_scan(scan: int, confirmation: Confirmation) -> dict:
        ocr = storage.load_json(scans_dir, scan, ".ocr.json")
        if ocr is None:
            raise HTTPException(404, "scan not recognised")
        if len(confirmation.texts) != len(MODES_BY_ROW):
            raise HTTPException(422, "expected six terms")
        terms = [
            storage.CardTerm(
                row=row,
                mode=MODES_BY_ROW[row],
                text=text.strip(),
                ocr_text=recognised["text"],
                ocr_confidence=recognised["confidence"],
            )
            for row, (text, recognised) in enumerate(
                zip(confirmation.texts, ocr["terms"], strict=True)
            )
        ]
        record = storage.CardRecord(
            scan=scan, number=confirmation.number, points=confirmation.points, terms=terms
        )
        storage.save_json(scans_dir, scan, ".json", record)
        return {"confirmed": len(storage.load_cards(scans_dir))}

    @app.delete("/scans/{scan}")
    def discard_scan(scan: int) -> dict:
        storage.discard_scan(scans_dir, scan)
        return {"confirmed": len(storage.load_cards(scans_dir))}

    def _duplicates(number: int | None, scan: int) -> list[int]:
        return [] if number is None else storage.scans_with_number(scans_dir, number, scan)

    return app


app = create_app(Path(os.environ.get("DATA_DIR", "data")) / "scans")
