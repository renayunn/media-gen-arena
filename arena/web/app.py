"""Blind pairwise voting server.

Serves one comparison at a time. The page receives media paths and a pair id and
nothing else — model identities stay in the database, so a rater cannot learn
which system produced which output even by reading the HTML source.

Run with::

    arena serve --study studies/arena.db --runs runs
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ..study import StudyStore

TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


def create_app(study_db: str | Path, runs_root: str | Path) -> FastAPI:
    """Build the voting app for a given study database and run directory."""
    store = StudyStore(study_db)
    runs_root = Path(runs_root).resolve()

    app = FastAPI(title="Media Generation Preference Arena", docs_url=None, redoc_url=None)
    app.state.store = store
    app.state.runs_root = runs_root

    @app.get("/", response_class=HTMLResponse)
    def index() -> RedirectResponse:
        rater = f"r-{uuid.uuid4().hex[:8]}"
        return RedirectResponse(url=f"/vote?rater_id={rater}", status_code=302)

    @app.get("/health")
    def health() -> dict:
        study_id = store.latest_study_id()
        return {
            "status": "ok",
            "study_id": study_id,
            "pairs": store.pair_count(study_id) if study_id else 0,
        }

    @app.get("/vote", response_class=HTMLResponse)
    def vote_page(request: Request, rater_id: str, study_id: str | None = None):
        study_id = study_id or store.latest_study_id()
        if not study_id:
            raise HTTPException(
                status_code=404,
                detail="no study found — create one with: arena study --run <run_id>",
            )
        meta = store.study_meta(study_id)
        pair = store.next_pair(study_id, rater_id)
        done, total = store.progress(study_id, rater_id)
        return TEMPLATES.TemplateResponse(
            request,
            "vote.html",
            {
                "pair": pair,
                "rater_id": rater_id,
                "study_id": study_id,
                "modality": meta["modality"],
                "done": done,
                "total": total,
                "pct": round(100 * done / total, 1) if total else 0,
            },
        )

    @app.post("/vote")
    def submit_vote(
        pair_id: str = Form(...),
        rater_id: str = Form(...),
        study_id: str = Form(...),
        choice: str = Form(...),
        latency_ms: int = Form(0),
    ) -> RedirectResponse:
        if choice not in ("left", "right", "tie"):
            raise HTTPException(status_code=400, detail=f"invalid choice {choice!r}")
        try:
            store.record_vote(
                pair_id=pair_id,
                rater_id=rater_id,
                choice=choice,
                latency_ms=latency_ms or None,
            )
        except Exception as exc:  # duplicate vote (double submit) — ignore and move on
            if "UNIQUE" not in str(exc):
                raise
        return RedirectResponse(
            url=f"/vote?rater_id={rater_id}&study_id={study_id}", status_code=303
        )

    @app.get("/media/{path:path}")
    def media(path: str) -> FileResponse:
        """Serve a generated artifact, confined to the runs directory."""
        target = (runs_root / path).resolve()
        # Path containment check: reject traversal out of runs_root.
        if os.path.commonpath([target, runs_root]) != str(runs_root):
            raise HTTPException(status_code=403, detail="path outside runs directory")
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"no such artifact: {path}")
        return FileResponse(target)

    return app
