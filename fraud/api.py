import os
import secrets
from contextlib import asynccontextmanager
from threading import Lock
from collections import Counter

import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Literal

from .model import Detector
from .predict import analyze


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    explain: bool = True


class Feedback(BaseModel):
    predicted: Literal["legitimate", "suspicious", "fraudulent"]
    reviewed: Literal["legitimate", "suspicious", "fraudulent"]


def create_app(detector=None, reviewer_token=None):
    votes = Counter()
    lock = Lock()

    @asynccontextmanager
    async def lifespan(app):
        if detector is None:
            torch.set_num_threads(int(os.getenv("FRAUD_THREADS", "2")))
        context_dir = os.getenv("FRAUD_CONTEXT_DIR")
        public_artifact = os.getenv("FRAUD_PUBLIC_ARTIFACT")
        if detector is None and context_dir:
            from .context_model import ContextDetector
            from .public_predict import analyze_public

            contextual = ContextDetector.load(context_dir, os.getenv("FRAUD_PUBLIC_CHECKPOINT"))
            app.state.analyze = lambda text, explain: analyze_public(
                text, explain, contextual.predict, contextual.threshold, include_signals=False)
        elif detector is None and public_artifact:
            from .public_predict import load_public_analyzer

            app.state.analyze = load_public_analyzer(public_artifact)
        else:
            loaded = detector or Detector.load(os.getenv("FRAUD_MODEL_DIR", "artifacts/muril"))
            app.state.analyze = lambda text, explain: analyze(loaded, text, explain)
        yield

    app = FastAPI(title="SMS and UPI fraud detection", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, _error):
        return JSONResponse(status_code=422, content={"detail": "Invalid request body"})

    @app.get("/health")
    def health():
        return {"status": "ready"}

    @app.post("/predict")
    def predict(message: Message):
        try:
            return app.state.analyze(message.text, message.explain)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/feedback", status_code=202)
    def feedback(review: Feedback, authorization: str = Header(default="")):
        token = reviewer_token or os.getenv("FRAUD_REVIEW_TOKEN")
        if not token or not secrets.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(status_code=401, detail="Reviewer authorization required")
        with lock:
            votes[(review.predicted, review.reviewed)] += 1
        return {"accepted": True}

    @app.get("/feedback")
    def feedback_summary(authorization: str = Header(default="")):
        token = reviewer_token or os.getenv("FRAUD_REVIEW_TOKEN")
        if not token or not secrets.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(status_code=401, detail="Reviewer authorization required")
        with lock:
            return [{"predicted": predicted, "reviewed": reviewed, "count": count}
                    for (predicted, reviewed), count in votes.items()]

    return app


app = create_app()
