from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from resume_localizer import localize_resume


app = FastAPI(
    title="Overseas Resume Localizer AI",
    description="Country-aware resume analysis and localization API for overseas internships/jobs.",
    version="1.0.0",
)


class ResumeInput(BaseModel):
    text: str = ""
    imageText: str = ""


class JobPostingInput(BaseModel):
    text: str = ""
    imageText: str = ""
    targetCountry: str = Field(..., min_length=1)


class LocalizeRequest(BaseModel):
    resume: ResumeInput
    currentCountry: str = Field(..., min_length=1)
    targetCompany: str = Field(..., min_length=1)
    jobPosting: JobPostingInput


class LocalizeResponse(BaseModel):
    targetCompany: str
    strengthAnalysis: str
    improvementAreas: str
    personalizedCoachingInsight: str
    aiRecommendedResumeContent: str


class ErrorResponse(BaseModel):
    error: str
    message: Optional[str] = None
    details: Optional[object] = None


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "Overseas Resume Localizer AI",
        "health": "/health",
        "docs": "/docs",
        "analyze": "/ai/resume-localize",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/ai/resume-localize",
    response_model=LocalizeResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def resume_localize(request: LocalizeRequest) -> dict[str, str] | JSONResponse:
    try:
        return localize_resume(request.model_dump())
    except ValueError as exc:
        return _error("bad_request", str(exc), 400)
    except Exception as exc:
        return _error("ai_provider_error", str(exc), 500)


@app.post(
    "/analyze",
    response_model=LocalizeResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def analyze(request: LocalizeRequest) -> dict[str, str] | JSONResponse:
    return resume_localize(request)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    return _error("bad_request", "Request validation failed.", 400, details=exc.errors())


def _error(error: str, message: str, status_code: int, details: object | None = None) -> JSONResponse:
    payload: dict[str, object] = {"error": error, "message": message}
    if details is not None:
        payload["details"] = details
    return JSONResponse(status_code=status_code, content=payload)
