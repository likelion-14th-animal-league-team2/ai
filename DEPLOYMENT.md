# Deployment Guide

This project is a FastAPI service. Deploy the `feature/ai-deploy-server` branch
or merge it into `develop` first, depending on the team workflow.

## Required Settings

Build command:

```bash
pip install -r requirements.txt
```

Start command:

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```

Health check path:

```text
/health
```

## Environment Variables

Set these in the hosting platform's secret/environment settings:

```env
GEMINI_API_KEY=your-real-gemini-api-key
GEMINI_MODEL=gemini-3.6-flash
AI_PROVIDER=gemini
AI_TIMEOUT_SECONDS=60
```

Do not upload `.env`.

## Endpoints

```text
GET  /
GET  /health
GET  /docs
POST /ai/resume-localize
POST /analyze
```

## Smoke Test

After deployment, open:

```text
https://your-service-url/health
```

Expected response:

```json
{"status":"ok"}
```

Then test `POST /ai/resume-localize` from `/docs`.
