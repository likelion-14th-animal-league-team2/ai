# Deployment Guide

This project is a FastAPI service. The current deployment branch is
`feature/ai-deploy-server`.

## Render Settings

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

Set these in Render's environment variable settings:

```env
OPENAI_API_KEY=your-real-openai-api-key
OPENAI_MODEL=gpt-5.6-luna
OPENAI_VERBOSITY=medium
AI_PROVIDER=openai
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
