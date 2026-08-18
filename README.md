# likelion-14th-Hackathon

FastAPI server for the overseas resume localizer AI.

The server receives resume text/OCR text, job posting text/OCR text, current
country, target company, and target country. It returns the fixed JSON response
expected by the backend.

## Run Locally

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

API docs:

```text
http://127.0.0.1:8000/docs
```

## Environment Variables

Do not commit `.env`. For deployment, set these values in the hosting
platform's environment variable or secret settings.

```env
OPENAI_API_KEY=your-openai-api-key-here
OPENAI_MODEL=gpt-5.6-luna
OPENAI_VERBOSITY=medium
AI_PROVIDER=openai
AI_TIMEOUT_SECONDS=60
```

For local contract testing without calling OpenAI:

```env
AI_PROVIDER=mock
```

Gemini is still supported as a fallback if needed:

```env
GEMINI_API_KEY=your-gemini-api-key-here
GEMINI_MODEL=gemini-3.6-flash
AI_PROVIDER=gemini
```

## Request

`POST /ai/resume-localize`

```json
{
  "resume": {
    "text": "Resume text",
    "imageText": "OCR text from resume image"
  },
  "currentCountry": "Korea",
  "targetCompany": "SDP Inc.",
  "jobPosting": {
    "text": "Job posting text",
    "imageText": "OCR text from job posting image",
    "targetCountry": "Japan"
  }
}
```

Korean country names such as South Korea, Japan, the United States, and Germany
are also accepted.

## Response

```json
{
  "targetCompany": "SDP Inc.",
  "strengthAnalysis": "...",
  "improvementAreas": "...",
  "personalizedCoachingInsight": "...",
  "aiRecommendedResumeContent": "..."
}
```

## Deploy

See `DEPLOYMENT.md`.

Common start command:

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```
