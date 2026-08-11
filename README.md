# likelion-14th-Hackathon

FastAPI server for the overseas resume localizer AI.

It receives resume text/OCR text, job posting text/OCR text, current country,
target company, and target country. It returns the fixed JSON response expected
by the backend.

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
GEMINI_API_KEY=your-gemini-api-key-here
GEMINI_MODEL=gemini-3.6-flash
AI_PROVIDER=gemini
AI_TIMEOUT_SECONDS=60
```

For local contract testing without calling Gemini:

```env
AI_PROVIDER=mock
```

## Request

`POST /ai/resume-localize`

```json
{
  "resume": {
    "text": "resume text",
    "imageText": "OCR text from resume image"
  },
  "currentCountry": "대한민국",
  "targetCompany": "주식회사 SDP",
  "jobPosting": {
    "text": "job posting text",
    "imageText": "OCR text from job posting image",
    "targetCountry": "일본"
  }
}
```

## Response

```json
{
  "targetCompany": "주식회사 SDP",
  "strengthAnalysis": "...",
  "improvementAreas": "...",
  "personalizedCoachingInsight": "...",
  "aiRecommendedResumeContent": "..."
}
```

## Deploy

Files to deploy:

```text
main.py
resume_localizer.py
requirements.txt
.env.example
README.md
.gitignore
```

Do not deploy or commit:

```text
.env
.venv/
__pycache__/
```

Start command example:

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```
