# Client Status Summarizer

## Overview
`main.py` runs a daily reporting. It pulls client records from Airtable and task status from Monday.com, sends the merged payload to a Groq-hosted Llama 3 model through the OpenAI-compatible API, and emails the generated report through Brevo. The script is designed to run manually or from cron.

## The Why
- Raw `requests` is used for Airtable, Monday.com, and Brevo calls to keep the runtime small and avoid SDK lock-in.
- The OpenAI-compatible client is used only for LLM completion since that is the one place where the typed SDK surface is useful.
- Llama 3 on Groq is used for low-latency analysis so the report can be generated quickly during scheduled runs.

## Data Flow
```text
AIRTABLE_PAT + AIRTABLE_BASE_ID + AIRTABLE_TABLE_NAME
                      |
                      v
               Airtable REST API
                      |
                      v
MONDAY_API_KEY + MONDAY_BOARD_ID ---> Monday.com GraphQL API
                      |                       |
                      +---------- merge ------+
                                  |
                                  v
          OpenAI-compatible chat.completions (Groq)
                      LLM_API_KEY + LLM_BASE_URL + LLM_MODEL
                                  |
                                  v
                        Markdown report body
                                  |
                                  v
             HTML transform + Brevo transactional email API
                BREVO_API_KEY + SENDER_EMAIL + TARGET_EMAIL
```

## Setup
1. Create and activate a virtual environment.
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies.
   ```bash
   pip install -r requirements.txt
   ```
3. Create `.env` from the template and fill values.
   ```bash
   cp .env.example .env
   ```

Required env vars (prefix-free names must match exactly):
- `AIRTABLE_PAT`
- `AIRTABLE_BASE_ID`
- `AIRTABLE_TABLE_NAME`
- `MONDAY_API_KEY`
- `MONDAY_BOARD_ID`
- `LLM_API_KEY`
- `LLM_BASE_URL`
- `LLM_MODEL`
- `BREVO_API_KEY`
- `SENDER_EMAIL`
- `TARGET_EMAIL`

Run manually:
```bash
python3 ai_orchestrator.py
```

## Cron
Daily run at 8:00 AM:
```crontab
0 8 * * * /home/debian/projects/automations/.venv/bin/python3 /home/debian/projects/automations/ai_orchestrator.py >> /home/debian/projects/automations/csa.log 2>&1
```
