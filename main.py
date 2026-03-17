"""
==================
Client Status Analyzer
-------------------------------------------
Automates the data fetching from Airtable (REST) and Monday.com (GraphQL),
synthesizes a cross-referenced client status summary via an OpenAI-compatible
LLM, and dispatches it via the Brevo v3 transactional email REST API.

Environment variables are loaded from a .env file (no prefix required).
"""

import json
import logging
import os
import re
from datetime import date

import requests
from dotenv import load_dotenv
from openai import OpenAI

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config() -> dict[str, str]:
    """
    Load and validate all required environment variables from .env.

    Returns:
        dict[str, str]: A mapping of variable names to their string values.

    Raises:
        EnvironmentError: If any required variable is absent or empty.
    """
    load_dotenv()

    required_vars = [
        "AIRTABLE_PAT",
        "AIRTABLE_BASE_ID",
        "AIRTABLE_TABLE_NAME",
        "MONDAY_API_KEY",
        "MONDAY_BOARD_ID",
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "BREVO_API_KEY",
        "SENDER_EMAIL",
        "TARGET_EMAIL",
    ]

    config: dict[str, str] = {}
    missing: list[str] = []

    for var in required_vars:
        value = os.getenv(var, "").strip()
        if not value:
            missing.append(var)
        else:
            config[var] = value

    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}\n"
            "Copy .env.example to .env and fill in all values."
        )

    logger.info("All %d environment variables loaded successfully.", len(config))
    return config


def fetch_airtable_records(
    pat: str,
    base_id: str,
    table_name: str,
) -> list[dict]:
    """
    Fetch client records from an Airtable table via the REST API.

    Only the 'fields' dict of each record is returned to minimise the
    number of tokens forwarded to the LLM.  Pagination is handled
    automatically via Airtable's offset cursor.

    Args:
        pat:        Personal Access Token for Airtable.
        base_id:    The Airtable base identifier (e.g. appXXXXXXXXXXXXXX).
        table_name: Exact table name (case-sensitive) or table ID.

    Returns:
        list[dict]: A list of field dictionaries, one per Airtable record.

    Raises:
        requests.HTTPError: On non-2xx HTTP responses.
        requests.RequestException: On network-level failures.
    """
    url = f"https://api.airtable.com/v0/{base_id}/{table_name}"
    headers = {
        "Authorization": f"Bearer {pat}",
        "Content-Type": "application/json",
    }

    all_records: list[dict] = []
    params: dict = {}

    logger.info(
        "Fetching Airtable records — base: '%s', table: '%s'...",
        base_id,
        table_name,
    )

    while True:
        try:
            response = requests.get(url, headers=headers, params=params, timeout=30)
            response.raise_for_status()
        except requests.exceptions.HTTPError as exc:
            logger.error(
                "Airtable HTTP error %s: %s",
                exc.response.status_code,
                exc.response.text,
            )
            raise
        except requests.exceptions.RequestException as exc:
            logger.error("Airtable request failed: %s", exc)
            raise

        payload = response.json()

        for record in payload.get("records", []):
            fields = record.get("fields", {})
            if fields:
                all_records.append(fields)

        offset = payload.get("offset")
        if offset:
            params["offset"] = offset
            logger.info("Airtable: fetching next page (offset=%s)...", offset)
        else:
            break

    logger.info("Airtable: retrieved %d record(s).", len(all_records))
    return all_records


def fetch_monday_items(api_key: str, board_id: str) -> list[dict]:
    """
    Fetch board items and their Status, Priority, and Notes column values
    from Monday.com via the v2 GraphQL API.

    The column_values list is flattened into a {title: text} dict so the
    LLM receives clean, readable key-value pairs rather than raw arrays.

    Args:
        api_key:  Monday.com API token (Bearer token, no 'Bearer' prefix needed).
        board_id: Numeric board ID as a string.

    Returns:
        list[dict]: Items with 'name' and 'columns' keys.
                    'columns' maps column title → text value (non-empty only).

    Raises:
        requests.HTTPError: On non-2xx HTTP responses.
        ValueError: If the GraphQL body itself contains errors.
    """
    url = "https://api.monday.com/v2"
    headers = {
        "Authorization": api_key,
        "Content-Type": "application/json",
        "API-Version": "2024-01",
    }

    query = """
    query ($boardId: ID!) {
        boards(ids: [$boardId]) {
            name
            items_page(limit: 200) {
                items {
                    name
                    column_values {
                        column {
                            title
                        }
                        text
                    }
                }
            }
        }
    }
    """

    logger.info("Fetching Monday.com board ID '%s'...", board_id)

    try:
        response = requests.post(
            url,
            headers=headers,
            json={"query": query, "variables": {"boardId": board_id}},
            timeout=30,
        )
        response.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        logger.error(
            "Monday.com HTTP error %s: %s",
            exc.response.status_code,
            exc.response.text,
        )
        raise
    except requests.exceptions.RequestException as exc:
        logger.error("Monday.com request failed: %s", exc)
        raise

    payload = response.json()

    if "errors" in payload:
        error_msg = json.dumps(payload["errors"], indent=2)
        logger.error("Monday.com GraphQL errors:\n%s", error_msg)
        raise ValueError(f"Monday.com GraphQL returned errors: {error_msg}")

    boards = payload.get("data", {}).get("boards", [])
    if not boards:
        logger.warning("Monday.com: no boards found for ID '%s'.", board_id)
        return []

    raw_items = boards[0].get("items_page", {}).get("items", [])

    target_titles = {"status", "priority", "notes"}

    items: list[dict] = []
    for item in raw_items:
        columns: dict[str, str] = {}
        for cv in item.get("column_values", []):
            title: str = cv.get("column", {}).get("title", "")
            text: str = cv.get("text", "") or ""
            if title.lower() in target_titles and text.strip():
                columns[title] = text.strip()

        items.append({
            "name": item.get("name", "Unnamed Item"),
            "columns": columns,
        })

    logger.info("Monday.com: retrieved %d item(s).", len(items))
    return items


SYSTEM_PROMPT = """
You are a Senior Mortgage Operations Manager producing the daily client status briefing. 
You will receive a JSON object with two keys:

  - "crm_records"      → Airtable CRM data (client names, loan amounts,
                          application status, loan officers, key dates, etc.)
  - "task_board_items" → Monday.com task data (task name, Status, Priority,
                          Notes columns)

Your primary objective is to CROSS-REFERENCE both sources:
  • Match Monday.com task items to their corresponding Airtable client records
    by client name or any identifying field present in both datasets.
  • For every blocked or at-risk client, explicitly state BOTH the loan amount
    (from CRM) AND the specific task/blocker (from the task board).

Output a Markdown report structured EXACTLY as follows:

---

# 🏦 Automated Pipeline — Daily client status summary
**Date:** {today}

## 🚨 Blocked / At Risk
For every client whose loan is stalled, missing a document, has an expired
condition, or whose Monday.com task is marked Stuck / Blocked / On Hold:
- **[Client Name]** — Loan: $[amount] — Blocker: [specific issue from task board or CRM] — Owner: [loan officer if available]

## 🔄 In Progress
For clients with active, on-track tasks:
- **[Client Name]** — Loan: $[amount] — Stage: [current milestone] — Priority: [High/Medium/Low]

## ✅ Clear to Close
For clients whose files are fully complete and ready for closing:
- **[Client Name]** — Loan: $[amount] — Expected Close: [date or N/A]

## 📊 Summary
Write 3–5 sentences covering: overall pipeline health, total estimated loan
volume, the most critical risk requiring immediate action, and one concrete
recommendation for the operations team.

---

Strict rules:
1. Cross-reference BOTH data sources for every client entry — never report
   from only one source if a match exists in the other.
2. Never fabricate data. If a field is absent in both sources, write "N/A".
3. Loan amounts must be formatted as currency: $425,000.
4. Each bullet must be a single line — no sub-bullets.
5. If no clients fall into a category, write "None at this time." under that heading.
""".strip()


def synthesize_with_llm(
    api_key: str,
    base_url: str,
    model: str,
    crm_records: list[dict],
    task_board_items: list[dict],
) -> str:
    """
    Send the combined pipeline data to an OpenAI-compatible LLM and return
    a formatted Markdown client status summary.

    The system prompt instructs the model to cross-reference Airtable CRM
    records against Monday.com task items, surfacing blockers, loan amounts,
    and stage information in a structured report.

    Args:
        api_key:       API key for the LLM provider (Groq / OpenRouter).
        base_url:      Base URL of the OpenAI-compatible endpoint.
        model:         Model identifier (e.g. "llama3-70b-8192" for Groq).
        crm_records:     List of Airtable field dicts (CRM client records).
        task_board_items: List of Monday.com item dicts (task board entries).

    Returns:
        str: The LLM-generated Markdown report.

    Raises:
        Exception: Propagates any OpenAI SDK or network error after logging.
    """
    client = OpenAI(api_key=api_key, base_url=base_url)

    llm_input_payload = {
        "crm_records": crm_records,
        "task_board_items": task_board_items,
    }

    system_message = SYSTEM_PROMPT.replace("{today}", date.today().strftime("%B %d, %Y"))

    user_message = (
        "Here is today's combined data.\n"
        "Please cross-reference both sources and produce the client status "
        "summary exactly as instructed.\n\n"
        f"```json\n{json.dumps(llm_input_payload, indent=2)}\n```"
    )

    logger.info("Sending pipeline data to LLM (base_url=%s, model=%s)...", base_url, model)

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user",   "content": user_message},
            ],
            temperature=0.2,
            max_tokens=2048,
        )
    except Exception as exc:
        logger.error("LLM synthesis failed: %s", exc)
        raise

    report: str = completion.choices[0].message.content or ""
    logger.info("LLM synthesis complete — %d characters generated.", len(report))
    return report


def markdown_to_html(md: str) -> str:
    """
    Convert a subset of Markdown to HTML suitable for email clients.

    Handles: h1/h2/h3 headings, bold (**text**), horizontal rules (---),
    unordered list items (- item), blank-line paragraph breaks, and plain
    paragraphs.  Intentionally minimal — no external dependencies.

    Args:
        md: Raw Markdown string.

    Returns:
        str: An HTML fragment (without <html>/<body> wrapper).
    """
    lines = md.split("\n")
    html_lines: list[str] = []
    in_list = False

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("### "):
            if in_list:
                html_lines.append("</ul>")
                in_list = False
            content = stripped[4:]
            html_lines.append(f"<h3>{content}</h3>")

        elif stripped.startswith("## "):
            if in_list:
                html_lines.append("</ul>")
                in_list = False
            content = stripped[3:]
            html_lines.append(f"<h2>{content}</h2>")

        elif stripped.startswith("# "):
            if in_list:
                html_lines.append("</ul>")
                in_list = False
            content = stripped[2:]
            html_lines.append(f"<h1>{content}</h1>")

        elif re.match(r"^-{3,}$", stripped):
            if in_list:
                html_lines.append("</ul>")
                in_list = False
            html_lines.append("<hr/>")

        elif stripped.startswith("- "):
            if not in_list:
                html_lines.append("<ul>")
                in_list = True
            content = _inline_md(stripped[2:])
            html_lines.append(f"  <li>{content}</li>")

        elif stripped == "":
            if in_list:
                html_lines.append("</ul>")
                in_list = False
            else:
                html_lines.append("")

        else:
            if in_list:
                html_lines.append("</ul>")
                in_list = False
            content = _inline_md(stripped)
            html_lines.append(f"<p>{content}</p>")

    if in_list:
        html_lines.append("</ul>")

    return "\n".join(html_lines)


def _inline_md(text: str) -> str:
    """
    Apply inline Markdown transforms: **bold** and *italic*.

    Args:
        text: A single line of Markdown text.

    Returns:
        str: The line with bold/italic converted to HTML tags.
    """
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    return text


def send_email_report(
    brevo_api_key: str,
    sender_email: str,
    recipient_email: str,
    report_markdown: str,
) -> None:
    """
    Dispatch the client status summary via Brevo's v3 transactional email API.

    The Markdown report is converted to styled HTML for client status readability.
    A plain-text fallback is also included in the payload.  No Brevo SDK is
    used — the request is constructed and sent with the raw `requests` library.

    Brevo API reference:
        https://developers.brevo.com/reference/sendtransacemail

    Args:
        brevo_api_key:    Brevo v3 API key (from Settings → API Keys).
        sender_email:     Verified sender address in your Brevo account.
        recipient_email:  Target email address.
        report_markdown:  The Markdown string produced by the LLM.

    Raises:
        requests.HTTPError: On non-2xx Brevo API responses.
        requests.RequestException: On network-level failures.
    """
    endpoint = "https://api.brevo.com/v3/smtp/email"
    subject = f"Client Status Summary— {date.today().strftime('%B %d, %Y')}"

    report_html_body = markdown_to_html(report_markdown)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <style>
    body {{
      margin: 0; padding: 0;
      background-color: #f4f6f8;
      font-family: Arial, Helvetica, sans-serif;
      color: #1a1a1a;
    }}
    .wrapper {{
      max-width: 720px;
      margin: 32px auto;
      background: #ffffff;
      border-radius: 10px;
      overflow: hidden;
      box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    }}
    .header {{
      background-color: #0a2e5c;
      color: #ffffff;
      padding: 24px 32px;
    }}
    .header h1 {{
      margin: 0;
      font-size: 20px;
      letter-spacing: 0.3px;
    }}
    .header p {{
      margin: 4px 0 0;
      font-size: 13px;
      opacity: 0.75;
    }}
    .body {{
      padding: 28px 32px;
      line-height: 1.7;
      font-size: 14px;
    }}
    .body h1 {{ font-size: 20px; color: #0a2e5c; border-bottom: 2px solid #e8edf2; padding-bottom: 6px; }}
    .body h2 {{ font-size: 16px; color: #0a2e5c; margin-top: 24px; margin-bottom: 8px; }}
    .body h3 {{ font-size: 14px; color: #333; }}
    .body ul  {{ padding-left: 20px; margin: 8px 0; }}
    .body li  {{ margin-bottom: 6px; }}
    .body hr  {{ border: none; border-top: 1px solid #e8edf2; margin: 20px 0; }}
    .body p   {{ margin: 8px 0; }}
    .body strong {{ color: #0a2e5c; }}
    .footer {{
      background-color: #f4f6f8;
      padding: 16px 32px;
      font-size: 11px;
      color: #888888;
      text-align: center;
      border-top: 1px solid #e8edf2;
    }}
  </style>
</head>
<body>
  <div class="wrapper">
    <div class="header">
      <h1>🏦 Client Status Summary</h1>
      <p>Generated on {date.today().strftime("%B %d, %Y")} &mdash; Client Status Analyzer</p>
    </div>
    <div class="body">
      {report_html_body}
    </div>
    <div class="footer">
      This report was automatically generated by the Client Status Analyzer pipeline automation.
      Do not reply to this email.
    </div>
  </div>
</body>
</html>"""

    payload = {
        "sender": {
            "name": "Automated Pipeline Bot",
            "email": sender_email,
        },
        "to": [
            {"email": recipient_email},
        ],
        "subject": subject,
        "htmlContent": html_content,
        "textContent": report_markdown,
    }

    headers = {
        "accept":       "application/json",
        "content-type": "application/json",
        "api-key":      brevo_api_key,
    }

    logger.info(
        "Dispatching report via Brevo API → recipient: '%s'...",
        recipient_email,
    )

    try:
        response = requests.post(
            endpoint,
            headers=headers,
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        logger.error(
            "Brevo API HTTP error %s: %s",
            exc.response.status_code,
            exc.response.text,
        )
        raise
    except requests.exceptions.RequestException as exc:
        logger.error("Brevo API request failed: %s", exc)
        raise

    result = response.json()
    message_id = result.get("messageId", "unknown")
    logger.info(
        "Email dispatched successfully. Brevo messageId: %s",
        message_id,
    )


def main() -> None:
    """
    Execute the end-to-end Client Status Analyzer workflow.

    Returns:
        None

    Raises:
        SystemExit: If any pipeline stage fails.
    """
    logger.info("[INFO] Client Status Analyzer pipeline starting")

    try:
        config = load_config()
    except EnvironmentError as exc:
        logger.critical("[ERROR] Configuration validation failed: %s", exc)
        raise SystemExit(1)

    try:
        crm_records = fetch_airtable_records(
            pat=config["AIRTABLE_PAT"],
            base_id=config["AIRTABLE_BASE_ID"],
            table_name=config["AIRTABLE_TABLE_NAME"],
        )
    except Exception as exc:
        logger.critical("[ERROR] Airtable data retrieval failed: %s", exc)
        raise SystemExit(1)

    try:
        task_board_items = fetch_monday_items(
            api_key=config["MONDAY_API_KEY"],
            board_id=config["MONDAY_BOARD_ID"],
        )
    except Exception as exc:
        logger.critical("[ERROR] Monday.com data retrieval failed: %s", exc)
        raise SystemExit(1)

    try:
        report_markdown = synthesize_with_llm(
            api_key=config["LLM_API_KEY"],
            base_url=config["LLM_BASE_URL"],
            model=config["LLM_MODEL"],
            crm_records=crm_records,
            task_board_items=task_board_items,
        )
    except Exception as exc:
        logger.critical("[ERROR] LLM synthesis failed: %s", exc)
        raise SystemExit(1)

    try:
        send_email_report(
            brevo_api_key=config["BREVO_API_KEY"],
            sender_email=config["SENDER_EMAIL"],
            recipient_email=config["TARGET_EMAIL"],
            report_markdown=report_markdown,
        )
    except Exception as exc:
        logger.critical("[ERROR] Brevo API failed: %s", exc)
        raise SystemExit(1)

    logger.info("[INFO] Client Status Analyzer pipeline completed successfully")


if __name__ == "__main__":
    main()
