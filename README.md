# InsightHub AI

InsightHub AI is a business intelligence workspace for retail and e-commerce sales. The Streamlit dashboard uses a FastAPI backend to validate sales CSVs, preview cleaned records, and visualize sales performance. Synthetic datasets are included for local testing.

- **Data Quality** shows record counts, a quality score, row-level validation errors, and up to five cleaned records.
- **Sales Analytics** starts with the repository's sample sales dataset. A valid upload activates a private dataset for the current session. Monetary values use TRY.
- **AI Data Analyst** answers Turkish and English questions about sales saved in PostgreSQL.
- **Knowledge Assistant** answers policy questions with excerpts from three synthetic Northstar Retail documents in English and Turkish.

## Project structure

| Directory | Purpose |
| --- | --- |
| `frontend/` | Streamlit pages, shared interface components, and the API client. |
| `backend/` | FastAPI endpoints, CSV validation and cleaning, and sales aggregation. |
| `sample_data/` | Synthetic datasets for demonstrations and local development. |
| `tests/` | Automated tests for the application. |

The project targets Python 3.12. `requirements.txt` lists the dependencies. `.env.example` documents environment variables. The backend uses a PostgreSQL connection to store valid sales records.

## Run locally on Windows

From the project root in PowerShell, create a Python 3.12 virtual environment if needed and install the dependencies:

```powershell
# Run only if you do not already have a Python 3.12 .venv.
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` if needed and set `DATABASE_URL` in `.env` to your
Neon connection URL, or set it in the backend process environment. Keep the URL
private. Create the demo and private sales tables before starting FastAPI:

```powershell
.\.venv\Scripts\python.exe -m backend.sales_storage
```

Choose a random URL-safe application key. Set `APP_ACCESS_KEY` to the same
value in each terminal before starting FastAPI and Streamlit. To enter it
without echoing it to the console, run this PowerShell command in both terminals:

```powershell
$env:APP_ACCESS_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'APP_ACCESS_KEY' -AsSecureString)).Password
```

Start FastAPI in one terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --no-proxy-headers
```

Start Streamlit in a second terminal from the same project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open [the Streamlit workspace](http://localhost:8501). In **Data Quality**, choose `sample_data/retail_sales_invalid.csv` and click **Analyze Data**. The example contains 27 total, 5 valid, and 22 invalid records. Open **Sales Analytics** to explore the valid sales from the same upload. The clean example, `sample_data/retail_sales.csv`, contains 500 valid records.

Open **Sales Analytics** in a fresh Streamlit session to see the demo dataset.
Use the upload controls and CSV format guide on **Data Quality** to start a
personal dataset. On the same page, **Return to sample data** removes the current dataset and
clears its sales report and analyst conversation.
If the backend is starting or unavailable, wait briefly and retry.

Streamlit uses `http://127.0.0.1:8000` by default. Set `$env:API_BASE_URL` in the Streamlit terminal before starting it if FastAPI is listening at a different address.

## CSV upload API

Use Data Quality in Streamlit or send a multipart `POST /upload` request
from a trusted server-side client. Set `X-App-Key` to the configured
application key. `GET /health` remains public. The protected routes return
`401` for a missing or invalid request key and `503` if `APP_ACCESS_KEY` is
missing or invalid in the backend environment. The key is read only from the
process environment, including in local development.

The endpoint accepts a UTF-8, comma-separated CSV of up to 5 MiB in the
`multipart/form-data` field `file`. Required columns are `order_id`,
`order_date`, `product_name`, `category`, `quantity`, `unit_price`, and `region`.
All required values must be present. Use unique order IDs, dates in
`YYYY-MM-DD` format, positive whole quantities, and positive finite unit
prices. Sales Analytics uses this fixed sales schema.
The JSON response includes `total_records`, `valid_records`, `invalid_records`,
`errors` with CSV row numbers, `preview` with up to five cleaned records, and
`analytics` with TRY totals and revenue breakdowns for the full cleaned dataset.
A successful upload with valid rows replaces the caller's personal dataset in
one transaction. A rejected CSV or a report with zero valid rows leaves the
active dataset unchanged. The response includes `dataset_token` and
`dataset_expires_at` (Unix seconds) only when a private dataset was saved.
Keep the token server-side in the current Streamlit session. For an authorized
replacement upload, send the current token as `X-Sales-Dataset`.

| HTTP status | Meaning |
| --- | --- |
| `400` | Empty or malformed CSV. |
| `401` | Application key header is missing or invalid. |
| `413` | File exceeds 5 MiB. |
| `415` | Unsupported file type. |
| `422` | Required columns or the upload field are missing. |
| `503` | Application key configuration or PostgreSQL storage is unavailable. |

## Saved sales analytics API

`GET /sales/analytics` and `POST /ai/ask` both require the server-side
`X-App-Key`. With `X-Sales-Dataset` they read only that authorized personal
dataset. Without it they read only the sample dataset. Invalid, replaced, and
expired dataset credentials return `410`. The API stores a hash of each
credential and binds signed sales conversation context to its dataset.
`DELETE /sales/dataset` requires both headers and deletes the dataset authorized
by that credential. It returns `204` after deletion.
Sales queries use read-only PostgreSQL snapshots. No new environment variables
are required.

## AI Data Analyst

Set `GEMINI_API_KEY` in the backend environment or in the project's local
`.env` file, then restart FastAPI. Use a Gemini Developer API key and keep it
private. The backend sends the question to Gemini 3.5 Flash-Lite to select
an analysis. It supplies no database rows or credentials to Gemini. Ask about
sales aggregates and avoid including private information in questions.

Use the sidebar's language selector to switch between English and Turkish.
The selection applies to navigation, chart and table labels, number formatting,
and analyst answers. You can ask questions in either language.

In Streamlit, upload a synthetic CSV through **Data Quality** and click
**Analyze Data** to save the valid sales. Open **AI Data Analyst** and ask
`2025 yılında toplam satış geliri neydi?` or `Compare revenue by region.`
The analyst uses the active dataset. Replacing or expiring a private dataset
clears its conversation context. CSV contents and saved private labels are
omitted from Gemini requests; questions typed by users are sent to Gemini.
Revenue, units sold, distinct order count, and average order value can be
aggregated overall or by category, product, region, month, or year. Grouped
results can be sorted in either direction or ranked with a limit from 1 to 20.
Revenue share can be calculated per group, for a named region, or for the
combined top or bottom groups. Its denominator is the total revenue within
the filtered scope.

Filters support up to eight names each for categories, products, and regions.
Dates can be scoped by year, month, or an inclusive range of up to 3,660 days.
A calendar month without a year covers that month across all saved years.
Two named groups can be compared in the requested order. Two calendar periods
or date ranges can be compared using the first period as the baseline. The
backend calculates differences and percentage changes from unrounded aggregates.
An absent target stays absent, and a zero baseline does not produce a percentage.

Server-side clients can call `POST /ai/ask` with `X-App-Key` and a JSON body:

```json
{"question": "Show the monthly revenue trend for 2025.", "language": "en"}
```

The response includes the question, a grounded answer, and the analysis plan,
rows, and status in `analysis`. A question can request up to three analyses.
The optional `language` field accepts `en` or `tr`. When omitted, the analyst
uses the language detected from the question.
When present, `additional_analyses` contains the second and third results in
request order. Analysis results retain their `ok` or `no_data` status and
also report an `outcome`. Comparisons include a `comparison` summary with
the signed difference and direction, and a percentage where it is defined.
Ambiguous questions, unsupported requests, and unavailable metrics return
an explanatory answer with HTTP 200 and no query rows. Invalid requests
still receive HTTP 422, and invalid provider plans and service errors use
the HTTP error contract with `X-Analysis-Outcome` for analyst errors.
Questions are limited to 500 characters and grouped results to 50 rows.

`POST /ai/ask` accepts up to **5 requests per IP in a rolling 60-second
window**. The API rejects excess requests before contacting Gemini with HTTP
`429` and `Retry-After` in seconds. Streamlit makes server-side requests, so
users whose requests share a Streamlit egress IP share this limit.

### Assistant conversations

Each assistant keeps its own transcript in the current Streamlit session, up to
30 turns. **New Chat** clears the current assistant's transcript and draft.
Refreshing into a new session starts a new conversation. Stored policy excerpts
retain their original language when the display language changes.

Both question endpoints accept an optional `context` array. Include up to four
earlier user questions, in chronological order, with at most 500 characters per
question and 1,600 characters in total. Clients can continue sending only
`question` and the optional `language`. Streamlit keeps assistant replies and
evidence out of this request context. The analyst uses the context in its
existing structured planning call. Knowledge Assistant rewrites likely follow-ups
before retrieval and still assembles answers exclusively from verified stored
excerpts. Ambiguous references may require clarification.

### Semantic sales analytics

The analyst can combine catalog measures with several dimensions, ordered
rankings, numeric and calendar filters, period and group comparisons, trends,
contribution percentages, and unusual period changes. Example requests include
`Show quarterly revenue and units by region in 2025` and
`2025 ilk ve ikinci çeyreği ciro ve sipariş adediyle karşılaştır`.
See [sales semantic analytics](docs/semantic-analytics.md) for the plan rules
and evaluation fixture.

## Knowledge Assistant

Set `DATABASE_URL` and `GEMINI_API_KEY` in the backend environment or local
`.env`. Use the same server-side `APP_ACCESS_KEY` in FastAPI and Streamlit.
Run the following from the project root to prepare each target database:

```powershell
.\.venv\Scripts\python.exe -m backend.knowledge_ingest --schema-only
.\.venv\Scripts\python.exe -m backend.knowledge_ingest
```

The full ingestion command also initializes the schema. It enables pgvector
and creates `knowledge_documents` and `knowledge_chunks`. It reads the three
bilingual Markdown policies in `sample_data/knowledge/` and deterministically
splits them by language and policy paragraph. Each ingestion transaction checks
the filename, SHA-256 content hash, and embedding model before calling Gemini.
An unchanged document is skipped. A revised policy under the same filename
replaces its previous chunks atomically.

In Streamlit, select **Knowledge Assistant** and choose the answer language in
the sidebar. Server-side clients can also send the following JSON to
`POST /knowledge/ask` with the `X-App-Key` header:

```json
{"question": "How often are high-turnover items counted?", "language": "en"}
```

The API embeds the question with Gemini Embedding 2
(`gemini-embedding-2`, 768 dimensions) and searches PostgreSQL by cosine
similarity. Gemini sees the question and the best matching passages in the
requested language. It returns passage IDs under a constrained schema.
The API verifies the IDs and assembles the answer exclusively from stored
excerpts. It returns `answered` with source titles, filenames, and excerpts
or `insufficient_information` with no sources. The default language is
English. The API shares the AI Data Analyst rate limit and accepts questions
of up to 500 characters.

| Optional backend setting | Default | Purpose |
| --- | --- | --- |
| `KNOWLEDGE_GENERATION_MODEL` | `gemini-3.5-flash-lite` | Selects passages for the answer. |
| `KNOWLEDGE_MIN_SIMILARITY` | `0.45` | Minimum cosine similarity, from 0 to 1. |
| `KNOWLEDGE_TOP_K` | `6` | Maximum passages sent to Gemini, from 1 to 12. |

The synthetic policies cover returns and refunds, sales targets and performance,
and inventory procedures. Answers quote the source language verbatim.
Passage selection can still miss a relevant policy or select a related but
incomplete excerpt. Keep private information out of questions.

## Deploy to Render and Streamlit Community Cloud

Use the repository's `main` branch and replace the example URLs below with
the actual service URLs once the services are created.

### FastAPI on Render

1. Connect the GitHub repository in Render and use the root `render.yaml`
   as a Blueprint. For manual setup, create a Python Web Service from the
   repository root, select the Free instance, and use these settings:

   | Setting | Value |
   | --- | --- |
   | Build command | `python -m pip install -r requirements.txt` |
   | Start command | `python -m uvicorn backend.main:app --host 0.0.0.0 --port "$PORT" --no-proxy-headers` |
   | Health check path | `/health` |
   | `PYTHON_VERSION` | `3.12.16` |
   | `APP_ENV` | `production` |
   | `TRUST_RENDER_FREE_PROXY` | `true` for the public Render Free service only |
   | `DATABASE_URL` | Your Neon PostgreSQL connection URL |
   | `GEMINI_API_KEY` | Your Gemini Developer API key |
   | `APP_ACCESS_KEY` | The shared application key used by Streamlit |
   | `SALES_STATE_SIGNING_KEY` | A separate backend-only URL-safe secret generated from at least 32 random bytes |

2. Supply the secret values through Render's environment settings. For an
   existing Render service, add `APP_ACCESS_KEY` and `SALES_STATE_SIGNING_KEY`
   in the dashboard. Use the same signing key on all API replicas. Render
   provides `PORT` automatically. The backend reads secrets from environment
   variables in production and keeps local `.env` support for development.
3. After approval, run `python -m backend.sales_storage` once in a trusted
   environment configured for the target database. This additive migration
   creates `demo_sales`, `private_sales_datasets`, and `private_sales`.
   The demo is seeded only from `sample_data/retail_sales.csv`. The old
   shared `sales` table remains untouched and is excluded from public reads
   and uploads. Restrict legacy table access and decide its retention
   separately. Keep the old public backend inaccessible during cutover and
   avoid rolling back public traffic to the shared-table version.
4. Private datasets expire after 30 minutes and expired credentials cannot
   read data. The running backend purges expired datasets in bounded batches
   every minute. Row deletion can be delayed while the service sleeps and
   resumes after the service wakes. Streamlit drops expired session state on
   the next interaction.
5. After deployment, verify `/health` at a URL such as
   `https://insighthub-api-example.onrender.com/health`. This checks API
   availability. To verify PostgreSQL access, open **Sales Analytics** in a
   fresh Streamlit session without uploading data. To verify PostgreSQL and Gemini together, ask a supported
   question about saved demo data. AI queries are parameterized and run in a
   read-only PostgreSQL transaction with a five-second statement timeout.

### Frontend on Streamlit Community Cloud

1. Create an app from the same repository and `main` branch. Use
   `streamlit_app.py` as the entry point and select Python 3.12 in Advanced settings.
2. Add these top-level values in Advanced settings → Secrets. Set the same
   `APP_ACCESS_KEY` as on Render. Streamlit reads it on the server and sends it
   only to the protected endpoints. The database URL, Gemini key and sales
   signing key belong in Render.

   ```toml
   APP_ENV = "production"
   API_BASE_URL = "https://insighthub-api-example.onrender.com"
   APP_ACCESS_KEY = "<same random key configured on Render>"
   ```

3. Open your frontend URL, such as `https://insighthub-example.streamlit.app`,
   and verify the backend status. In production the client requires a deployed
   HTTPS backend URL. The localhost default is for local development.

Streamlit calls the API from its server, so leave `CORS_ALLOWED_ORIGINS` unset
for this deployment. If a browser client later needs direct cross-origin
access, set it on Render to a comma-separated list of exact HTTPS origins,
such as `https://insighthub-example.streamlit.app`. The API allows only
`GET` and `POST` with no credentialed cross-origin requests. Keep the
application key out of browser JavaScript and use a server-side client for
the protected routes.

Render Free can sleep after 15 minutes without traffic. The first request can
take around a minute to wake it. If the Streamlit sidebar shows Offline or a
request times out, open the deployed `/health` URL, wait until it responds,
refresh Streamlit, and retry. The client does not automatically resend POST
requests.

The rate limiter keeps bounded state in memory. Counters reset on sleep,
restart, or deploy and are not shared between instances or workers. The public
Render Free service cannot receive private-network traffic, so with
`TRUST_RENDER_FREE_PROXY=true` and Render's `RENDER=true`, the API uses the
Cloudflare `CF-Connecting-IP` header from that ingress. An absent or invalid
edge IP shares a fallback bucket. In other environments the API uses the
socket peer address. Keep `--no-proxy-headers` enabled so Uvicorn does not
rewrite that address from `X-Forwarded-For`. Disable the Render Free trust
setting before moving to any deployment with a direct or private ingress.

See [Render's client IP guidance](https://render.com/articles/host-pocketbase-on-render)
and [Render Free limitations](https://render.com/docs/free).

See the [Render FastAPI guide](https://render.com/docs/deploy-fastapi) and
the [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Tests

Run the suite from the project root. Tests use an isolated in-memory database and mock Gemini. The command keeps temporary test files inside the ignored virtual environment, which can also help on Windows systems with restricted temporary directory access:

```powershell
.\.venv\Scripts\python.exe -m pytest -v --basetemp=.venv/pytest_tmp -p no:cacheprovider
.\.venv\Scripts\python.exe -m pip check
```
