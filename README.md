# InsightHub AI

InsightHub AI is a business intelligence portfolio project for retail and e-commerce analytics. The API supports CSV upload, validation, and cleaning, with synthetic sales data for local testing. Interactive dashboards and natural language questions are planned.

## Project structure

| Directory | Purpose |
| --- | --- |
| `frontend/` | Streamlit interface and dashboard views. |
| `backend/` | FastAPI endpoints, data processing, and PostgreSQL and Gemini integrations. |
| `sample_data/` | Synthetic datasets for demonstrations and local development. |
| `tests/` | Automated tests for the application. |

The project targets Python 3.12. `requirements.txt` lists the dependencies. `.env.example` documents environment variables. The CSV upload API requires no credentials.

## Run the CSV upload API

From the project root in PowerShell, create the virtual environment if needed,
install the dependencies, and start the API:

```powershell
# Run only if you do not already have a Python 3.12 .venv.
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app
```

Open [Swagger UI](http://127.0.0.1:8000/docs), expand **POST /upload**, and
select **Try it out**. Choose `sample_data/retail_sales_invalid.csv` in the
`file` field and select **Execute**. The expected result is HTTP `200` with
27 total, 5 valid, and 22 invalid records.

The endpoint accepts a UTF-8, comma-separated CSV of up to 5 MiB in the
`multipart/form-data` field `file`. Required columns are `order_id`,
`order_date`, `product_name`, `category`, `quantity`, `unit_price`, and `region`.
The JSON response includes `total_records`, `valid_records`, `invalid_records`,
`errors` with CSV row numbers, and `preview` with up to five cleaned records.

| HTTP status | Meaning |
| --- | --- |
| `400` | Empty or malformed CSV. |
| `413` | File exceeds 5 MiB. |
| `415` | Unsupported file type. |
| `422` | Required columns or the upload field are missing. |
