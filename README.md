# InsightHub AI

InsightHub AI is a business intelligence workspace for retail and e-commerce sales. The Streamlit dashboard uses a FastAPI backend to validate sales CSVs, preview cleaned records, and visualize sales performance. Synthetic datasets are included for local testing.

- **Data Quality** shows record counts, a quality score, row-level validation errors, and up to five cleaned records.
- **Sales Analytics** reuses the most recent analysis in the current Streamlit session. It shows total revenue, orders, units sold, average order value, and interactive charts by month, category, region, and top product. All sales metrics use the full cleaned dataset and monetary values use TRY.
- The sidebar shows the API connection status. **AI Data Analyst** is a placeholder for a future feature.

## Project structure

| Directory | Purpose |
| --- | --- |
| `frontend/` | Streamlit pages, shared interface components, and the API client. |
| `backend/` | FastAPI endpoints, CSV validation and cleaning, and sales aggregation. |
| `sample_data/` | Synthetic datasets for demonstrations and local development. |
| `tests/` | Automated tests for the application. |

The project targets Python 3.12. `requirements.txt` lists the dependencies. `.env.example` documents environment variables. The CSV upload API requires no credentials.

## Run locally on Windows

From the project root in PowerShell, create a Python 3.12 virtual environment if needed and install the dependencies:

```powershell
# Run only if you do not already have a Python 3.12 .venv.
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start FastAPI in one terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app
```

Start Streamlit in a second terminal from the same project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

Open [the Streamlit workspace](http://localhost:8501). In **Data Quality**, choose `sample_data/retail_sales_invalid.csv` and click **Analyze Data**. The example contains 27 total, 5 valid, and 22 invalid records. Open **Sales Analytics** to explore the valid sales from the same upload. The clean example, `sample_data/retail_sales.csv`, contains 500 valid records.

Streamlit uses `http://127.0.0.1:8000` by default. Set `$env:API_BASE_URL` in the Streamlit terminal before starting it if FastAPI is listening at a different address.

## CSV upload API

Open [Swagger UI](http://127.0.0.1:8000/docs), expand **POST /upload**, and
select **Try it out**. Choose `sample_data/retail_sales_invalid.csv` in the
`file` field and select **Execute**. The expected result is HTTP `200` with
27 total, 5 valid, and 22 invalid records.

The endpoint accepts a UTF-8, comma-separated CSV of up to 5 MiB in the
`multipart/form-data` field `file`. Required columns are `order_id`,
`order_date`, `product_name`, `category`, `quantity`, `unit_price`, and `region`.
The JSON response includes `total_records`, `valid_records`, `invalid_records`,
`errors` with CSV row numbers, `preview` with up to five cleaned records, and
`analytics` with TRY totals and revenue breakdowns for the full cleaned dataset.

| HTTP status | Meaning |
| --- | --- |
| `400` | Empty or malformed CSV. |
| `413` | File exceeds 5 MiB. |
| `415` | Unsupported file type. |
| `422` | Required columns or the upload field are missing. |

## Tests

Run the suite from the project root. The command keeps temporary test files inside the ignored virtual environment, which can also help on Windows systems with restricted temporary directory access:

```powershell
.\.venv\Scripts\python.exe -m pytest -v --basetemp=.venv/pytest_tmp -p no:cacheprovider
.\.venv\Scripts\python.exe -m pip check
```
