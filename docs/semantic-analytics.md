# Sales semantic analytics

The AI Data Analyst translates questions into validated analysis plans. Its
semantic catalog describes stored sales fields, the order-level grain, the
meaning of selling price, supported dimensions, and the exact formula and
display unit of each measure. Neither sales rows nor database credentials are
part of the model input.

## Plan composition

Gemini generates a version 1 plan with a typed `analyze`, `clarify`, or
`unsupported` intent. The backend compiles executable steps from that contract.
The migration adapter translates existing provider outputs before compilation.
The API keeps its existing response shape. Native plan results use the
`semantic` response shape and the existing share shape where applicable.

An analysis step combines up to four catalog measures and three dimensions.
A chronological result may use one time grain. Measures
include sums, distinct counts, selling and order value averages and extrema,
and revenue or unit contribution percentages.

- Filters on different fields intersect. Multiple values for a label field
  form a union. Numeric filters support equality and ordered comparisons on
  quantity, unit selling price, and order value. Date ranges are inclusive.
- Time grains include day, month, calendar quarter, half-year, and year.
  Chronological series retain observed periods only.
- Bottom and top rankings sort by a selected measure and use a stable tie
  order. The share denominator is calculated over the entire filtered
  population before ranking or truncation. The plan distinguishes each group's
  share, the combined share of a ranking and a named region's share.
- Comparisons use two ordered periods or two labels in the same dimension.
  Absolute and percentage changes use unrounded measures. A missing cohort
  remains missing. A zero baseline has no percentage change.
- Relative dates use the calendar date supplied to the planner in UTC.
- Unusual changes compare adjacent observed periods of one measure using the
  modified median absolute deviation z-score, with an absolute threshold of
  3.5 and at least six adjacent differences. Zero dispersion and insufficient
  history are reported separately. This is descriptive, without adjustment for
  seasonality or special events.

The backend constructs parameterized SQLAlchemy statements and runs them in a
read-only PostgreSQL snapshot. Each lookup or aggregation receives the smaller
of five seconds and the remaining BI request budget. The response can report
the observed dataset date bounds and denominators from the same snapshot.
Observed bounds do not establish that every date in between has records.
Responses have at most 50 grouped rows per step and three independent steps.
A ranked semantic step has at most 20 groups. If an allowlisted semantic plan is
incomplete or inconsistent, the backend can request one correction and validates
it again before execution. Unknown operations or fields fail validation. Provider
timeouts and quota errors keep their existing behavior.

The answer, comparison values, anomaly flags and Streamlit tables and time charts
use deterministic results. Profit and costs still return `missing_data`.
The sales chat sends a short-lived continuation token bound to its Streamlit
session. The backend verifies the token and gives the planner the last executed
scopes, bounded displayed label references, and any pending clarification.
Only explicitly inherited fields carry over. New questions replace the
scope, and submitted overrides win. Users can reply to a pending clarification
by option number or exact label. Catalog aliases and bounded data lookups
resolve entity names before aggregation. Multiple matches produce a choice.
Legacy history input is accepted for API compatibility and is not sent to Gemini.
Production uses a separate backend-only `SALES_STATE_SIGNING_KEY`. A token
expires after 30 minutes. An expired analysis scope resets on the next request.
An expired pending clarification asks the user to submit the question again.
Signing authenticates the state within a session. Tokens are readable and can
be replayed by the same session until they expire, so keep them server-side.

## Diagnostics

BI errors carry a stable `X-Analysis-Code` and, where known, an
`X-Analysis-Stage` and `X-Analysis-Path`. Format, business rules, scope and
budget have separate codes. Provider quota, provider timeout, database
timeout and database availability have separate codes and messages.
`X-Analysis-Outcome` retains the existing coarse API outcome.

`Server-Timing` and the BI request log record the first Gemini call, repair,
database work and total handler time in milliseconds. The log records the
HTTP status and code without questions, results, tokens or credentials.
The frontend retains a 2-second connect and 30-second read timeout. The BI
handler uses a 28-second work deadline. Initial Gemini I/O is capped at 10
seconds, and all provider work shares a 15-second window. A single repair
needs at least 1 second in that window. The remaining 13 seconds cover the
existing pool checkout, connection allowance and database statements.
These are admission and statement limits. Synchronous checkout, network
phases and response serialization can still affect end-to-end latency.

## Evaluation

`tests/bi_evaluation.json` contains bilingual question pairs with expected plans
and numeric outcomes from a fixed 13-order fixture. `tests/test_bi_evaluation.py`
runs these through the authenticated API, mocks both the existing and version 1
Gemini responses, and checks plan fields, query results and outcome categories.
It also compares dashboard and SQL measures against independently calculated
values. The suite verifies
frontend chart and table rendering, bounded recovery, invalid combinations, and
PostgreSQL parameter binding. Its pass rate measures application behavior given
the specified model output. Follow the [BI release validation](bi-release-validation.md)
checklist for the PostgreSQL and live provider gates.
