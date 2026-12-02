# Sales semantic analytics

The AI Data Analyst translates questions into validated analysis plans. Its
semantic catalog describes stored sales fields, the order-level grain, the
meaning of selling price, supported dimensions, and the exact formula and
display unit of each measure. Neither sales rows nor database credentials are
part of the model input.

## Plan composition

The existing request and response contracts remain available. A semantic step
uses operation `semantic`, with label filters and the calendar scope on the
step. Its `semantic` object combines up to four catalog measures and up to
three dimensions. A chronological result may use one time grain. Measures
include sums, distinct counts, selling and order value averages and extrema,
and revenue or unit contribution percentages.

- Filters on different fields intersect. Multiple values for a label field
  form a union. Numeric filters support equality and ordered comparisons on
  quantity, unit selling price, and order value. Date ranges are inclusive.
- Time grains include day, month, calendar quarter, half-year, and year.
  Chronological series retain observed periods only.
- Bottom and top rankings sort by a selected measure and use a stable tie
  order. The share denominator is calculated over the entire filtered group
  population before ranking or truncation.
- Comparisons use two ordered periods or two labels in the same dimension.
  Absolute and percentage changes use unrounded measures. A missing cohort
  remains missing. A zero baseline has no percentage change.
- Unusual changes compare adjacent observed periods of one measure using the
  modified median absolute deviation z-score, with an absolute threshold of
  3.5 and at least six adjacent differences. Zero dispersion and insufficient
  history are reported separately. This is descriptive, without adjustment for
  seasonality or special events.

The backend constructs parameterized SQLAlchemy statements and runs them in the
existing read-only PostgreSQL snapshot with a five-second statement timeout.
Responses have at most 50 grouped rows per step and three independent steps.
A ranked semantic step has at most 20 groups. If an allowlisted semantic plan is
incomplete or inconsistent, the backend can request one correction and validates
it again before execution. Unknown operations or fields fail validation. Provider
timeouts and quota errors keep their existing behavior.

The answer, comparison values, anomaly flags and Streamlit tables and time charts
use deterministic results. Profit and costs still return `missing_data`.
The model interprets bounded prior user questions for follow-ups. The application
does not use assistant prose as evidence.

## Evaluation

`tests/bi_evaluation.json` contains bilingual question pairs with expected plans
and numeric outcomes from a fixed 13-order fixture. `tests/test_bi_evaluation.py`
runs these through the authenticated API, mocks the Gemini structured response,
and checks plan fields, query results and outcome categories. The suite verifies
frontend chart and table rendering, bounded recovery, invalid combinations, and
PostgreSQL parameter binding. Its pass rate measures application behavior given
the specified model output. Live paraphrase accuracy requires live model sampling.
