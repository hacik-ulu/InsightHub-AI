"""Keep the private dataset credential in the current Streamlit session."""

from time import time

import streamlit as st

DATASET_KEY = "sales_dataset"
REPORT_KEY = "data_quality_report"
SALES_SESSION_KEY = "analyst_sales_session"


def reset_sales_dataset() -> None:
    for key in (DATASET_KEY, REPORT_KEY, SALES_SESSION_KEY, "analyst_chat_history"):
        st.session_state.pop(key, None)


def active_dataset() -> str | None:
    credential = st.session_state.get(DATASET_KEY)
    if credential:
        token, expires_at = credential
        if expires_at > time():
            return token
        reset_sales_dataset()
    return None
