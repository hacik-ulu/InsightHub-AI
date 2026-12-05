"""Keep the private dataset credential in the current Streamlit session."""

from time import time

import streamlit as st
from streamlit.runtime.memory_uploaded_file_manager import MemoryUploadedFileManager
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.runtime.uploaded_file_manager import UploadedFile

DATASET_KEY = "sales_dataset"
REPORT_KEY = "data_quality_report"
SALES_SESSION_KEY = "analyst_sales_session"
UPLOAD_VERSION_KEY = "sales_upload_version"


def sales_upload_key() -> str:
    return f"sales_csv_{st.session_state.get(UPLOAD_VERSION_KEY, 0)}"


def reset_sales_dataset() -> None:
    file = st.session_state.pop(sales_upload_key(), None)
    if isinstance(file, UploadedFile):
        context = get_script_run_ctx()
        if context and isinstance(context.uploaded_file_mgr, MemoryUploadedFileManager):
            context.uploaded_file_mgr.remove_file(context.session_id, file.file_id)
    st.session_state[UPLOAD_VERSION_KEY] = st.session_state.get(UPLOAD_VERSION_KEY, 0) + 1
    for key in (DATASET_KEY, REPORT_KEY, SALES_SESSION_KEY, "analyst_chat_history", "analyst_chat_input"):
        st.session_state.pop(key, None)


def active_dataset() -> str | None:
    credential = st.session_state.get(DATASET_KEY)
    if credential:
        token, expires_at = credential
        if expires_at > time():
            return token
        reset_sales_dataset()
    return None
