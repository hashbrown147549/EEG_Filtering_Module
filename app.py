"""Shared entry point:  streamlit run app.py"""

import importlib

try:  # optional: load .env (e.g. MNE_DATA) before MNE is imported
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import streamlit as st

from modules import MODULES

st.set_page_config(page_title="BCI Teaching Modules", layout="wide")

names = list(MODULES)
choice = names[0] if len(names) == 1 else st.sidebar.selectbox("Module", names)
module_path, func_name = MODULES[choice].split(":")
getattr(importlib.import_module(module_path), func_name)()
