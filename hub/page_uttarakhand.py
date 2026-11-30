import streamlit as st

from hub.state_runner import run_state_app

# The rebuilt Objective 3 (100 L plant at 175 L/day) is a results dashboard; the interactive replay / live portal belongs to the
# archived 50 L study and stays one click away.
VIEWS = {"Rebuilt O3 results (100 L, 175 L/day)": "uttarakhand",
         "Interactive portal (archived 50 L study)": "uttarakhand_50L"}
view = st.sidebar.radio("Uttarakhand view", list(VIEWS), key="_hub_uttarakhand_view")
run_state_app(VIEWS[view])
