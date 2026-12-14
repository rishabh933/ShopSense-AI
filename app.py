"""Host the same offline, self-contained predictor in Streamlit."""
from pathlib import Path
import streamlit as st

root = Path(__file__).resolve().parent
st.set_page_config(page_title="ShopSense AI v2", layout="wide", initial_sidebar_state="collapsed")
st.html("""<style>
[data-testid="stMainBlockContainer"]{padding:0;max-width:none}
[data-testid="stHeader"]{display:none}
</style>""")
st.iframe(root / "ShopSense.html", height="content", alt="ShopSense AI interactive predictor")
with st.expander("Project files and evaluation data"):
    st.write("The offline edition contains the trained model and runs locally in a browser.")
    for file in ["ShopSense.html", "results.json", "sample-customers.csv", "data/online_shoppers_intention.csv"]:
        st.download_button("Download " + Path(file).name, (root/file).read_bytes(), Path(file).name)
