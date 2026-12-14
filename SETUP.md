# ShopSense AI v2
## Explainable E-Commerce Customer Purchase Prediction System

**For the exhibition, open ShopSense.html.** It runs offline in Chrome or Edge with the model already embedded. START HERE.bat opens the same file on Windows. DEMO.txt gives a one-minute walkthrough. The optional Streamlit edition serves the same interface over localhost and adds project downloads.

### Exhibition features

- **Customers** draws a session at random from the test set without repetition until the pool resets. Session numbers identify source CSV lines, not people. Review the estimate and SHAP bars, then choose Reveal outcome. Historical labels are available locally for comparison but excluded from the prediction.
- **Batch CSV** accepts sample-customers.csv or the full original CSV, and includes a built-in 50-row sample. Choose Explain beside any result. Download results preserves row order, includes the nine model inputs, probability and cutoff in decimal units, and a prediction. Treat the full CSV only as a file-handling demo because it includes training rows.
- **What-if** retains the manual controls and the three fictional scenarios. Use Compare changes to isolate the effect of one input.
- **Insights**, **Models** and **Dataset** explain global effects, compare eight configurations and explore historical data.

### CSV input

Use sample-customers.csv as a template. Supply UTF-8, comma-separated rows with a single header line. Order does not matter. Extra columns including Revenue are ignored. A bad row stops the whole import and reports the line. One record per line, maximum 25,000 records and 8 MB.

| Header | Accepted values |
|---|---|
| ProductRelated | Whole count 0–705 |
| ProductRelated_Duration | Seconds 0–63973.52223 |
| Administrative | Whole count 0–27 |
| Informational | Whole count 0–24 |
| BounceRates, ExitRates | Each 0–0.2 as a fraction, for example 0.01 means 1% |
| Weekend | TRUE/FALSE, Yes/No or 1/0 |
| VisitorType | Returning_Visitor, New_Visitor or Other |
| Month | Feb, Mar, May, June, Jul, Aug, Sep, Oct, Nov or Dec |

Uploads are processed in the browser. Reload to clear the batch. Do not include personal information.

### What is included

- ShopSense.html contains the trained 120-tree forest, local SHAP calculation, global feature importance, evaluation, interactive controls and CSV export. This file alone is enough to demonstrate the project.
- train.py reads the original data, trains three classifiers, computes metrics and TreeSHAP, then builds ShopSense.html from dashboard.html and sessions.js. The JavaScript file handles replay, CSV validation and batch prediction. model.json contains the numeric forest and replay records. The template by itself has no model.
- data/online_shoppers_intention.csv is the unmodified source. results.json holds evaluation and descriptive statistics. checks.json holds 30 reference cases from Python.
- app.py hosts the offline edition in Streamlit. test_dashboard.py checks the browser implementation against Python and tests interactions.
- REPORT.md explains the method, findings and limitations.

### Optional Python setup on Windows

Use 64-bit Python 3.12 with the Python launcher and an internet connection for the first setup. Extract the entire folder before starting. Double-click Run Streamlit.bat. It creates a local .venv and installs requirements. If Python setup fails it opens the offline edition. Close the server with Ctrl+C. No API keys are required.

For manual setup or retraining, open PowerShell inside this folder and run each line separately.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Training overwrites the generated HTML, metrics and checks. Keep the raw CSV unchanged, including line endings. The training script verifies its SHA-256. If you edit dashboard.html or sessions.js, rerun train.py. The browser explanation routine assumes the exported schema and tree depth at most nine. Revisit the quadrature order if increasing depth.

### Optional verification

With Google Chrome installed, run the following in a second PowerShell window. The last command assumes Streamlit is running on its usual port. Use the port shown by your server.

```powershell
.\.venv\Scripts\python.exe -m pip install playwright==1.66.0
.\.venv\Scripts\python.exe test_dashboard.py
.\.venv\Scripts\python.exe test_dashboard.py http://127.0.0.1:8501
```

The first test writes preview.png to the current directory. Both tests require the local and Python results to agree within 0.0000001. Tests also cover sample sessions, a what-if change, export, a model switch, navigation and narrow-screen overflow.

### Attribution and disclosure

C. Sakar and Y. Kastro (2018), [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The modeling pipeline removes duplicates, selects inputs and encodes categories. The original CSV is included for reproducibility.

OpenAI Codex assisted with project design, implementation, training, testing and documentation. The results come from executing the supplied pipeline. Follow your institution's AI disclosure requirements and present the work as an AI-assisted academic prototype.

### GitHub Pages

The live site serves docs/index.html from the main branch. Training also updates this copy of ShopSense.html. Commit both generated files after rebuilding. The site runs predictions entirely in the browser and does not require a Streamlit server.
