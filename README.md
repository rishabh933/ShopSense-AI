# ShopSense AI

**Can we tell whether a shopping visit will end in a purchase? And can we explain why the model thinks so?**

ShopSense AI is a student internship project about machine learning and explainable AI. It looks at one shopping visit at a time. It estimates the chance of a purchase and shows which details pushed the estimate up or down.

[Open the live dashboard](https://rishabh933.github.io/ShopSense-AI/) · [Download sample data](sample-customers.csv) · [Read the project report](REPORT.md)

## Try it in a minute

1. Open **Customers**. The dashboard picks a real historical visit that the model did not see during training. The session number is a row in the source file.
2. Look at the score and the coloured bars. **Purple** pushes the estimate up. **Orange** pushes it down. Longer bars show larger effects.
3. Click **Reveal outcome** to see whether the shopper actually bought something. The model never gets this answer as an input.
4. Click **Load real customer** for another visit, or try **Batch CSV → Try sample data** to score 50 visits at once.

## Change one thing and see what happens

Open **What-if**, choose **Engaged shopper** and click **Compare changes**. Move **Exit rate** from 1% to 18%. The estimated purchase probability falls from **50.1% to 13.3%**. All the other inputs stay the same.

![ShopSense What-if screen showing the change from 50.1% to 13.3% and the factors that influenced it](dashboard-preview.png)

Exit rate describes how often visitors end their visits on the pages this shopper viewed. The example shows how the model reacts to that information. It cannot prove what would make someone buy a product.

## How it works

1. **Learn from past visits.** We started with 12,330 shopping sessions from the [UCI Online Shoppers dataset](https://doi.org/10.24432/C5F88Q). Removing 125 identical rows left 12,205 visits.
2. **Read nine details.** The inputs are product page count, time spent on products, administrative and information page counts, bounce rate, exit rate, visitor type, month and weekend status. The answer we want to predict is called Revenue. It means yes or no, not the money spent.
3. **Estimate a score.** A Random Forest combines 120 decision trees. Each tree asks questions about the visit. The model averages their estimates.
4. **Explain the score.** SHAP starts from the model's average estimate, about 15.6%. It shows how much each detail moves that estimate for this visit. A change from 20% to 25% is five percentage points, shown as +5 pp.
5. **Check the answer.** We used 7,323 visits for training, 2,441 to choose model settings and 2,441 to test the final result.

## Why can a score below 50% say “purchase”?

Only about 16 out of 100 visits ended in a sale. The dashboard flags a possible buyer at **21%**. We chose this cutoff on validation data to balance finding buyers with avoiding false alarms. A 25% score still means the estimate is about one in four. Crossing the cutoff does not make a purchase certain.

## How well did it work?

On the 2,441 test visits, ShopSense found **229 of 382 buyers**. It missed 153 buyers and flagged 476 visits that did not end in a sale.

| Test result | Original forest | Current forest |
|---|---:|---:|
| Accuracy — share of all predictions that were right | 71.4% | 74.2% |
| Precision — share of flagged visits that bought | 31.1% | 32.5% |
| Recall — share of buyers found | 68.3% | 59.9% |
| F1 — balance between precision and recall | 42.8% | 42.1% |

The current model made 102 fewer false alarms but missed 32 more buyers. It scored highest on validation F1 among the candidate forests. The original forest had slightly better test F1. See **Models** for all eight configurations and **Insights** for the most influential inputs across the test set.

These are historical visits. Some details are only available at the end of a session. A store would need fresh data and additional testing before using this for live decisions.

## Run it on your laptop

Choose **Code → Download ZIP** on GitHub, extract the folder and open **ShopSense.html** in Chrome or Edge. The trained model is inside that file. No Python setup, internet connection or API key is needed for the offline demo.

To try your own data, follow [the CSV format](SETUP.md#csv-input). The browser processes your file locally. Leave out names, emails and other personal information.

| File | What it does |
|---|---|
| [ShopSense.html](ShopSense.html) | Complete offline dashboard |
| [train.py](train.py) | Cleans data, compares models and builds the dashboard |
| [dashboard.html](dashboard.html) and [sessions.js](sessions.js) | Interface, explanations, session replay and CSV processing |
| [app.py](app.py) | Optional Streamlit server |
| [SETUP.md](SETUP.md) | Python setup, retraining, CSV format and tests |
| [DEMO.txt](DEMO.txt) | Two-minute exhibition walkthrough |

## Credits

C. Sakar and Y. Kastro (2018), [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q), UCI Machine Learning Repository. The [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) dataset is included unchanged. The analysis removes duplicates and selects nine inputs.

Built with Python, pandas, NumPy, scikit-learn, SHAP, HTML, CSS and JavaScript. OpenAI Codex assisted with implementation, testing and documentation.
