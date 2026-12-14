# ShopSense AI v2
## Explainable E-Commerce Customer Purchase Prediction System

### Research question

Can browsing behaviour identify shopping sessions associated with a purchase, and can we show why two sessions receive different scores? The intended audience is an e-commerce analyst exploring historical behaviour. The prediction unit is one visit. The model does not identify a person or estimate the amount they will spend.

### Data and exploration

The UCI dataset contains 12,330 sessions and 17 candidate inputs. The Boolean Revenue field is the label. There were no missing values. Removing 125 exact duplicate rows left 12,205 sessions, including 1,908 purchases (15.6%). Identical records may represent separate visits, so deduplication slightly changes the class mixture.

| Visitor group | Sessions | Purchases | Observed rate |
|---|---:|---:|---:|
| Returning | 10,431 | 1,470 | 14.1% |
| New | 1,693 | 422 | 24.9% |
| Other | 81 | 16 | 19.8% |

November recorded 760 purchases across 2,982 visits (25.5%). February recorded 3 across 181 (1.7%). These descriptive numbers cover the cleaned file. Month and visitor type can reflect marketing campaigns and traffic mix. The dataset contains ten months, with January and April absent.

### Inputs and preprocessing

| Control | Interpretation |
|---|---|
| Product pages | Count of product-related pages |
| Product time | Total time on those pages, entered in minutes and converted to seconds |
| Admin pages | Count of administrative pages, such as account pages |
| Info pages | Count of informational pages |
| Bounce rate | Average bounce rate of pages visited, entered as a percentage |
| Exit rate | Average exit rate of pages visited, entered as a percentage |
| Weekend | Saturday or Sunday indicator |
| Visitor type | Returning, new or other |
| Month | One of ten recorded months |

The last two fields are one-hot encoded into thirteen binary columns, giving twenty numeric inputs overall. Training uses the full observed numeric range. The sliders focus on ordinary demonstration values. Bounce and exit rates are aggregate page statistics, not a prediction of whether this particular visitor will leave. The interface keeps bounce rate at or below exit rate for the demonstration.

PageValues is omitted as a precaution because transaction-derived information could be unavailable when scoring. Device, region, traffic codes, special-day proximity and two additional durations are omitted to keep the example understandable. The model still uses session totals. It has not been evaluated as an early warning system during an unfinished visit.

### Experiment

Two stratified splits with seed 42 yielded 7,323 training, 2,441 validation and 2,441 test rows. Only the training rows were used to fit model parameters and the logistic regression scaler. A decision tree uses at most six levels and a minimum of 35 observations per leaf. We compared the v1 forest, three tuned Random Forest variants and two Extra Trees ensembles alongside the logistic and single-tree baselines. Three variants also tested average product seconds per page and total page count. The selected model uses the original nine fields, 120 trees, maximum depth nine and a minimum of four observations per leaf. Each split considers half of the encoded features.

For each candidate, thresholds from 1% through 99% were compared on validation F1 with ties resolved toward the higher threshold. We selected the highest validation F1 among the tree ensembles compatible with offline SHAP. The winning configuration achieved 0.431 at 21%, compared with 0.416 at 19% for v1. The test rows were excluded from fitting and selection. They were previously used to assess v1, so this comparison is not a fresh independent replication.

### Held-out results

| Model | Cutoff | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 19% | 69.7% | 28.8% | 63.6% | 0.397 | 0.745 |
| Decision tree | 21% | 72.3% | 30.3% | 59.2% | 0.401 | 0.747 |
| Forest v1 | 19% | 71.4% | 31.1% | 68.3% | 0.428 | 0.782 |
| Forest v2 | 21% | 74.2% | 32.5% | 59.9% | 0.421 | 0.780 |

| Random forest v2 | Predicted no | Predicted purchase |
|---|---:|---:|
| Actual no | 1,583 | 476 |
| Actual purchase | 153 | 229 |

See Models and results.json for all eight candidates. Always predicting no purchase yields 84.4% accuracy and zero recall. V2 flagged 705 sessions and identified 229 of 382 buyers. Compared with v1, v2 raised 102 fewer false alarms but missed 32 more purchases. The validation advantage did not carry over to test F1. If finding as many buyers as possible is the priority, v1 had better recall here.

### Explaining a prediction

The positive-class forest baseline is 15.65%. TreeSHAP allocates the difference between this baseline and a session's model output across the inputs. Signed values add up to the probability change before rounding. We sum indicators belonging to the same original field so the presenter sees nine bars. For global importance we average the absolute grouped effect over all 2,441 test sessions. Exit rate (5.38 percentage points), product time (3.97) and month (3.35) have the largest average effects.

Python SHAP computes the reference results with tree-path-dependent weighting. The offline browser evaluates the same trees. For hidden features it weights branches by training counts. For known features it follows the session's path. The browser integrates each feature's marginal contribution over possible reveal probabilities with five-point Gaussian quadrature. This is exact for these shallow trees up to floating-point rounding. Thirty reference sessions check all nine effects and the forest probability against Python. The Python pipeline also verifies additivity across the whole test set.

For the Engaged shopper preset the score is 50.1%. Raising exit rate from 1% to 18% alone lowers it to 13.3%. This crosses the 21% cutoff. Switching to Quick visit changes several inputs and produces a score near zero. These are fictional inputs scored by the real model.

### Limitations and next experiment

A single random split does not show how the model performs in a future season or on another store. Probabilities are estimates from tree leaves and have not been separately calibrated. Related features can share explanatory credit. SHAP explains model behaviour and cannot establish causation. A stronger follow-up would capture features at a fixed time during each visit, train on earlier months, evaluate on later traffic and compare threshold costs and calibration before running a controlled intervention.

### Sources and assistance

- C. Sakar and Y. Kastro (2018), [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- S. Lundberg and S. Lee (2017), A Unified Approach to Interpreting Model Predictions, NeurIPS.
- OpenAI Codex assisted with design, coding, model training, validation and writing. All numeric model results were produced by train.py or the exported forest.

