"""Build the offline dashboard from the UCI file. Run from any directory."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, average_precision_score)

ROOT = Path(__file__).resolve().parent
SEED = 42
source = ROOT / "data/online_shoppers_intention.csv"
assert hashlib.sha256(source.read_bytes()).hexdigest() == "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"
raw = pd.read_csv(source)
assert not raw.isna().any().any()
df = raw.drop_duplicates().copy()
# Exclude transaction-derived PageValues and keep inputs a presenter can change.
features = ["ProductRelated", "ProductRelated_Duration", "Administrative",
            "Informational", "BounceRates", "ExitRates", "Weekend", "VisitorType", "Month"]
months = ["Feb","Mar","May","June","Jul","Aug","Sep","Oct","Nov","Dec"]
visitors = ["Returning_Visitor","New_Visitor","Other"]
# Fixed schema, shared with the browser. Group one-hot explanations after scoring.
X = df[features[:7]].astype(float).copy()
for field, options in zip(features[7:], [visitors, months]):
    assert df[field].isin(options).all()
    for option in options:
        X[option] = (df[field] == option).astype(float)
y = df.Revenue.astype(int)
def split(x, labels, fraction):
    return train_test_split(x, labels, test_size=fraction, stratify=labels, random_state=SEED)

pool, test, yp, yt = split(X, y, .20)
train, val, yr, yv = split(pool, yp, .25)
models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500)),
    "Decision tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=35, random_state=SEED),
    "Random forest": RandomForestClassifier(n_estimators=100, max_depth=9,
                                           min_samples_leaf=10, random_state=SEED, n_jobs=2)
}

# Compare the original forest against five alternatives on validation rows only.
extended = X.copy()
extended["SecondsPerPage"] = X.ProductRelated_Duration / X.ProductRelated.clip(lower=1)
extended["PageCount"] = X.ProductRelated + X.Administrative + X.Informational
candidates = [(name,m,False) for name,m in models.items()]
for kind,cls,depth,leaf,extra in [
    ("Random forest", RandomForestClassifier, 9, 4, False),
    ("Random forest", RandomForestClassifier, 8, 12, True),
    ("Random forest", RandomForestClassifier, 9, 5, True),
    ("Extra trees", ExtraTreesClassifier, 9, 4, True),
    ("Extra trees", ExtraTreesClassifier, 9, 8, False)]:
    m = cls(n_estimators=120,max_depth=depth,min_samples_leaf=leaf,
            max_features=.5,random_state=SEED,n_jobs=2)
    candidates.append((f"{kind} · {depth}/{leaf}" + (" + features" if extra else ""),m,extra))
scores = []
for name, model, extra in candidates:
    data = extended if extra else X
    model.fit(data.loc[train.index], yr)
    p = model.predict_proba(data.loc[val.index])[:,1]
    best, threshold = max((float(f1_score(yv, p >= k/100)), k/100) for k in range(1,100))
    scores.append(dict(name=name,threshold=threshold,validation=best,extra=extra))
    print(name, best, threshold,flush=True)
# Keep a tree ensemble for the offline SHAP implementation.
winner = max(range(2,len(scores)),key=lambda i:scores[i]["validation"])
print("Selected",winner,flush=True)
forest = candidates[winner][1]
for i, (_,model,extra) in enumerate(candidates):
    data = extended if extra else X
    probs = model.predict_proba(data.loc[test.index])[:,1]
    pred = probs >= scores[i]["threshold"]
    scores[i].update(accuracy=float(accuracy_score(yt,pred)),precision=float(precision_score(yt,pred)),
        recall=float(recall_score(yt,pred)),f1=float(f1_score(yt,pred)),auc=float(roc_auc_score(yt,probs)),
        ap=float(average_precision_score(yt,probs)),matrix=confusion_matrix(yt,pred).tolist())
    if i==winner:
        prob = probs
        selected_test = data.loc[test.index]
print(scores[winner],flush=True)
test = selected_test
explainer = shap.TreeExplainer(forest, feature_perturbation="tree_path_dependent")
phi = explainer.shap_values(test)[:,:,1]
base = float(explainer.expected_value[1])
np.testing.assert_allclose(base + phi.sum(axis=1), prob, atol=1e-7)
grouped = np.column_stack([phi[:,:7], phi[:,7:10].sum(axis=1), phi[:,10:20].sum(axis=1),phi[:,20:]])
# Export only numeric tree nodes, avoiding an executable pickle.
def export_tree(estimator):
    t = estimator.tree_
    return [[int(t.feature[i]), float(t.threshold[i]), int(t.children_left[i]),
             int(t.children_right[i]), float(t.weighted_n_node_samples[i]),
             float(t.value[i,0,1] / t.value[i,0].sum())] for i in range(t.node_count)]

def summary(field, categories):
    return [[key, len(part), int(part.Revenue.sum())] for key in categories
            for part in [df[df[field] == key]]]

report = dict(winner=winner,raw=len(raw), clean=len(df), sales=int(y.sum()), missing=int(raw.isna().sum().sum()),
              split=[len(train),len(val),len(test)], scores=scores, base=base,
              importance=np.abs(grouped).mean(axis=0).tolist(),
              months=summary("Month",months), visitors=summary("VisitorType",visitors),
              ranges=df[features[:6]].max().tolist(), majority=float(1-yt.mean()))
(ROOT/"results.json").write_text(json.dumps(report,indent=2), encoding="utf8")
report["trees"] = [export_tree(tree) for tree in forest.estimators_]
# Preserve exact times and rates. Keep outcomes separate from model inputs.
holdout = df.loc[test.index,features+["Revenue"]].copy()
holdout["VisitorType"] = holdout.VisitorType.map(visitors.index)
holdout["Month"] = holdout.Month.map(months.index)
holdout["Weekend"] = holdout.Weekend.astype(int)
holdout["Revenue"] = holdout.Revenue.astype(int)
holdout.insert(0,"row",holdout.index+2)
report["records"] = holdout.values.tolist()
df.loc[test.index[:50],features].to_csv(ROOT/"sample-customers.csv",index=False)
(ROOT/"model.json").write_text(json.dumps(report,separators=(",",":")),encoding="utf8")
template = (ROOT/"dashboard.html").read_text(encoding="utf8")
(ROOT/"ShopSense.html").write_text(template.replace("/*SESSIONS*/",(ROOT/"sessions.js").read_text(encoding="utf8")).replace("/*MODEL*/null",json.dumps(report,separators=(",",":"))),encoding="utf8")
# Cross-language test cases, including all the encoded columns.
checks = [dict(x=x.tolist(), p=float(p), phi=g.tolist())
          for x,p,g in zip(test.values[:30],prob[:30],grouped[:30])]
(ROOT/"checks.json").write_text(json.dumps(checks),encoding="utf8")
print(json.dumps(scores,indent=2))

# Publish the same standalone dashboard on GitHub Pages.
site = ROOT / "docs"
site.mkdir(exist_ok=True)
(site / "index.html").write_bytes((ROOT / "ShopSense.html").read_bytes())
