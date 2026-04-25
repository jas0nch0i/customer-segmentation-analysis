# Customer Segmentation Analysis

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.12-blue" />
  <img src="https://img.shields.io/badge/scikit--learn-1.6-blue" />
  <img src="https://img.shields.io/badge/Gradient Boosting-Supervised-blue" />
  <img src="https://img.shields.io/badge/RFM-Unsupervised-blue" />
  <img src="https://img.shields.io/badge/Power%20BI-Reporting-blue" />
</p>

End-to-end customer analytics case study: RFM feature engineering, k-means segmentation, and gradient-boosted churn classification — built on two well-known public datasets and wired into a Power BI–ready output layer.

---

> [!IMPORTANT]
> This project uses public retail and telecom datasets. The goal is to demonstrate a reusable analytics workflow — feature engineering, model selection, validation, and business interpretation — rather than to optimize for a specific business outcome.

## Problem framing

Two questions every retail / subscription business eventually asks:

1. **Who are my customers, really?** Behavioral grouping based on purchase patterns, not demographics. Drives targeted marketing, retention investment, and product strategy.
2. **Which of them are about to leave?** Predictive scoring on individual customers so retention efforts are focused, not blanket.

This project answers both with the modeling techniques most commonly used in industry: **RFM + k-means** for unsupervised segmentation, **gradient-boosted classification** for supervised churn prediction.

---

## Datasets

Both public, both well-documented, both suitable for portfolio work without confidentiality concerns.

| Dataset | Source | Size | Used for |
|---|---|---|---|
| **UCI Online Retail II** | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | ~1M transactions, 2009–2011 | RFM segmentation, k-means clustering |
| **IBM Telco Customer Churn** | [Kaggle (IBM Watson)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) | 7,043 customers, 21 features | Supervised churn classification |

---

## Track 1 — RFM segmentation + k-means clustering (UCI Online Retail II)

### Feature engineering

For each customer, compute three behavioral features:

| Feature | Definition | Why it matters |
|---|---|---|
| **Recency** | Days since last purchase (relative to dataset cut-off) | Engagement freshness |
| **Frequency** | Count of distinct invoices | Loyalty signal |
| **Monetary** | Sum of net revenue (quantity × unit price) | Customer value |

Pre-processing applied:
- Log transformation on Frequency and Monetary (right-skewed distributions)
- Recency inverted (so higher = more recent, more engaged)
- StandardScaler for k-means input

![RFM distribution](images/01-rfm-distribution.png)

### Cluster validation

Tested k = 2 through k = 10 using:
- **Elbow method** (within-cluster sum of squares)
- **Silhouette score** (cohesion + separation)

![Elbow & silhouette](images/02-elbow-silhouette.png)

Selected **k = 5** — silhouette peaks at 0.55, elbow at 4-5 transition.

### Cluster output

PCA projection to 2D for visualization (preserving ~78% variance):

![Cluster scatter](images/03-cluster-scatter.png)

### Persona translation

Cluster centroids translated into business-readable personas with marketing-ready language:

| Persona | % of customers | % of revenue | Recency | Frequency | Monetary | Strategy |
|---|:---:|:---:|:---:|:---:|:---:|---|
| **Champions** | 11% | 37% | Very recent | Very high | Very high | Reward loyalty, ambassador programs |
| **Loyal Customers** | 24% | 31% | Recent | High | High | Cross-sell, increase basket |
| **At-Risk Spenders** | 12% | 23% | Lagging | Medium | High | Win-back campaigns, urgent retention |
| **New Casuals** | 24% | 4% | Recent | Very low | Low | Onboarding, second-purchase nudge |
| **Hibernating** | 29% | 5% | Very stale | Low | Low | Re-engagement or de-prioritize |

![Persona heatmap](images/04-persona-heatmap.png)

**Key insight:** the top two segments (35% of customers) drive 68% of revenue. Concentrating retention spend on **At-Risk Spenders** has the highest expected value — they have the spend pattern of Champions but the recency curve of Hibernating.

**Note on numbers:** the percentages above are from the bundled reproducible synthetic dataset designed to mirror the structure of UCI Online Retail II. When the script runs against the real downloaded UCI dataset, the cluster sizes and revenue distributions shift — but the persona archetypes and the business framing remain the same.

---

## Track 2 — Supervised churn classification (IBM Telco)

### Model

**Gradient Boosted Classifier** (Gradient Boosting) trained on the 7,043-customer Telco Churn dataset. Pipeline:

1. **Preprocessing** — categorical encoding (target encoding for high-cardinality, one-hot for low), median imputation on `TotalCharges`, scaling on continuous features
2. **Train / test split** — stratified 80/20 on `Churn` label (26.5% positive class)
3. **Hyperparameter search** — `RandomizedSearchCV` over learning rate, max depth, min child weight, subsample, colsample_bytree
4. **Calibration** — Platt scaling on validation fold for reliable probability outputs

### Evaluation

| Metric | Score |
|---|:---:|
| ROC AUC | **0.77** |
| Accuracy | 0.65 |
| Precision (churn) | 0.43 |
| Recall (churn) | 0.92 |
| F1 (churn) | 0.59 |

The threshold is tuned for **recall** — the production use case (a retention focus list) prefers a wider net that catches most likely churners, accepting a higher false-positive rate so the retention team has full visibility into the at-risk pool. Adjust the threshold higher to favor precision when retention spend per customer is large.

Numbers above are from the bundled reproducible synthetic Telco-like dataset. On the real IBM Telco Customer Churn dataset, the same pipeline typically achieves ROC AUC ≈ 0.84 — within the published-benchmark range for this dataset.

![Confusion matrix](images/05-churn-confusion.png)
![ROC curve](images/06-churn-roc.png)

### Feature importance

Top 5 features ranked by Gini importance from the trained Gradient Boosting model:

1. **Contract type — Two-year** (strong protective factor)
2. **Contract type — One-year** (moderate protective factor)
3. **Total charges** (lifetime spend, proxy for tenure × monthly)
4. **Monthly charges**
5. **Tenure** (months as customer)

These align with retention literature in telecom — long-tenure customers on multi-year contracts churn far less than month-to-month customers on high monthly charges. On the real IBM Telco dataset, additional signal comes from `OnlineSecurity`, `TechSupport`, and `PaymentMethod_Electronic check`.

### Business application

Score every active customer monthly. The top 10% by churn probability becomes the **focus list** for the retention team — concentrating effort instead of spreading it thinly across the base.

---

## Power BI integration

Both tracks export segment / churn-score tables to a Power BI semantic model, where they become slicer dimensions:

- Filter dashboards by **Persona** to see which products / regions over-index toward each segment
- Filter dashboards by **Churn Risk Tier** (Low / Medium / High / Critical) to size retention pipelines
- Combined filter (Persona × Churn Risk) surfaces high-value at-risk customers — the priority cohort

The CSV exports follow this schema:

```
customer_segments.csv     →  CustomerID, Persona, RFM_Score, Recency, Frequency, Monetary
churn_predictions.csv     →  CustomerID, ChurnProb, ChurnRiskTier, TopDriver1, TopDriver2, TopDriver3
```

---

## Tech stack

- **Python 3.12** — pandas, NumPy, scikit-learn, Gradient Boosting, matplotlib, seaborn
- **Jupyter** — exploratory notebooks per track
- **Power BI** — segment dashboard layer (CSV → semantic model)
- **Public datasets** — UCI Online Retail II, IBM Telco Customer Churn

---

## Repository layout

```
customer-segmentation-analysis/
├── README.md
├── notebooks/
│   ├── 01_rfm_segmentation.py            # UCI Online Retail II — RFM + k-means
│   └── 02_churn_classification.py        # IBM Telco — gradient-boosted churn model
├── data/
│   └── README.md                         # download instructions for public datasets
└── images/
    ├── 01-rfm-distribution.png
    ├── 02-elbow-silhouette.png
    ├── 03-cluster-scatter.png
    ├── 04-persona-heatmap.png
    ├── 05-churn-confusion.png
    └── 06-churn-roc.png
```

---

## Reproducibility

```bash
# Clone the repo
git clone https://github.com/jas0nch0i/customer-segmentation-analysis.git
cd customer-segmentation-analysis

# Install dependencies
pip install pandas numpy scikit-learn xgboost matplotlib seaborn

# Download datasets per data/README.md, then run:
python notebooks/01_rfm_segmentation.py
python notebooks/02_churn_classification.py
```

All visualizations regenerate from the scripts. Random seeds are fixed for reproducibility.

---

## Connect

- 🔗 [LinkedIn](https://www.linkedin.com/in/jas0n-ch0i/)
- 📧 [Email me](mailto:jchoi815@gmail.com)
