# Data — public datasets

Both datasets are public and well-documented. The notebooks expect the files to live in this folder.

## 1. UCI Online Retail II

UK online retailer transactional data, 2009–2011. Used for RFM segmentation and k-means clustering.

**Source:** https://archive.ics.uci.edu/dataset/502/online+retail+ii

**Download:**
1. Visit the UCI page above
2. Download `online_retail_II.xlsx`
3. Save as `data/online_retail_II.xlsx`

**Schema:** `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `CustomerID`, `Country`

## 2. IBM Telco Customer Churn

7,043 telecom customers with churn labels. Used for supervised churn classification.

**Source:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn

**Download:**
1. Sign in to Kaggle
2. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv`
3. Save as `data/telco_churn.csv`

**Schema:** 21 columns including `customerID`, `gender`, `tenure`, `Contract`, `MonthlyCharges`, `TotalCharges`, `Churn`

---

## Note on file size

These data files are **not** committed to the repo. Run the download steps above before executing the notebooks. The `.gitignore` excludes `*.xlsx` and `*.csv` from commits.
