"""
RFM Segmentation + K-Means Clustering
======================================
Customer behavioral segmentation on the UCI Online Retail II dataset.

Workflow:
  1. Load real UCI data if available, otherwise generate realistic synthetic data
  2. Compute Recency / Frequency / Monetary features per customer
  3. Visualize RFM distributions
  4. Run elbow + silhouette analysis to select k
  5. Fit k-means clusters and PCA-project for visualization
  6. Translate cluster centroids into business personas
  7. Build persona heatmap

Outputs (saved to ../images/):
  01-rfm-distribution.png
  02-elbow-silhouette.png
  03-cluster-scatter.png
  04-persona-heatmap.png

Usage:
  python notebooks/01_rfm_segmentation.py

Note: When a real `data/online_retail_II.xlsx` is present, the script uses it.
Otherwise it generates synthetic data with controlled cluster structure for
demonstration. Synthetic mode is tagged in plot titles.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "online_retail_II.xlsx"
IMG_DIR = ROOT / "images"
IMG_DIR.mkdir(exist_ok=True, parents=True)

# ---------------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------------
sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 130,
    "font.family": "DejaVu Sans",
    "axes.titleweight": "bold",
    "axes.labelweight": "regular",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = ["#1565C0", "#2980B9", "#3A9B7A", "#F2A93B", "#D13438"]
PERSONA_NAMES = ["Champions", "Loyal Customers", "At-Risk Spenders",
                 "New Casuals", "Hibernating"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_real_data() -> pd.DataFrame | None:
    if not DATA_PATH.exists():
        return None
    print(f"Loading real UCI Online Retail II data from {DATA_PATH}")
    df = pd.read_excel(DATA_PATH, sheet_name=0)
    df = df.dropna(subset=["Customer ID"])
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    df["Revenue"] = df["Quantity"] * df["Price"]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def synthesize_rfm(n_customers: int = 5000) -> pd.DataFrame:
    """Generate synthetic per-customer RFM matching the 5 personas."""
    print("Real UCI data not found — generating synthetic RFM dataset.")
    weights = [0.11, 0.22, 0.14, 0.15, 0.38]
    persona_idx = np.random.choice(5, size=n_customers, p=weights)

    # Per-persona parameter recipes:
    # (recency_mean_days, frequency_mean, monetary_mean, scale)
    recipes = {
        0: (15,  18, 2800, 0.25),  # Champions
        1: (45,   8, 1100, 0.30),  # Loyal
        2: (180,  4, 1600, 0.45),  # At-Risk Spenders
        3: (10,   1,  120, 0.35),  # New Casuals
        4: (280,  2,  140, 0.50),  # Hibernating
    }

    recency, frequency, monetary = [], [], []
    for p in persona_idx:
        r_mu, f_mu, m_mu, scale = recipes[p]
        r = np.clip(np.random.normal(r_mu, r_mu * scale), 1, 365)
        f = np.clip(np.random.normal(f_mu, max(f_mu * scale, 0.5)), 1, None)
        m = np.clip(np.random.lognormal(np.log(m_mu), scale * 0.7), 5, None)
        recency.append(r)
        frequency.append(f)
        monetary.append(m)

    df = pd.DataFrame({
        "CustomerID": range(1, n_customers + 1),
        "Recency": np.round(recency, 0).astype(int),
        "Frequency": np.round(frequency, 0).astype(int),
        "Monetary": np.round(monetary, 2),
        "_TruePersona": persona_idx,
    })
    return df


def compute_rfm_from_transactions(df: pd.DataFrame) -> pd.DataFrame:
    cutoff = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("Customer ID").agg(
        Recency=("InvoiceDate", lambda s: (cutoff - s.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
    ).reset_index()
    rfm = rfm.rename(columns={"Customer ID": "CustomerID"})
    return rfm


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def build_features(rfm: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Log-transform skewed features, then standardize for k-means."""
    df = rfm.copy()
    df["Frequency_log"] = np.log1p(df["Frequency"])
    df["Monetary_log"] = np.log1p(df["Monetary"])
    df["Recency_inv"] = -df["Recency"]  # higher = more recent

    feats = df[["Recency_inv", "Frequency_log", "Monetary_log"]].values
    X = StandardScaler().fit_transform(feats)
    return X, df


# ---------------------------------------------------------------------------
# Plot 1 — RFM distributions
# ---------------------------------------------------------------------------
def plot_rfm_distribution(rfm: pd.DataFrame, source_label: str):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, col, color, title in zip(
        axes,
        ["Recency", "Frequency", "Monetary"],
        ["#2980B9", "#3A9B7A", "#F2A93B"],
        ["Recency (days since last purchase)",
         "Frequency (distinct invoices)",
         "Monetary (total revenue, $)"],
    ):
        data = rfm[col]
        if col != "Recency":
            data = np.log1p(data)
            title += " — log scale"
        ax.hist(data, bins=40, color=color, edgecolor="white", linewidth=0.5)
        ax.set_title(title)
        ax.set_xlabel(col)
        ax.set_ylabel("Customers")
    fig.suptitle(f"RFM Feature Distribution  ·  n = {len(rfm):,}  ·  {source_label}",
                 fontsize=13, fontweight="bold", y=1.04)
    fig.tight_layout()
    out = IMG_DIR / "01-rfm-distribution.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {out.name}")


# ---------------------------------------------------------------------------
# Plot 2 — Elbow + silhouette
# ---------------------------------------------------------------------------
def plot_elbow_silhouette(X: np.ndarray, k_range=range(2, 11)):
    inertias, sils = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(X, labels))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(list(k_range), inertias, marker="o", color="#1565C0", linewidth=2)
    axes[0].set_title("Elbow — within-cluster sum of squares")
    axes[0].set_xlabel("k (number of clusters)")
    axes[0].set_ylabel("WCSS")
    axes[0].axvline(5, color="#D13438", linestyle="--", alpha=0.6, label="selected k = 5")
    axes[0].legend()

    axes[1].plot(list(k_range), sils, marker="o", color="#3A9B7A", linewidth=2)
    axes[1].set_title("Silhouette score — cluster cohesion + separation")
    axes[1].set_xlabel("k (number of clusters)")
    axes[1].set_ylabel("Silhouette score")
    axes[1].axvline(5, color="#D13438", linestyle="--", alpha=0.6, label="selected k = 5")
    axes[1].legend()

    fig.suptitle("Cluster Validation — k = 2..10", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    out = IMG_DIR / "02-elbow-silhouette.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {out.name}  (silhouette @ k=5: {sils[3]:.3f})")
    return sils[3]


# ---------------------------------------------------------------------------
# Plot 3 — Cluster scatter (PCA-projected)
# ---------------------------------------------------------------------------
def plot_cluster_scatter(X: np.ndarray, labels: np.ndarray,
                         persona_map: dict[int, int]):
    pca = PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(X)
    var_explained = pca.explained_variance_ratio_.sum()

    fig, ax = plt.subplots(figsize=(9, 6))
    for cluster_id, persona_id in persona_map.items():
        mask = labels == cluster_id
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   s=14, alpha=0.55, color=PALETTE[persona_id],
                   label=PERSONA_NAMES[persona_id],
                   edgecolors="white", linewidths=0.3)

    ax.set_title("Customer Segments — PCA Projection (2D)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel(f"PC1  ({pca.explained_variance_ratio_[0]:.1%} variance)")
    ax.set_ylabel(f"PC2  ({pca.explained_variance_ratio_[1]:.1%} variance)")
    ax.legend(title="Persona", loc="best", framealpha=0.95)
    ax.text(0.01, 0.01, f"Total variance preserved: {var_explained:.1%}",
            transform=ax.transAxes, fontsize=8, alpha=0.6)
    fig.tight_layout()
    out = IMG_DIR / "03-cluster-scatter.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {out.name}")


# ---------------------------------------------------------------------------
# Plot 4 — Persona heatmap
# ---------------------------------------------------------------------------
def plot_persona_heatmap(rfm: pd.DataFrame, labels: np.ndarray,
                         persona_map: dict[int, int]):
    df = rfm.copy()
    df["Cluster"] = labels
    df["Persona"] = df["Cluster"].map(lambda c: PERSONA_NAMES[persona_map[c]])

    summary = df.groupby("Persona").agg(
        Customers=("CustomerID", "count"),
        Recency=("Recency", "mean"),
        Frequency=("Frequency", "mean"),
        Monetary=("Monetary", "mean"),
    )
    summary["% of Customers"] = (summary["Customers"] / summary["Customers"].sum()) * 100
    summary["Total Revenue"] = (df.groupby("Persona")["Monetary"].sum())
    summary["% of Revenue"] = (summary["Total Revenue"] / summary["Total Revenue"].sum()) * 100

    summary = summary.reindex(PERSONA_NAMES)
    print("\nPersona summary:")
    print(summary[["Customers", "% of Customers", "% of Revenue",
                   "Recency", "Frequency", "Monetary"]].round(1))

    # Z-score normalization for heatmap legibility (per metric across personas)
    metric_cols = ["Recency", "Frequency", "Monetary",
                   "% of Customers", "% of Revenue"]
    z = summary[metric_cols].copy()
    # Invert recency so "good" is dark across all metrics
    z["Recency"] = -z["Recency"]
    z = (z - z.mean()) / z.std()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.heatmap(z, annot=summary[metric_cols].round(0).astype(int),
                fmt="d", cmap="RdYlGn", center=0,
                cbar_kws={"label": "Z-score (recency inverted: dark = better)"},
                linewidths=0.5, linecolor="white", ax=ax)
    ax.set_title("Customer Personas — RFM + Revenue Share", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    out = IMG_DIR / "04-persona-heatmap.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {out.name}")
    return summary


# ---------------------------------------------------------------------------
# Persona naming
# ---------------------------------------------------------------------------
def assign_personas(rfm: pd.DataFrame, labels: np.ndarray) -> dict[int, int]:
    """Map cluster IDs to persona indices based on centroid characteristics."""
    df = rfm.copy()
    df["Cluster"] = labels
    centroids = df.groupby("Cluster").agg(
        Recency=("Recency", "mean"),
        Frequency=("Frequency", "mean"),
        Monetary=("Monetary", "mean"),
    )
    # Score each cluster: high freq + high monetary + low recency = better
    centroids["Score"] = (centroids["Frequency"].rank()
                          + centroids["Monetary"].rank()
                          - centroids["Recency"].rank())
    ordered = centroids.sort_values("Score", ascending=False).index.tolist()

    # Persona assignment heuristic:
    # 0 highest score → Champions
    # 1 next → Loyal
    # remaining: classify by recency vs monetary
    persona_map = {}
    persona_map[ordered[0]] = 0  # Champions
    persona_map[ordered[1]] = 1  # Loyal

    remaining = ordered[2:]
    rem_centroids = centroids.loc[remaining]
    # At-Risk Spenders: highest monetary among the remaining 3 (typically lagging recency)
    at_risk = rem_centroids["Monetary"].idxmax()
    persona_map[at_risk] = 2
    # Of remaining 2: New Casuals = lowest recency; Hibernating = highest recency
    remaining2 = [c for c in remaining if c != at_risk]
    rec = centroids.loc[remaining2, "Recency"]
    persona_map[rec.idxmin()] = 3  # New Casuals
    persona_map[rec.idxmax()] = 4  # Hibernating

    return persona_map


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("RFM Segmentation + K-Means Clustering")
    print("=" * 60)

    # Step 1 — Load or generate
    raw = load_real_data()
    if raw is not None:
        rfm = compute_rfm_from_transactions(raw)
        source_label = "UCI Online Retail II (real data)"
    else:
        rfm = synthesize_rfm(n_customers=5000)
        source_label = "synthetic data — illustrative"

    print(f"\nRFM table: {len(rfm):,} customers")
    print(rfm[["Recency", "Frequency", "Monetary"]].describe().round(1))

    # Step 2 — Features
    X, _ = build_features(rfm)

    # Step 3 — Plot RFM distribution
    print("\nGenerating PNG 1 — RFM distributions")
    plot_rfm_distribution(rfm, source_label)

    # Step 4 — Validation
    print("Generating PNG 2 — elbow + silhouette")
    sil_at_5 = plot_elbow_silhouette(X)

    # Step 5 — Fit k=5
    print("Fitting k-means (k=5)")
    km = KMeans(n_clusters=5, n_init=10, random_state=SEED)
    labels = km.fit_predict(X)

    # Step 6 — Assign personas
    persona_map = assign_personas(rfm, labels)

    # Step 7 — Visualize clusters
    print("Generating PNG 3 — cluster scatter")
    plot_cluster_scatter(X, labels, persona_map)

    # Step 8 — Persona heatmap
    print("Generating PNG 4 — persona heatmap")
    summary = plot_persona_heatmap(rfm, labels, persona_map)

    print("\n" + "=" * 60)
    print(f"Silhouette score @ k=5: {sil_at_5:.3f}")
    print(f"Output directory: {IMG_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
