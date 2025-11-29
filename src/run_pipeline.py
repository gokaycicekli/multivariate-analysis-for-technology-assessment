# src/run_pipeline.py
# End-to-end chapter-style pipeline for WIPO GII 2025 pillars (CC-BY-4.0)
# Uses CSV filename: gii2025_pillars.csv (data/raw preferred, root fallback)

from pathlib import Path
import re

import pandas as pd

# ----------------------------
# Paths
# ----------------------------
ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "outputs"
OUTDIR.mkdir(exist_ok=True)

DATA_CSV = ROOT / "data" / "raw" / "gii2025_pillars.csv"
if not DATA_CSV.exists():
    DATA_CSV = ROOT / "gii2025_pillars.csv"

if not DATA_CSV.exists():
    raise FileNotFoundError(
        "CSV not found.\nLooked for:\n"
        f"- {ROOT / 'data' / 'raw' / 'gii2025_pillars.csv'}\n"
        f"- {ROOT / 'gii2025_pillars.csv'}"
    )

# ----------------------------
# Expected schema (canonical names used in chapter)
# ----------------------------
expected = [
    "Country",
    "Institutions",
    "Human_Capital_Research",
    "Infrastructure",
    "Market_Sophistication",
    "Business_Sophistication",
    "Knowledge_Technology_Outputs",
    "Creative_Outputs",
]

def norm(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[^\w]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s

ALIASES = {
    "Country": ["country", "economy", "economy_name", "name"],
    "Institutions": ["institutions", "institution"],
    "Human_Capital_Research": ["human_capital_research", "human_capital_and_research"],
    "Infrastructure": ["infrastructure"],
    "Market_Sophistication": ["market_sophistication"],
    "Business_Sophistication": ["business_sophistication"],
    "Knowledge_Technology_Outputs": [
        "knowledge_technology_outputs",
        "knowledge_and_technology_outputs",
        "knowledge_technology_output",
    ],
    "Creative_Outputs": ["creative_outputs", "creative_output"],
}

def harmonize_columns_to_expected(df: pd.DataFrame) -> pd.DataFrame:
    original_cols = list(df.columns)
    norm_to_original = {norm(c): c for c in original_cols}

    rename_dict = {}
    missing = []

    for canonical, cand_list in ALIASES.items():
        found_original = None
        for cand in cand_list:
            if cand in norm_to_original:
                found_original = norm_to_original[cand]
                break
        if found_original is None:
            missing.append(canonical)
        else:
            rename_dict[found_original] = canonical

    if missing:
        print("CSV columns detected:\n", original_cols)
        print("\nNormalized columns detected:\n", [norm(c) for c in original_cols])
        raise ValueError(f"Missing required columns after normalization: {missing}")

    return df.rename(columns=rename_dict)

# ----------------------------
# Example: Importing GII (CC-BY) Dataset
# ----------------------------
# Replace with the official CSV path from WIPO GII open data
gii = pd.read_csv(DATA_CSV)
gii = harmonize_columns_to_expected(gii)

assert all(col in gii.columns for col in expected), "Unexpected schema"
gii = gii[expected].dropna()
print(gii.head())

# ----------------------------
# Example: Data Harmonization & Metadata Capture
# ----------------------------
from datetime import date
import hashlib, json

meta = {
    "dataset": "WIPO GII 2025 (pillars)",
    "license": "CC-BY-4.0",
    "extraction_date": str(date.today()),
    "columns": expected
}

# Optional: content hash for the CSV to ensure reproducibility
with open(DATA_CSV, "rb") as f:
    meta["sha256"] = hashlib.sha256(f.read()).hexdigest()

with open(ROOT / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

# ----------------------------
# Example: Standardization (Required Before PCA/Clustering)
# ----------------------------
from sklearn.preprocessing import StandardScaler
import numpy as np

X = gii[expected[1:]].values  # numeric pillars only
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
countries = gii["Country"].tolist()
print(X_scaled.shape, len(countries))

# ----------------------------
# Example: PCA (Dimensional Reduction + Loadings)
# ----------------------------
from sklearn.decomposition import PCA
import pandas as pd

pca = PCA(n_components=2, random_state=42)
pcs = pca.fit_transform(X_scaled)
print("Explained variance ratio:", pca.explained_variance_ratio_)

# Component loadings (pillar contributions)
loadings = pd.DataFrame(pca.components_.T, index=expected[1:], columns=["PC1", "PC2"])
print(loadings.sort_values("PC1", ascending=False).head())

# ----------------------------
# Example: Choosing k (Silhouette Heuristic)
# ----------------------------
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def choose_k(pcs, k_list=(2, 3, 4, 5, 6)):
    scores = {}
    for k in k_list:
        km = KMeans(n_clusters=k, n_init="auto", random_state=42)
        labels_ = km.fit_predict(pcs)
        scores[k] = silhouette_score(pcs, labels_)
    return scores

sil = choose_k(pcs)
best_k = max(sil, key=sil.get)
print("Silhouette by k:", sil, "| Selected k:", best_k)

# ----------------------------
# Example: K-Means Clustering on PCA Scores
# ----------------------------
kmeans = KMeans(n_clusters=best_k, n_init="auto", random_state=42)
labels = kmeans.fit_predict(pcs)

clusters_df = pd.DataFrame({
    "Country": countries,
    "PC1": pcs[:, 0],
    "PC2": pcs[:, 1],
    "Cluster": labels
})
print(clusters_df.head())

# ----------------------------
# Example: LDA Validation (Cluster Separability)
# ----------------------------
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

n_classes = len(np.unique(labels))
lda_components = min(2, X_scaled.shape[1], n_classes - 1)
if lda_components < 1:
    raise ValueError("LDA requires at least 2 clusters/classes.")

lda = LDA(n_components=lda_components)
lda_proj = lda.fit_transform(X_scaled, labels)

lda_out = pd.DataFrame({
    "Country": countries,
    "LD1": lda_proj[:, 0],
    "Cluster": labels
})
if lda_proj.shape[1] > 1:
    lda_out["LD2"] = lda_proj[:, 1]

# ----------------------------
# Persisting Results
# ----------------------------
clusters_df.to_csv(OUTDIR / "pca_kmeans_clusters.csv", index=False)
loadings.to_csv(OUTDIR / "pca_loadings.csv", index=True)
lda_out.to_csv(OUTDIR / "lda_projection.csv", index=False)

with open(OUTDIR / "silhouette.json", "w", encoding="utf-8") as f:
    json.dump({str(k): float(v) for k, v in sil.items()}, f, indent=2)

# ----------------------------
# Example: Reusable Pipeline Wrapper (Used by Case Studies)
# ----------------------------
def gii_pipeline(df, k=None, k_grid=(2,3,4,5,6)):
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    import numpy as np, pandas as pd

    features = df.columns[1:]
    X = df[features].values

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    pcs = pca.fit_transform(Xs)

    if k is None:
        sil = {}
        for kk in k_grid:
            km = KMeans(n_clusters=kk, n_init="auto", random_state=42)
            sil[kk] = silhouette_score(pcs, km.fit_predict(pcs))
        k = max(sil, key=sil.get)

    km = KMeans(n_clusters=k, n_init="auto", random_state=42)
    labels = km.fit_predict(pcs)

    # LDA can produce at most (n_classes - 1) components
    n_classes = len(np.unique(labels))
    lda_components = min(2, Xs.shape[1], n_classes - 1)

    lda = LDA(n_components=lda_components)
    lda_proj = lda.fit_transform(Xs, labels)

    return {
        "pcs": pcs, "labels": labels, "lda": lda_proj,
        "loadings": pd.DataFrame(pca.components_.T, index=features, columns=["PC1","PC2"]),
        "k": k
    }


print(f"Saved outputs to: {OUTDIR}")
print("Done.")
