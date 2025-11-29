\# Multivariate Analysis for Technology Assessment (GII 2025)



Reproducible pipeline: Standardization → PCA → K-Means → LDA



\## Data (CC-BY-4.0)

Download the official WIPO GII 2025 pillars CSV from the open data portal and save as:

data/raw/GII\_2025\_pillars.csv



\## Setup

python -m venv .venv

\# Windows:

.venv\\Scripts\\activate

pip install -r requirements.txt



\## Run

python src/run\_pipeline.py --csv data/raw/GII\_2025\_pillars.csv --out outputs

