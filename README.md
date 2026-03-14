# Explainable AI for Kidney Transplant Prediction

> IEEE ICACC 2024 · ASIET, Kalady, Ernakulam, India

A clinical decision-support web application and Python ML pipeline based on the paper
**"Explainable AI Revolutionizing Kidney Transplants: Seeing Clearly to Save Lives"**
(DOI: 10.1109/ICACC63692.2024.10845738).

---

## 📁 Project Structure

```
xai-kidney-transplant/
├── index.html              ← Entry point (auto-redirects)
├── login.html              ← Login page
├── dashboard.html          ← Main clinical dashboard
├── css/
│   └── style.css           ← All styles
├── js/
│   ├── auth.js             ← Login / logout / auth guard
│   └── dashboard.js        ← Navigation, charts, prediction, SHAP
├── python/
│   ├── kidney_xai_model.py ← Full ML pipeline (RF, GB, SVR + SHAP)
│   └── requirements.txt    ← Python dependencies
└── README.md
```

---

## 🌐 Running the Web App (Dashboard)

### Option A — VS Code Live Server (Recommended for beginners)

1. Open VS Code → **File → Open Folder** → select this folder
2. Install extension: **Live Server** by Ritwick Dey
3. Right-click `index.html` → **Open with Live Server**
4. Browser opens at `http://127.0.0.1:5500`

### Option B — Open directly in browser

1. Double-click `index.html` (or `login.html`) to open in your browser
2. Most browsers work — Chrome or Edge recommended

### Login Credentials

| Username | Password |
|----------|----------|
| `doctor` | `kidney123` |
| `doctor@hospital.com` | `kidney123` |
| `admin` | `admin123` |

---

## 🐍 Running the Python ML Model

```bash
# 1. Go to python folder
cd python

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the model
python kidney_xai_model.py
```

### Output

The script prints Tables II & III from the paper and saves plots to `python/plots/`:

| File | Description |
|------|-------------|
| `fig3_rf_graft.png` | Random Forest — Graft Survival (Fig 3) |
| `fig4_rf_risk.png` | Random Forest — Complication Risk (Fig 4) |
| `fig5_gb_graft.png` | Gradient Boosting — Graft Survival (Fig 5) |
| `fig6_gb_risk.png` | Gradient Boosting — Complication Risk (Fig 6) |
| `fig7_model_comparison.png` | Model MSE comparison (Fig 7) |
| `feature_importance.png` | Random Forest feature importance |
| `shap_*.png` | SHAP summary plots (if SHAP installed) |

---

## 📊 Paper Results

| Model | Target | MSE (no SHAP) | MSE (with SHAP) |
|-------|--------|---------------|-----------------|
| **Random Forest** | Graft Survival | 0.0906 | **0.0895** ✓ Best |
| **Random Forest** | Complication Risk | 0.0873 | **0.0854** ✓ Best |
| Gradient Boosting | Graft Survival | 0.0945 | 0.0925 |
| Gradient Boosting | Complication Risk | 0.0909 | 0.0899 |
| SVR | Graft Survival | 0.1074 | — |

> Paper reported: MSE ≈ **0.089** (graft), **0.085** (risk) — results are consistent.

---

## 🔬 Methodology

1. **Synthetic Dataset** — 1000 samples simulating real transplant cases
2. **Preprocessing** — `OneHotEncoder` + `StandardScaler` via `ColumnTransformer`
3. **Feature Engineering** — Interaction terms + Recursive Feature Elimination (RFE)
4. **Models** — Random Forest, Gradient Boosting, SVR
5. **Validation** — 5-fold cross-validation, 80/20 train-test split
6. **Explainability** — SHAP `TreeExplainer` for feature importance transparency

---

## 👥 Authors

| Name | Email |
|------|-------|
| Gayathri Dili | gayathridilig@gmail.com |
| Akshara Balan | aksharabalan0704@gmail.com |
| Tom Davis | tomdavisparackal2003@gmail.com |
| Akshitha Balan | akshithabalan03@gmail.com |
| Alan C M | alancm4242@gmail.com |
| Mohammed Yazeen | mohammedyazzeen@gmail.com |

**Department of Computer Science (AI), ASIET, Kalady, Ernakulam, India**

---

## 🛠 Tech Stack

**Frontend:** HTML5, CSS3, JavaScript, Chart.js  
**Backend/ML:** Python, scikit-learn, SHAP, pandas, NumPy, Matplotlib

---

## 📤 Deploying to GitHub Pages

1. Push this project to a GitHub repo
2. Go to **Settings → Pages**
3. Set source: **Deploy from branch → main → / (root)**
4. Your app is live at `https://<your-username>.github.io/<repo-name>/`

> ⚠️ GitHub Pages serves static files only. The Python model runs locally — it does not run on GitHub Pages.

---

## 📄 Citation

```
@inproceedings{dili2024kidneyxai,
  title     = {Explainable AI Revolutionizing Kidney Transplants: Seeing Clearly to Save Lives},
  author    = {Gayathri Dili and Akshara Balan and Tom Davis and Akshitha Balan and Alan C M and Mohammed Yazeen},
  booktitle = {2024 11th International Conference on Advances in Computing and Communications (ICACC)},
  year      = {2024},
  doi       = {10.1109/ICACC63692.2024.10845738}
}
```

---

© 2024 ASIET, Kalady · IEEE ICACC
