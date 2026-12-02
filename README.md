# Explainable Hybrid Machine Learning Models for Sustainable Crop and Fertilizer Recommendation System

A comprehensive research project implementing and benchmarking **Hybrid Machine Learning (CatBoost & XGBoost)** optimized via **Nature-Inspired Swarm Metaheuristics (SSA, PPSO, GWO, PSO, GA)**, coupled with an empirical **Commercial Fertilizer & Soil Regeneration Engine**.

---

## 🔬 Algorithms Included in This Repository

### 1. Base Classifiers
* **CatBoost (Categorical Boosting):** Optimized gradient boosted decision tree utilizing symmetric (oblivious) trees to prevent overfitting on tabular agronomic features.
* **XGBoost (Extreme Gradient Boosting):** Fast, scalable histogram-based gradient boosting baseline.

### 2. Nature-Inspired Swarm & Evolutionary Optimizers (`optimizers.py`)
* **SSA-inspired search (benchmark label: SSA):**
  * Moves candidates toward the global and personal best positions with complementary weights.
  * Dynamic parameter decay: $c_1$ decays linearly from $2.0 \to 0.0$.
* **PSO with decaying inertia (benchmark label: PPSO):**
  * Uses the standard PSO velocity update with a linearly changing inertia weight.
  * Dynamic inertia weight decay: $w$ adjusts dynamically from $0.9 \to 0.4$ with acceleration coefficients $c_1 = c_2 = 1.5$.
* **GWO-inspired search (benchmark label: GWO):**
  * Updates candidates using the current best (alpha) and worst (omega) positions.
  * Exploration parameter $a$ decays linearly from $2.0 \to 0.0$.
* **PSO (Standard Particle Swarm Optimization):** Classical velocity-displacement benchmark ($w = 0.7, c_1 = 1.5, c_2 = 1.5$).
* **GA (Genetic Algorithm):** Evolutionary baseline with tournament selection ($k=3$), uniform crossover ($p_c = 0.8$), Gaussian mutation ($p_m = 0.1$), and elitism.
* **Standard Grid Search:** Exhaustive discrete parameter search baseline.

---

## 📁 Complete File Structure & Architecture

```
crop_recsys_enhanced/
│
├── data/
│   ├── crop_recommendation.csv         # 2,200 samples across 22 crops (trains the crop model)
│   └── Crop_and_fertilizer_dataset.csv # 4,513 Maharashtra records for crop training and fertilizer reference
│
├── models/
│   └── crop_model_bundle.joblib        # Pre-trained bundle (CatBoost-SSA & XGBoost-SSA)
│
├── outputs/
│   ├── hybrid_models_benchmark.csv     # Table III / Slide 13 comparison of all 9 strategies
│   ├── optimization_comparison.png     # Visual chart comparing Accuracy and CO2 emissions
│   ├── confusion_matrix.png            # Confusion matrix for the trained dataset's crop classes
│   ├── feature_importance.png          # Ranking of top soil & climate drivers
│   └── classification_report.csv       # Precision, Recall, F1 per crop
│
├── optimizers.py                       # SSA, PPSO, GWO, PSO, and GA algorithm implementations
├── models.py                           # CatBoost & XGBoost builders, hyperparameter decoders, swarm objective
├── train_model.py                      # Trains CatBoost-SSA (Proposed) and XGBoost-SSA
├── run_hybrid_benchmark.py             # Runs all 9 hybrid combinations and generates Table III / Slide 13
├── run_evaluation.py                   # Generates confusion matrix and feature importance plots
├── agri_utils.py                       # UI helpers: formatting, range checks, benchmark summary, report builder
├── soil_health.py                      # Future work: 12-parameter soil panel (micronutrients) + district reference
├── rotation_economics.py               # Future work: crop rotation advice + profit estimation
├── data_loader.py                      # Finds/validates data/crop_recommendation.csv
├── fertilizer_engine.py                # Commercial bag solver (Urea, DAP, MOP), FYM credit & split schedule
├── app.py                              # Interactive Streamlit dashboard with model selector
├── requirements.txt                    # Project dependencies
└── README.md                           # Documentation
```

---

## 🚀 Execution Guide

### 0. One-time setup (in this order)
```powershell
pip install -r requirements.txt
python train_model.py            # creates models/crop_model_bundle.joblib  (prints a time estimate first)
python run_hybrid_benchmark.py   # creates measured outputs/hybrid_models_benchmark.csv
python run_evaluation.py         # out-of-fold confusion matrix + per-crop report
python verify_system.py          # final check
streamlit run app.py
```
**Speed.** Tuning trains many models (population x rounds). Choose a budget with `SPEED` (PowerShell):
```powershell
$env:SPEED="quick"       # ~36 models,  minutes   - use to test everything first
$env:SPEED="standard"    # default      - good results in a reasonable time
$env:SPEED="full"        # 420 models   - slowest, for final reported numbers
```
Models are trained in parallel on all CPU cores, and progress lines show the time left.

**Which dataset?** Put either file in `data/`: `Crop_and_fertilizer_dataset.csv` (Maharashtra, 16 crops, adds district and soil colour) or `crop_recommendation.csv` (22 crops). If both exist, force one with `$env:DATASET="mh"` or `$env:DATASET="kaggle"` before `python train_model.py`. The app adapts automatically to the dataset the model was trained on.

**Honest accuracy.** The Maharashtra file contains long sweeps of near-identical rows, so a random split inflates accuracy. Splits and cross-validation keep whole scenarios (district, soil, crop, rainfall, temperature) on one side; report those numbers, not random-split ones.

### 1. Launch the Web Application
```bash
streamlit run app.py
```
* Switch between **CatBoost + SSA (Proposed)** and **XGBoost + SSA (Alternative)** in the sidebar.
* Use the field presets for the loaded dataset and adjust them for your field.
* View the crop model score and its per-field SHAP explanation.
* Select whether your soil report expresses phosphorus and potassium as elemental P and K or as P₂O₅ and K₂O. The selection controls the fertilizer conversion. Crop ranking uses the original inputs.
* View the fertilizer shopping list and example split schedule. Confirm the timing and the indicative nutrient targets for the selected crop locally.
* Open **Technical evaluation (for reviewers)** in Step 4 for the benchmark comparison.

### 2. Run the Full Hybrid Benchmark (Table III / Slide 13)
```bash
python run_hybrid_benchmark.py
```
* Evaluates all 9 strategies: CatBoost-SSA, CatBoost-PPSO, CatBoost-GWO, CatBoost-PSO, CatBoost-GA, XGBoost-SSA, XGBoost-PPSO, XGBoost-GWO, Grid Search.
* Reports held-out accuracy, macro-F1, and measured tuning time. Energy and CO₂eq estimates use assumed power and grid intensity. Search budgets and parallelism differ between the swarm runs and grid search.
* In the saved split, CatBoost + SSA scored 94.32% accuracy in 97.32 s and grid search scored 95.54% in 124.79 s. CatBoost + PPSO and CatBoost + PSO tied at 95.81%.

### 3. Generate Evaluation Figures
```bash
python run_evaluation.py
```
* Generates `outputs/confusion_matrix.png` and `outputs/feature_importance.png`.
* The saved Maharashtra out-of-fold report shows 86.33% accuracy and 0.7394 macro-F1. The folds reuse the selected CatBoost hyperparameters. Nested CV or a separate external test is needed to assess the tuning procedure independently.

---

## 🔭 Future Work Implemented
* **Crop rotation advisor** - checks last season's crop against the chosen crop, applies an assumed 20 kg N/ha credit for eligible legume rotations, and builds an example sequence using fixed crop-group rules. The next planting season filter applies to the first follow-on crop.
* **Extended soil-health panel** - the reference paper's 12-parameter soil panel (adds B, Fe, Zn, Cu, S, Mn, OC, EC): critical-limit screening with typical corrective doses, and comparison against the paper's West Bengal district medians (Table S2). Rule-based; does not change the crop model.
* **Profit estimator** - harvest x price minus fertilizer and other costs, +/-20% price sensitivity, and a net-profit comparison of the top recommended crops on the same field. Prices use government MSP where one exists (Kharif 2026-27, Rabi 2026-27); other crops use indicative values that must be replaced with local mandi rates.

---

## 📚 Reference Paper
Paria, A., Neogy, S., Giri, A., Dutta, S., Sureephong, P., Ravana, S. D. *Eco-Friendly and Explainable Hybrid Machine Learning Models for Sustainable Crop and Fertilizer Recommendation System* (Supporting Information used for the 12-parameter soil panel and district reference values).

**Not yet implemented (candidates for further work):** STCR target-yield fertilizer equations (Table S1 coefficients), LIME explanations for misclassified cases, SMOTE class balancing, training on the 12-parameter regional soil data.

---

## 🎓 Academic Defense Information
* **Authors:** M. Shreya (Roll No: 123ad0031),A.Raghavendra(123ad0038),A.Praneesh Mishra(123ec0043)
* **Department:** Department of Computer Science and Engineering, IIITDM Kurnool
