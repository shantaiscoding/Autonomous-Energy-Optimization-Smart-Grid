# Autonomous Energy Optimization Platform for Smart Grids

Final internship project (Week 1-8). Forecasts smart-grid energy demand,
classifies grid operating state, detects anomalous consumption, and runs an
autonomous agent that decides and simulates load-shifting actions to reduce
peak demand and cost -- with a local retrieval-based assistant that explains
every decision in plain English.

## 1. Why synthetic data

The intended dataset is [Smart Meters in London](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london)
(household half-hourly consumption, weather, ACORN socioeconomic group,
time-of-use tariff). It is 10GB+ across many files and requires a Kaggle API
key, which isn't practical for a project built and run in one sitting.

`src/data/generate_synthetic_data.py` generates data with the **same
schema and the same real-world phenomena** (daily/weekly load cycles,
weather-driven heating/cooling, ACORN-style household archetypes,
time-of-use pricing, rare injected meter/consumption anomalies) so every
model downstream has genuine signal to learn from. Swapping in the real
Kaggle CSVs later only requires changing `preprocess.py`'s input path --
the schema was designed to match.

## 2. Architecture

```
Raw smart-meter data (synthetic, London-schema)
        |
        v
Preprocessing & Feature Engineering  (Week 1-2)
        |
        +--> Random Forest / Linear Regression ---> demand baseline   (Week 2)
        +--> Random Forest Classifier ------------> grid state        (Week 3)
        +--> Feedforward NN (PyTorch) -------------> demand benchmark  (Week 4)
        +--> LSTM (PyTorch) ------------------------> 1h-ahead forecast (Week 5)  -+
        +--> Autoencoder (PyTorch) -----------------> anomaly flags     (Week 6)   |--> AUTONOMOUS AGENT (Week 8)
        +--> TF-IDF RAG Assistant -------------------> NL explanations   (Week 7)  -+        |
                                                                                              v
                                                                        Optimizer (peak shaving / load shift)
                                                                                              |
                                                                                              v
                                                                              Decision log + Dashboard
```

Every week's technique is a **tool**; the Week 8 agent is the only
component that decides anything. See Section 6 for the exact policy.

## 3. Folder structure

```
CEI_Final/
├── data/
│   ├── raw/                      synthetic household-level CSV
│   └── processed/                grid-level + household-level feature tables, train/test splits
├── src/
│   ├── data/
│   │   ├── generate_synthetic_data.py
│   │   └── preprocess.py
│   ├── models/
│   │   ├── baseline_regression.py     Week 2: Linear Regression + Random Forest
│   │   ├── grid_state_classifier.py   Week 3: Random Forest Classifier
│   │   ├── dl_model.py                Week 4: PyTorch feedforward NN
│   │   ├── lstm_forecast.py           Week 5: PyTorch LSTM forecaster
│   │   └── autoencoder.py             Week 6: PyTorch autoencoder anomaly detector
│   ├── optimization/
│   │   └── optimizer.py               peak-shaving load-shift heuristic
│   ├── assistant/
│   │   ├── knowledge_base.py          Week 7: local knowledge-base documents
│   │   └── rag_assistant.py           Week 7: TF-IDF retrieval + grounded generation
│   └── agent/
│       └── autonomous_agent.py        Week 8: perceive -> predict -> decide -> act loop
├── notebooks/
│   └── 01_eda.ipynb                   exploratory data analysis, executed with outputs
├── dashboard/
│   └── app.py                         Streamlit platform UI
├── artifacts/
│   ├── models/                        trained model files + scalers
│   ├── reports/                       metrics, decision logs (JSON/CSV)
│   └── plots/                         EDA plot images
├── run_pipeline.py                    runs every stage end-to-end
├── requirements.txt
└── README.md
```

## 4. Setup

```powershell
pip install -r requirements.txt
```

Tested with Python 3.14, PyTorch 2.13 (CPU), pandas 3.0, scikit-learn 1.9,
Streamlit 1.61.

## 5. How to run

```powershell
# 1. Run the full pipeline (generates data, trains every model, runs the agent)
python run_pipeline.py

# 2. Open the interactive dashboard
streamlit run dashboard/app.py

# 3. (optional) Re-run/inspect the EDA notebook
jupyter notebook notebooks/01_eda.ipynb
```

`run_pipeline.py` takes ~4 minutes on CPU. Each `src/models/*.py` file can
also be run individually (e.g. `python -m src.models.lstm_forecast`) if you
only want to retrain one stage.

## 6. The autonomous agent's decision policy

Runs hour-by-hour over the **held-out test period** (data no model trained
on, to honestly simulate deployment):

1. **Perceive** -- read this hour's grid features and household readings.
2. **Predict** -- call the LSTM for a 1h-ahead load forecast, the Random
   Forest classifier for the grid state (Normal/High/Peak), and the
   autoencoder for household anomaly flags.
3. **Decide**:
   - Any anomaly flagged -> `ALERT` (highest priority; investigate before
     touching load).
   - Grid state is `Peak`, OR forecast > 1.15x current load -> `OPTIMIZE`
     (trigger the load-shifting optimizer over the next 24h).
   - Grid state is `High` -> `MONITOR` (logged, no action).
   - Otherwise -> `NONE`.
4. **Act** -- log the decision, run the optimizer if triggered, generate a
   plain-English explanation via the RAG assistant.

## 7. Results (test / held-out data)

| Component | Model | Metric | Value |
|---|---|---|---|
| Demand regression (Week 2) | Linear Regression | R² | 0.899 |
| Demand regression (Week 2) | **Random Forest** | R² | **0.983** |
| Grid-state classification (Week 3) | Random Forest | Accuracy | 0.973 |
| Demand regression (Week 4) | Feedforward NN | R² | 0.949 |
| Demand forecasting (Week 5) | **LSTM** | R² | **0.951** |
| Anomaly detection (Week 6) | Autoencoder | Precision / Recall / F1 | 0.118 / 0.254 / 0.161 |
| Autonomous agent (Week 8) | 168h simulated | Optimize events | 18 (avg 18.0% peak reduction, 5.14% cost savings when triggered) |

Random Forest edges out both neural networks on this tabular dataset --
expected, and a genuine talking point (see README section "Limitations" in
the dashboard's Anomaly Detection tab and the model docstrings for the
full reasoning).

## 8. Known limitations (be ready to discuss these -- they show understanding, not weakness)

- **Synthetic data**: patterns are realistic but simulated, not measured.
  Swappable with the real Kaggle dataset via `preprocess.py`.
- **Autoencoder recall is modest (0.25)**: about half the injected
  anomalies are "stuck meter" faults that repeat the previous reading --
  indistinguishable from normal at a single point in time. A sequence-aware
  (LSTM) autoencoder is the natural extension.
- **Optimizer uses actual (not forecasted) next-24h load**: our forecaster
  is 1-hour-ahead only. A production system would optimize against a
  multi-step forecast; this demo optimizes against ground truth to isolate
  and demonstrate the optimization mechanism cleanly.
- **RAG assistant is retrieval + template generation, not a hosted LLM**:
  no API key is configured in this environment. The retrieval half (TF-IDF
  search) is unchanged from a "real" RAG system; only the generation half
  is templated instead of calling an LLM API.
- **Greedy optimizer, not a formal solver**: chosen for speed and
  explainability inside an hourly autonomous loop; linear programming
  (e.g. `scipy.optimize.linprog`) is a natural, documented extension.

## 9. Reproducibility

All PyTorch models seed with `torch.manual_seed(42)` at the start of their
`run()` function (not at import time), so `python run_pipeline.py` produces
identical metrics on every run regardless of which modules were imported
first.
