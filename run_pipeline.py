"""
End-to-end pipeline runner.

Runs every stage of the project in order, exactly like you'd narrate it in
the evaluation: generate data -> preprocess -> train every model week by
week -> run the autonomous agent simulation. Run this once before opening
the dashboard so every artifact (trained model, report, decision log)
exists on disk.

Usage:
    python run_pipeline.py
"""

import time

from src.data import generate_synthetic_data, preprocess
from src.models import baseline_regression, grid_state_classifier, dl_model, lstm_forecast, autoencoder
from src.agent.autonomous_agent import run_and_save


def section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main():
    start = time.time()

    section("STEP 1/8 - Generating synthetic smart-meter dataset (Week 1: Python)")
    df = generate_synthetic_data.generate()
    out_path = generate_synthetic_data.RAW_DIR / "household_energy_consumption.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df):,} rows to {out_path}")

    section("STEP 2/8 - Preprocessing + feature engineering")
    preprocess.run()

    section("STEP 3/8 - Classical ML demand regression (Week 2)")
    baseline_regression.run()

    section("STEP 4/8 - Grid-state classification (Week 3)")
    grid_state_classifier.run()

    section("STEP 5/8 - Feedforward neural network (Week 4)")
    dl_model.run()

    section("STEP 6/8 - LSTM demand forecasting (Week 5)")
    lstm_forecast.run()

    section("STEP 7/8 - Autoencoder anomaly detection (Week 6)")
    autoencoder.run()

    section("STEP 8/8 - Autonomous agent simulation (Week 7 assistant + Week 8 agent)")
    run_and_save(n_hours=168)

    elapsed = time.time() - start
    section(f"PIPELINE COMPLETE in {elapsed:.1f}s")
    print("All artifacts saved under artifacts/models and artifacts/reports.")
    print("Next: run `streamlit run dashboard/app.py` to explore the results.")


if __name__ == "__main__":
    main()
