"""Run the whole project with one command (about 5 minutes).

Run:  python run_pipeline.py
"""
import time

import data_prep
import figures
import monitor
import settings
import train

if __name__ == "__main__":
    start = time.time()
    print("\n=== 1/4  Download and clean the data ===")
    data_prep.main()
    print("\n=== 2/4  Train, choose and test the models (about 4 minutes) ===")
    train.main()
    print("\n=== 3/4  Drift and speed checks ===")
    monitor.drift()
    monitor.speed()
    print("\n=== 4/4  Charts ===")
    settings.FIGURES_DIR.mkdir(exist_ok=True)
    for draw in (figures.labels_chart, figures.model_comparison, figures.capacity_curve,
                 figures.fairness_chart, figures.topics_chart, figures.top_words_chart):
        draw()
    print(f"\nDone in {time.time() - start:.0f} seconds. Start the app with:  streamlit run app.py")
