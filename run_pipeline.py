"""Run the whole project end to end:  python run_pipeline.py [--skip-mysql]

clean -> EDA -> model training/evaluation/threshold tuning -> risk report -> MySQL load
"""
import argparse

from churn import cleaning, db, eda, modeling, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-mysql", action="store_true", help="do not attempt the MySQL load")
    args = ap.parse_args()

    print("== 1/4 Cleaning ==");  df = cleaning.run()
    print("== 2/4 EDA ==");       eda.run(df)
    print("== 3/4 Modelling ==");  modeling.run()
    report.run()
    if not args.skip_mysql:
        print("== 4/4 MySQL ==");   db.load_to_mysql()
    print("\nDone. Launch the dashboard with:  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
