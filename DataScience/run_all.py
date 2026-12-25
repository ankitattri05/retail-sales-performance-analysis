"""Run the whole extension:  python DataScience/run_all.py  (from the repository root)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import data, forecast, models, scenarios, stats  # noqa: E402


def main():
    df = data.load_data()
    checks = data.run(df)["reconciliation"]
    failed = checks[checks["status"] == "FAIL"]
    if len(failed):
        raise SystemExit("Reconciliation failed, stopping:\n" + failed.to_string(index=False))
    print(f"[1/5] data: {(checks['status'] == 'PASS').sum()} checks passed, "
          f"{(checks['status'] == 'EXPLAINED').sum()} explained difference(s), 0 failed")
    for number, (name, module) in enumerate(
            [("statistics", stats), ("scenarios", scenarios), ("loss risk", models),
             ("forecast", forecast)], start=2):
        start = time.time()
        tables = module.run(df)
        if name == "scenarios" and (tables["scenario_reproduction_check"]["status"] != "PASS").any():
            raise SystemExit("Scenario arithmetic does not reproduce actual results.")
        print(f"[{number}/5] {name}: done in {time.time() - start:.0f}s")
    print("Results are in DataScience/results/")


if __name__ == "__main__":
    main()
