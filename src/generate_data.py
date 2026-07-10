"""
Generates a synthetic but realistic customer-churn dataset.
In a real project this stage would instead pull from a warehouse/S3/db -
DVC tracks whatever lands in data/raw/churn.csv either way.
"""
import numpy as np
import pandas as pd
import yaml
from pathlib import Path

def main():
    params = yaml.safe_load(open("params.yaml"))["generate_data"]
    rng = np.random.default_rng(params["seed"])
    n = params["n_samples"]

    tenure_months = rng.integers(1, 72, n)
    monthly_charges = rng.normal(70, 30, n).clip(15, 150)
    contract_type = rng.choice(["month-to-month", "one_year", "two_year"], n, p=[0.55, 0.25, 0.20])
    tech_support = rng.choice([0, 1], n, p=[0.6, 0.4])
    num_support_tickets = rng.poisson(2, n)
    payment_delay_days = rng.poisson(3, n)
    is_senior = rng.choice([0, 1], n, p=[0.85, 0.15])
    total_charges = monthly_charges * tenure_months + rng.normal(0, 50, n)

    # latent churn propensity - deliberately correlated with real drivers
    contract_risk = np.select(
        [contract_type == "month-to-month", contract_type == "one_year", contract_type == "two_year"],
        [1.0, 0.4, 0.1],
    )
    logit = (
        -2.0
        + 1.8 * contract_risk
        + 0.02 * (monthly_charges - 70)
        - 0.03 * tenure_months
        + 0.15 * num_support_tickets
        + 0.05 * payment_delay_days
        - 0.8 * tech_support
        + 0.3 * is_senior
        + rng.normal(0, 0.5, n)
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churned = rng.binomial(1, churn_prob)

    df = pd.DataFrame({
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges.round(2),
        "total_charges": total_charges.round(2),
        "contract_type": contract_type,
        "tech_support": tech_support,
        "num_support_tickets": num_support_tickets,
        "payment_delay_days": payment_delay_days,
        "is_senior": is_senior,
        "churned": churned,
    })

    out_path = Path(params["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}, churn rate={df['churned'].mean():.3f}")

if __name__ == "__main__":
    main()
