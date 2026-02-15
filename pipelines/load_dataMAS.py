import pandas as pd
import json
import random
import os
import sys
import argparse
from datetime import datetime
from typing import List, Dict, Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "CoreInformation")

#loading in the mapping file to allow for variable noise companies(this amount is never exposed to agents) and the quartlery fundementals for these companies
MAPPINGS_FILE = os.path.join(DATA_DIR, "mappings.csv")
FUNDAMENTALS_FILE = os.path.join(DATA_DIR, "quarterly_fundamentals_anonymized.csv")

EXCLUDE_COLS = {'ticker', 'isin', 'company_name'}

ALLOWED_RANDOMS = [0, 10, 20, 30]
N_AGENTS = 5

# =============================================================================
# Fundamental metrics that are available in quarterly data (eps and eps diluted are exluded as they where all empty :/ )
# =============================================================================

FUNDAMENTAL_METRICS = [
    "revenue",
    "cost_of_revenue",
    "gross_profit",
    "operating_income",
    "ebitda",
    "net_income",
    "total_assets",
    "total_current_assets",
    "cash",
    "total_liabilities",
    "total_current_liabilities",
    "long_term_debt",
    "short_term_debt",
    "total_stockholder_equity",
    "retained_earnings",
    "intangible_assets",
    "goodwill",
    "operating_cash_flow",
    "investing_cash_flow",
    "financing_cash_flow",
    "free_cash_flow",
    "capital_expenditures",
]

ALWAYS_KEEP = {"date"}


# =============================================================================
# Metric partitioning and filtering (this is done so that each agent has a different subset of metrics)
# =============================================================================

def partition_metrics(n_agents: int, seed: int = None) -> List[List[str]]:
    """Randomly split FUNDAMENTAL_METRICS into n_agents disjoint subsets."""
    if n_agents < 1 or n_agents > len(FUNDAMENTAL_METRICS):
        raise ValueError(f"n_agents must be between 1 and {len(FUNDAMENTAL_METRICS)}")

    shuffled = FUNDAMENTAL_METRICS.copy()
    if seed is not None:
        random.Random(seed).shuffle(shuffled)
    else:
        random.shuffle(shuffled)

    partitions = [[] for _ in range(n_agents)]
    for i, metric in enumerate(shuffled):
        partitions[i % n_agents].append(metric)

    return partitions


def filter_company_data(
    companies_data: List[Dict[str, Any]],
    agent_metrics: List[str],
) -> List[Dict[str, Any]]:
    """Filter each company's quarterly records to only include the given metrics + date."""
    allowed_keys = set(agent_metrics) | ALWAYS_KEEP
    filtered_companies = []

    for company in companies_data:
        filtered_quarters = []
        for quarter in company.get("quarterly_fundamentals", []):
            filtered_q = {k: v for k, v in quarter.items() if k in allowed_keys}
            if len(filtered_q) > 1 or (len(filtered_q) == 1 and "date" not in filtered_q):
                filtered_quarters.append(filtered_q)

        filtered_companies.append({
            "ticker": company["ticker"],
            "company_name": company["company_name"],
            "quarterly_fundamentals": filtered_quarters,
        })

    return filtered_companies


# =============================================================================
# Main data preparation
# =============================================================================

def prepare_mas_data(num_randoms: int, n_agents: int = N_AGENTS, seed: int = 42) -> dict:
    """Loads CSVs, selects companies, partitions metrics, and outputs a single structure with pre-filtered datasets for each sub-agent."""
    if not os.path.exists(MAPPINGS_FILE):
        raise FileNotFoundError(f"Could not find {MAPPINGS_FILE}")
    if not os.path.exists(FUNDAMENTALS_FILE):
        raise FileNotFoundError(f"Could not find {FUNDAMENTALS_FILE}")

    # --- Load and select companies (same logic as load_data.py) ---
    df_mappings = pd.read_csv(MAPPINGS_FILE)

    gainers_losers = df_mappings[df_mappings['category'].isin(['gainer', 'loser'])].copy()
    randoms = df_mappings[df_mappings['category'] == 'random'].copy()

    selected_randoms = pd.DataFrame()
    if num_randoms > 0:
        if num_randoms >= len(randoms):
            selected_randoms = randoms
        else:
            selected_randoms = randoms.sample(n=num_randoms, random_state=42)

    final_selection = pd.concat([gainers_losers, selected_randoms])
    target_tickers = set(final_selection['synthetic_ticker'].unique())

    ticker_to_name = pd.Series(
        final_selection.synthetic_company_name.values,
        index=final_selection.synthetic_ticker
    ).to_dict()

    df_fundamentals = pd.read_csv(FUNDAMENTALS_FILE)
    df_fundamentals = df_fundamentals[df_fundamentals['ticker'].isin(target_tickers)]

    # --- Build full (unfiltered) companies list ---
    companies_list = []
    for ticker in final_selection['synthetic_ticker'].tolist():
        comp_name = ticker_to_name.get(ticker, "Unknown")

        comp_fund = df_fundamentals[df_fundamentals['ticker'] == ticker].copy()
        comp_fund = comp_fund.drop(columns=[c for c in EXCLUDE_COLS if c in comp_fund.columns])

        raw_records = comp_fund.where(pd.notnull(comp_fund), None).to_dict(orient='records')
        fundamentals_data = [
            {k: v for k, v in record.items() if v is not None}
            for record in raw_records
        ]

        companies_list.append({
            "ticker": ticker,
            "company_name": comp_name,
            "quarterly_fundamentals": fundamentals_data,
        })

    random.Random(seed).shuffle(companies_list)

    # --- Partition metrics and build per-agent filtered datasets ---
    partitions = partition_metrics(n_agents=n_agents, seed=seed)

    agent_datasets = []
    for i, agent_metrics in enumerate(partitions):
        filtered_companies = filter_company_data(companies_list, agent_metrics)
        agent_datasets.append({
            "agent_id": i,
            "assigned_metrics": agent_metrics,
            "companies": filtered_companies,
        })

    return {
        "metadata": {
            "total_companies": len(companies_list),
            "num_randoms": num_randoms,
            "n_agents": n_agents,
            "partition_seed": seed,
            "generation_date": datetime.now().strftime("%Y-%m-%d"),
        },
        "metric_partitions": partitions,
        "agent_datasets": agent_datasets,
    }


def save_to_json(data: dict, filename: str):
    """Writes dictionary to a compact JSON file."""
    with open(filename, 'w') as f:
        json.dump(data, f, separators=(',', ':'))
    print(f"Data saved to {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate MAS agent datasets with partitioned metrics."
    )
    parser.add_argument(
        "--num_randoms", type=int,
        help=f"Number of random noise companies to include: {ALLOWED_RANDOMS}"
    )
    parser.add_argument(
        "--n_agents", type=int, default=N_AGENTS,
        help=f"Number of sub-agents (default: {N_AGENTS})"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for metric partitioning (default: 42)"
    )

    if len(sys.argv) == 1:
        print("No arguments provided.")
        while True:
            try:
                val = input(f"Enter number of random companies to include {ALLOWED_RANDOMS}: ")
                num_randoms = int(val)
                if num_randoms in ALLOWED_RANDOMS:
                    break
                print(f"Invalid choice. Must be one of {ALLOWED_RANDOMS}")
            except ValueError:
                print("Invalid input. Please enter a number.")
        n_agents = N_AGENTS
        seed = 42
    else:
        args = parser.parse_args()
        if args.num_randoms is None or args.num_randoms not in ALLOWED_RANDOMS:
            print(f"Error: --num_randoms must be one of {ALLOWED_RANDOMS}")
            sys.exit(1)
        num_randoms = args.num_randoms
        n_agents = args.n_agents
        seed = args.seed

    print(f"Generating MAS dataset: {num_randoms} randoms, {n_agents} agents, seed={seed}")
    try:
        data = prepare_mas_data(num_randoms, n_agents=n_agents, seed=seed)

        for i, partition in enumerate(data["metric_partitions"]):
            print(f"  Agent {i}: {len(partition)} metrics -> {partition}")

        output_filename = f"mas_data_{num_randoms}_randoms_{n_agents}_agents.json"
        save_to_json(data, output_filename)
        print("Done.")
    except Exception as e:
        print(f"Error generating data: {e}")