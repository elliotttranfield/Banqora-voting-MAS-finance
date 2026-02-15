import pandas as pd
import json
import random
import os
import sys
import argparse
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "CoreInformation")

#loading in the mapping file to allow for variable noise companies(this amount is never exposed to agents) and the quartlery fundementals for these companies
MAPPINGS_FILE = os.path.join(DATA_DIR, "mappings.csv")
FUNDAMENTALS_FILE = os.path.join(DATA_DIR, "quarterly_fundamentals_anonymized.csv")

# Columns that are redundant per quarterly record (already at company level)
EXCLUDE_COLS = {'ticker', 'isin', 'company_name'}

ALLOWED_RANDOMS = [0, 10, 20, 30]


def prepare_agent_data(num_randoms: int) -> dict:
    """Loads quarterly fundamentals data, filters based on num_randoms, and structures it for SINGLE AGENT consumption."""
    if not os.path.exists(MAPPINGS_FILE):
        raise FileNotFoundError(f"Could not find {MAPPINGS_FILE}")
    if not os.path.exists(FUNDAMENTALS_FILE):
        raise FileNotFoundError(f"Could not find {FUNDAMENTALS_FILE}")

    # Load category file
    df_mappings = pd.read_csv(MAPPINGS_FILE)

    # Filter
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

    # Load fundamentals, filter to target tickers
    df_fundamentals = pd.read_csv(FUNDAMENTALS_FILE)
    df_fundamentals = df_fundamentals[df_fundamentals['ticker'].isin(target_tickers)]

    # Build company list
    companies_list = []
    for ticker in final_selection['synthetic_ticker'].tolist():
        comp_name = ticker_to_name.get(ticker, "Unknown")

        comp_fund = df_fundamentals[df_fundamentals['ticker'] == ticker].copy()
        # Drop redundant columns that exist at company level
        comp_fund = comp_fund.drop(columns=[c for c in EXCLUDE_COLS if c in comp_fund.columns])

        # Convert to list of dicts, stripping None/NaN values per record
        raw_records = comp_fund.where(pd.notnull(comp_fund), None).to_dict(orient='records')
        fundamentals_data = [
            {k: v for k, v in record.items() if v is not None}
            for record in raw_records
        ]

        companies_list.append({
            "ticker": ticker,
            "company_name": comp_name,
            "quarterly_fundamentals": fundamentals_data
        })

    random.Random(42).shuffle(companies_list)

    output = {
        "metadata": {
            "total_companies": len(companies_list),
            "generation_date": datetime.now().strftime("%Y-%m-%d")
        },
        "companies": companies_list
    }

    return output


def save_to_json(data: dict, filename: str):
    """Writes dictionary to a compact JSON file."""
    with open(filename, 'w') as f:
        json.dump(data, f, separators=(',', ':'))
    print(f"Data saved to {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate agent dataset with a specific number of random companies.")
    parser.add_argument("--num_randoms", type=int, help=f"Number of random companies to include: {ALLOWED_RANDOMS}")

    if len(sys.argv) == 1:
        print("No --num_randoms argument provided.")
        while True:
            try:
                val = input(f"Enter number of random companies to include {ALLOWED_RANDOMS}: ")
                num_randoms = int(val)
                if num_randoms in ALLOWED_RANDOMS:
                    break
                print(f"Invalid choice. Must be one of {ALLOWED_RANDOMS}")
            except ValueError:
                print("Invalid input. Please enter a number.")
    else:
        args = parser.parse_args()
        if args.num_randoms is None or args.num_randoms not in ALLOWED_RANDOMS:
            print(f"Error: --num_randoms must be one of {ALLOWED_RANDOMS}")
            sys.exit(1)
        num_randoms = args.num_randoms

    print(f"Generating dataset with {num_randoms} random companies...")
    try:
        data = prepare_agent_data(num_randoms)
        output_filename = f"agent_data_{num_randoms}_randoms.json"
        save_to_json(data, output_filename)
        print("Done.")
    except Exception as e:
        print(f"Error generating data: {e}")