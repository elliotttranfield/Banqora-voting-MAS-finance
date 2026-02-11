import pandas as pd
import os
from typing import Dict, Union

# Load once at module level
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "CoreInformation")

df_fundamentals = pd.read_csv(os.path.join(DATA_DIR, "quarterly_fundamentals_anonymized.csv"))
df_prices = pd.read_csv(os.path.join(DATA_DIR, "prices_anonymized.csv"))


def ratio_calculator(ticker: str, date: str) -> Dict[str, Union[float, str]]:
    """
    Calculates key financial ratios for a company at a given quarter.

    Args:
        ticker: Company ticker (e.g., "SYNTH_001.US")
        date: Quarter end date (e.g., "2024-09-30")

    Returns:
        Dictionary of calculated ratios.
    """
    row = df_fundamentals[
        (df_fundamentals['ticker'] == ticker) &
        (df_fundamentals['date'] == date)
    ]
    if row.empty:
        return {"error": "No data found"}

    row = row.iloc[0]
    results = {"ticker": ticker, "date": date}

    rev = row.get('revenue')
    net_inc = row.get('net_income')
    assets = row.get('total_assets')
    equity = row.get('total_stockholder_equity')
    liabilities = row.get('total_liabilities')
    curr_assets = row.get('total_current_assets')
    curr_liab = row.get('total_current_liabilities')

    if rev and net_inc:
        results['profit_margin'] = net_inc / rev
    else:
        results['profit_margin'] = "N/A"

    if net_inc and equity and equity != 0:
        results['roe'] = net_inc / equity
    else:
        results['roe'] = "N/A"

    if net_inc and assets and assets != 0:
        results['roa'] = net_inc / assets
    else:
        results['roa'] = "N/A"

    if liabilities and equity and equity != 0:
        results['debt_to_equity'] = liabilities / equity
    else:
        results['debt_to_equity'] = "N/A"

    if curr_assets and curr_liab and curr_liab != 0:
        results['current_ratio'] = curr_assets / curr_liab
    else:
        results['current_ratio'] = "N/A"

    return results


def trend_analyser(ticker: str, metric: str) -> dict:
    """
    Calculates QoQ growth rates for a specific metric.

    Args:
        ticker: Company ticker (e.g., "SYNTH_001.US")
        metric: Fundamental metric name (e.g., "revenue", "net_income")

    Returns:
        Dictionary with growth rates.
    """
    comp = df_fundamentals[df_fundamentals['ticker'] == ticker].sort_values('date')
    values = comp[metric].dropna().tolist()

    if len(values) < 2:
        return {"error": "Not enough data points for trend analysis"}

    results = {"ticker": ticker, "metric": metric}

    latest = values[-1]
    prev = values[-2]

    if prev != 0:
        results['latest_qoq_growth'] = (latest - prev) / abs(prev)
    else:
        results['latest_qoq_growth'] = "N/A (Div by Zero)"

    if len(values) > 2:
        if values[0] != 0:
            results['total_period_growth'] = (latest - values[0]) / abs(values[0])
        else:
            results['total_period_growth'] = "N/A (Start is Zero)"

    return results


def get_price_range(ticker: str, start_date: str, end_date: str) -> dict:
    """Returns OHLCV data for a ticker between two dates."""
    mask = (df_prices['ticker'] == ticker) & (df_prices['date'] >= start_date) & (df_prices['date'] <= end_date)
    subset = df_prices[mask].to_dict(orient='records')
    return {"ticker": ticker, "records": subset, "count": len(subset)}


def get_returns(ticker: str, period_days: int) -> dict:
    """Calculates price return over a given period in trading days."""
    comp = df_prices[df_prices['ticker'] == ticker].sort_values('date')
    if len(comp) < period_days:
        return {"error": "Not enough data"}
    latest = comp.iloc[-1]['adjusted_close']
    past = comp.iloc[-period_days]['adjusted_close']
    return {"ticker": ticker, "period_days": period_days, "return_pct": (latest - past) / past}


def get_52w_stats(ticker: str) -> dict:
    """Returns 52-week high, low, current price, and average volume."""
    comp = df_prices[df_prices['ticker'] == ticker].sort_values('date')
    recent_52w = comp.tail(252)
    return {
        "ticker": ticker,
        "high_52w": recent_52w['high'].max(),
        "low_52w": recent_52w['low'].min(),
        "current_price": recent_52w.iloc[-1]['close'],
        "avg_volume": recent_52w['volume'].mean()
    }


def compare_performance(tickers: list, period_days: int) -> dict:
    """Compares returns across multiple tickers, ranked best to worst."""
    results = []
    for t in tickers:
        r = get_returns(t, period_days)
        if "error" not in r:
            results.append(r)
    results.sort(key=lambda x: x['return_pct'], reverse=True)
    return {"period_days": period_days, "rankings": results}