import pandas as pd
import os
from typing import Dict, Union, List, Any

# Load once at module level
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data/raw")

df_prices = pd.read_csv(os.path.join(DATA_DIR, "prices_anonymized.csv"))

# =============================================================================
# Tools for agents to use on quanterly fundemantals how they see fit (We expose quaterly fundamental data to agents as an input so these tools do not require loading in the CSV)
# =============================================================================

# Global context: will be set by agent with companies data
_companies_context = None

def set_companies_context(companies_data: List[Dict[str, Any]]):
    """
    Set the global context with structured company data from agent.
    
    Args:
        companies_data: List of company dicts with structure:
            {
                "ticker": "SYNTH_001.US",
                "company_name": "Company Name",
                "quarterly_fundamentals": [
                    {"date": "2024-12-31", "revenue": 1000, ...},
                    ...
                ]
            }
    """
    global _companies_context
    _companies_context = {c['ticker']: c for c in companies_data}


def _get_quarterly_data(ticker: str, date: str) -> Dict[str, Any]:
    """Helper: retrieve a single quarter's data for a ticker."""
    if _companies_context is None or ticker not in _companies_context:
        return {}
    
    company = _companies_context[ticker]
    for quarter in company['quarterly_fundamentals']:
        if quarter.get('date') == date:
            return quarter
    return {}


def _get_all_quarterly_data(ticker: str) -> List[Dict[str, Any]]:
    """Helper: retrieve all quarters for a ticker, sorted by date."""
    if _companies_context is None or ticker not in _companies_context:
        return []
    
    company = _companies_context[ticker]
    quarters = company['quarterly_fundamentals']
    return sorted(quarters, key=lambda q: q.get('date', ''))


def ratio_calculator(ticker: str, date: str, ratios: List[str] = None) -> Dict[str, Any]:
    """..."""
    quarter_data = _get_quarterly_data(ticker, date)
    if not quarter_data:
        return {"error": f"No data found for {ticker} on {date}", "ticker": ticker, "date": date}

    results = {"ticker": ticker, "date": date}
    
    all_ratios = {
        "profit_margin": lambda d: d['net_income'] / d['revenue'] 
            if d.get('revenue') and d.get('net_income') else None,
        "gross_margin": lambda d: d['gross_profit'] / d['revenue'] 
            if d.get('revenue') and d.get('gross_profit') else None,
        "roe": lambda d: d['net_income'] / d['total_stockholder_equity'] 
            if d.get('total_stockholder_equity') and d['total_stockholder_equity'] != 0 and d.get('net_income') else None,
        "roa": lambda d: d['net_income'] / d['total_assets'] 
            if d.get('total_assets') and d['total_assets'] != 0 and d.get('net_income') else None,
        "debt_to_equity": lambda d: d['total_liabilities'] / d['total_stockholder_equity'] 
            if d.get('total_stockholder_equity') and d['total_stockholder_equity'] != 0 and d.get('total_liabilities') else None,
        "current_ratio": lambda d: d['total_current_assets'] / d['total_current_liabilities'] 
            if d.get('total_current_liabilities') and d['total_current_liabilities'] != 0 and d.get('total_current_assets') else None,
        "asset_turnover": lambda d: d['revenue'] / d['total_assets'] 
            if d.get('total_assets') and d['total_assets'] != 0 and d.get('revenue') else None,
        "fcf_margin": lambda d: d['free_cash_flow'] / d['revenue'] 
            if d.get('revenue') and d.get('free_cash_flow') else None,
    }
    
    ratios_to_calc = ratios if ratios else list(all_ratios.keys())
    
    for ratio_name in ratios_to_calc:
        if ratio_name not in all_ratios:
            results[ratio_name] = "N/A (unknown ratio)"
            continue
        
        try:
            value = all_ratios[ratio_name](quarter_data)
            results[ratio_name] = value if value is not None else "N/A (missing data)"
        except (KeyError, TypeError, ZeroDivisionError):
            results[ratio_name] = "N/A (missing data)"
    
    return results


def trend_analyser(ticker: str, metrics: Union[str, List[str]]) -> Dict[str, Any]:
    """
    Calculates QoQ and period growth rates for one or more metrics.

    Args:
        ticker: Company ticker (e.g., "SYNTH_001.US")
        metrics: Single metric name (string) or list of metric names.
                e.g., "revenue" or ["revenue", "net_income", "free_cash_flow"]

    Returns:
        Dictionary with growth rates for each metric.
    """
    quarters = _get_all_quarterly_data(ticker)
    if not quarters:
        return {"error": f"No data found for {ticker}", "ticker": ticker}
    
    if isinstance(metrics, str):
        metrics = [metrics]
    
    results = {"ticker": ticker}
    
    for metric in metrics:
        metric_results = {}
        values = [q.get(metric) for q in quarters if q.get(metric) is not None]
        
        if len(values) < 2:
            metric_results["error"] = f"Not enough data points for {metric}"
        else:
            latest = values[-1]
            prev = values[-2]
            
            # Latest QoQ growth
            if prev != 0:
                metric_results['latest_qoq_growth'] = (latest - prev) / abs(prev)
            else:
                metric_results['latest_qoq_growth'] = None
            
            # Total period growth
            if values[0] != 0:
                metric_results['total_period_growth'] = (latest - values[0]) / abs(values[0])
            else:
                metric_results['total_period_growth'] = None
            
            metric_results['data_points'] = len(values)
        
        results[metric] = metric_results
    
    return results

# =============================================================================
# Pricing Tools (This reads directly from the df as we never expose the RAW pricing data to the agents for context window efficency)
# =============================================================================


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