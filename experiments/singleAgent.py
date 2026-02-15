import asyncio
import json
import argparse
import os
from pydantic import BaseModel, Field
from typing import List
from agents.baselineagent import create_baseline_agent
from autogen_agentchat.messages import TextMessage


# =============================================================================
# PYDANTIC OUTPUT SCHEMA
# =============================================================================

class CompanySignal(BaseModel):
    ticker: str = Field(description="Company ticker symbol")
    signal: str = Field(description="GAINER or LOSER")

class BatchOutput(BaseModel):
    signals: List[CompanySignal]

class FullOutput(BaseModel):
    agent_name: str = Field(default="Single_Agent_Baseline")
    signals: List[CompanySignal]


# =============================================================================
# CONFIGURATION
# =============================================================================

BATCH_SIZE = 10


# =============================================================================
# RUNNER
# =============================================================================

def load_dataset(input_file: str) -> dict:
    with open(input_file, 'r') as f:
        return json.load(f)


def chunk_companies(companies: list, batch_size: int) -> list:
    """Splits company list into batches."""
    return [companies[i:i + batch_size] for i in range(0, len(companies), batch_size)]


def build_batch_prompt(batch: list) -> str:
    """Constructs the prompt for a single batch of companies."""
    # Compact JSON for the batch payload
    batch_json = json.dumps(batch, separators=(',', ':'))

    prompt = f"""Analyze the following {len(batch)} companies and determine which are viable for investment.

COMPANY DATA:
{batch_json}

INSTRUCTIONS:
1. Analyze each company's quarterly fundamentals carefully.
2. Use your tools (ratio_calculator, trend_analyser, get_returns, get_52w_stats, compare_performance) to supplement your analysis.
3. Use Chain-of-Thought reasoning to reconcile conflicting signals.
4. For EACH company, classify it as either GAINER (viable for investment) or LOSER (not viable).

Respond with a JSON object matching this exact schema:
{{
    "signals": [
        {{"ticker": "SYNTH_001.US", "signal": "GAINER"}},
        {{"ticker": "SYNTH_002.US", "signal": "LOSER"}}
    ]
}}

You MUST include a signal for every company listed above. Signal must be exactly "GAINER" or "LOSER".
"""
    return prompt


def parse_agent_response(content: str, batch: list) -> List[CompanySignal]:
    """Parses agent response into CompanySignal objects with fallback."""
    # Clean markdown fences
    clean = content.replace("```json", "").replace("```", "").strip()

    # Find JSON object
    start = clean.find('{')
    end = clean.rfind('}') + 1
    if start == -1 or end == 0:
        # Total failure — default all to LOSER
        print("  WARNING: Could not find JSON in response. Defaulting all to LOSER.")
        return [CompanySignal(ticker=c["ticker"], signal="LOSER") for c in batch]

    try:
        data = json.loads(clean[start:end])
        parsed = BatchOutput(**data)
        # Validate signals are GAINER or LOSER
        results = []
        for s in parsed.signals:
            if s.signal.upper() not in ("GAINER", "LOSER"):
                s.signal = "LOSER"
            else:
                s.signal = s.signal.upper()
            results.append(s)
        return results

    except Exception as e:
        print(f"  WARNING: Failed to parse response: {e}. Defaulting all to LOSER.")
        return [CompanySignal(ticker=c["ticker"], signal="LOSER") for c in batch]


async def run_single_agent_baseline(input_file: str, output_file: str):
    """Runs the single-agent baseline with batched input."""

    dataset = load_dataset(input_file)
    companies = dataset.get("companies", [])
    total = len(companies)
    print(f"Loaded {total} companies from {input_file}")

    batches = chunk_companies(companies, BATCH_SIZE)
    print(f"Split into {len(batches)} batches of up to {BATCH_SIZE}")

    all_signals: List[CompanySignal] = []

    for i, batch in enumerate(batches):
        tickers = [c["ticker"] for c in batch]
        print(f"\n--- Batch {i + 1}/{len(batches)} ({len(batch)} companies) ---")
        print(f"    Tickers: {', '.join(tickers)}")

        agent = create_baseline_agent("Baseline_Analyst")
        prompt = build_batch_prompt(batch)

        try:
            response = await agent.on_messages(
                [TextMessage(content=prompt, source="user")],
                cancellation_token=None
            )
            content = response.chat_message.content
            batch_signals = parse_agent_response(content, batch)

            # Check for missing tickers
            returned_tickers = {s.ticker for s in batch_signals}
            for c in batch:
                if c["ticker"] not in returned_tickers:
                    print(f"  WARNING: Agent missed {c['ticker']}. Defaulting to LOSER.")
                    batch_signals.append(CompanySignal(ticker=c["ticker"], signal="LOSER"))

            all_signals.extend(batch_signals)
            print(f"    Results: {sum(1 for s in batch_signals if s.signal == 'GAINER')} GAINERS, "
                  f"{sum(1 for s in batch_signals if s.signal == 'LOSER')} LOSERS")

        except Exception as e:
            print(f"  ERROR on batch {i + 1}: {e}. Defaulting all to LOSER.")
            for c in batch:
                all_signals.append(CompanySignal(ticker=c["ticker"], signal="LOSER"))

    # Build final output
    output = FullOutput(signals=all_signals)

    with open(output_file, 'w') as f:
        f.write(output.model_dump_json(indent=2))

    print(f"\nDone. {len(all_signals)} signals saved to {output_file}")
    gainers = sum(1 for s in all_signals if s.signal == "GAINER")
    print(f"Total: {gainers} GAINERS, {len(all_signals) - gainers} LOSERS")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run single-agent baseline evaluation")
    parser.add_argument("input_file", help="Path to JSON dataset from load_data.py")
    parser.add_argument("output_file", help="Path to save predictions")
    args = parser.parse_args()

    if not os.path.exists(args.input_file):
        print(f"Error: {args.input_file} not found")
        exit(1)

    asyncio.run(run_single_agent_baseline(args.input_file, args.output_file))