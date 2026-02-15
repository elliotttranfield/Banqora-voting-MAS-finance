import asyncio
import json
import argparse
import os
from pydantic import BaseModel, Field
from typing import List, Tuple
from agents.baselineagent import create_baseline_agent, run_agent_with_timeout
from autogen_agentchat.messages import TextMessage


# =============================================================================
# PYDANTIC OUTPUT SCHEMA'S (forces agents outputs to be simple a list of "GAINER" or "LOSER")
# =============================================================================

class CompanySignal(BaseModel):
    ticker: str = Field(description="Company ticker symbol")
    signal: str = Field(description="GAINER or LOSER")

class BatchOutput(BaseModel):
    signals: List[CompanySignal]


# In the case where we had over a 10% failue rate we flagged the entire run as degrdaded and didnt include it in our overall results
class FullOutput(BaseModel):
    agent_name: str = Field(default="Single_Agent_Baseline")
    signals: List[CompanySignal]
    failed_tickers: List[str] = Field(default_factory=list, description="Tickers excluded due to parse failure")

# =============================================================================
# DEFAULT CONFIG
# =============================================================================

BATCH_SIZE = 10
MAX_RETRIES = 2
AGENT_TIMEOUT_SECONDS = 300  # 5 minutes per batch


# =============================================================================
# LOADING DATA
# =============================================================================

def load_dataset(input_file: str) -> dict:
    with open(input_file, 'r') as f:
        return json.load(f)


def chunk_companies(companies: list, batch_size: int) -> list:
    """Splits company list into batches to accomodate for restritions created by tight context window."""
    return [companies[i:i + batch_size] for i in range(0, len(companies), batch_size)]


# =============================================================================
# PROMPTING
# =============================================================================

def build_batch_prompt(batch: list, additional_context: str = "") -> str:
    """
    Constructs the prompt for a single batch of companies.
    """
    batch_json = json.dumps(batch, indent=2)

    prompt = f"""Evaluate the following {len(batch)} companies for investment viability.
{additional_context}
COMPANY DATA:
{batch_json}

OUTPUT FORMAT — respond with exactly this JSON structure:
{{
    "signals": [
        {{"ticker": "SYNTH_001.US", "signal": "GAINER"}},
        {{"ticker": "SYNTH_002.US", "signal": "LOSER"}}
    ]
}}

You MUST include a signal for every company above. Signal must be exactly "GAINER" or "LOSER".
"""
    return prompt

# =============================================================================
# RUNTIME logic
# =============================================================================

def parse_agent_response(content: str, batch: list) -> Tuple[List[CompanySignal], bool]:
    """
    Parses agent response into CompanySignal objects.
    
    Returns:
        Tuple of (signals_list, success_bool).
        On failure, signals have signal="UNKNOWN" so caller can handle them
        without introducing systematic bias.
    """
    # Clean markdown fences
    clean = content.replace("```json", "").replace("```", "").strip()

    # Find JSON object
    start = clean.find('{')
    end = clean.rfind('}') + 1
    if start == -1 or end == 0:
        print("  WARNING: Could not find JSON in response.")
        return [CompanySignal(ticker=c["ticker"], signal="UNKNOWN") for c in batch], False

    try:
        data = json.loads(clean[start:end])
        parsed = BatchOutput(**data)
        results = []
        for s in parsed.signals:
            if s.signal.upper() not in ("GAINER", "LOSER"):
                s.signal = "UNKNOWN"
            else:
                s.signal = s.signal.upper()
            results.append(s)
        return results, True

    except Exception as e:
        print(f"  WARNING: Failed to parse response: {e}")
        return [CompanySignal(ticker=c["ticker"], signal="UNKNOWN") for c in batch], False


def resolve_unknowns(signals: List[CompanySignal]) -> Tuple[List[CompanySignal], List[str]]:
    """ Separates valid signals from unresolvable ones then returns a tuple of (valid_signals, failed_tickers)"""
    valid = []
    failed = []
    for s in signals:
        if s.signal in ("GAINER", "LOSER"):
            valid.append(s)
        else:
            failed.append(s.ticker)
            print(f"  ERROR: {s.ticker} could not be classified. Excluded from results.")
    return valid, failed

async def run_single_agent_baseline(input_file: str, output_file: str):
    """Runs the single-agent baseline with batched input, retry logic, and cross-batch context."""

    dataset = load_dataset(input_file)
    companies = dataset.get("companies", [])
    total = len(companies)
    print(f"Loaded {total} companies from {input_file}")

    batches = chunk_companies(companies, BATCH_SIZE)
    print(f"Split into {len(batches)} batches of up to {BATCH_SIZE}")

    all_signals: List[CompanySignal] = []
    running_summary: List[str] = []
    total_fallbacks = 0

    for i, batch in enumerate(batches):
        tickers = [c["ticker"] for c in batch]
        print(f"\n--- Batch {i + 1}/{len(batches)} ({len(batch)} companies) ---")
        print(f"    Tickers: {', '.join(tickers)}")

        # Build cross-batch context from previous results
        additional_context = ""
        if running_summary:
            additional_context = "\nPREVIOUS BATCH RESULTS (for relative context only):\n"
            additional_context += "\n".join(running_summary[-20:])  # Last 20 companies max
            additional_context += "\n\nUse this context to calibrate your threshold, not to re-evaluate.\n"

        prompt = build_batch_prompt(batch, additional_context=additional_context)

        # Retry loop
        batch_signals = None
        success = False

        for attempt in range(MAX_RETRIES + 1):
            try:
                agent = create_baseline_agent("Baseline_Analyst", companies_data=batch)

                response = await asyncio.wait_for(
                    agent.on_messages(
                        [TextMessage(content=prompt, source="user")],
                        cancellation_token=None
                    ),
                    timeout=AGENT_TIMEOUT_SECONDS
                )

                content = response.chat_message.content
                batch_signals, success = parse_agent_response(content, batch)

                if success:
                    break
                elif attempt < MAX_RETRIES:
                    print(f"  Parse failed, retry {attempt + 1}/{MAX_RETRIES}...")

            except asyncio.TimeoutError:
                print(f"  TIMEOUT on attempt {attempt + 1} after {AGENT_TIMEOUT_SECONDS}s")
                if attempt < MAX_RETRIES:
                    print(f"  Retrying...")

            except Exception as e:
                print(f"  ERROR on attempt {attempt + 1}: {e}")
                if attempt < MAX_RETRIES:
                    print(f"  Retrying...")

        # If all retries failed, create UNKNOWN signals
        if batch_signals is None:
            print(f"  All {MAX_RETRIES + 1} attempts failed for batch {i + 1}.")
            batch_signals = [CompanySignal(ticker=c["ticker"], signal="UNKNOWN") for c in batch]

        # Check for missing tickers (agent returned JSON but skipped some companies)
        returned_tickers = {s.ticker for s in batch_signals}
        for c in batch:
            if c["ticker"] not in returned_tickers:
                print(f"  WARNING: Agent missed {c['ticker']}. Marking as UNKNOWN.")
                batch_signals.append(CompanySignal(ticker=c["ticker"], signal="UNKNOWN"))

        # Resolve any UNKNOWN signals with unbiased alternating fallback
        batch_fallbacks = resolve_unknowns(batch_signals)
        total_fallbacks += batch_fallbacks

        all_signals.extend(batch_signals)

        # Update running summary for cross-batch context
        for s in batch_signals:
            running_summary.append(f"{s.ticker}: {s.signal}")

        # Print batch summary
        gainers = sum(1 for s in batch_signals if s.signal == "GAINER")
        losers = sum(1 for s in batch_signals if s.signal == "LOSER")
        print(f"    Results: {gainers} GAINERS, {losers} LOSERS"
              + (f", {batch_fallbacks} via fallback" if batch_fallbacks > 0 else ""))

    # Build final output
    output = FullOutput(signals=all_signals, fallback_count=total_fallbacks)

    with open(output_file, 'w') as f:
        f.write(output.model_dump_json(indent=2))

    print(f"\n{'='*60}")
    print(f"Done. {len(all_signals)} signals saved to {output_file}")
    gainers = sum(1 for s in all_signals if s.signal == "GAINER")
    print(f"Total: {gainers} GAINERS, {len(all_signals) - gainers} LOSERS")
    if total_fallbacks > 0:
        print(f"WARNING: {total_fallbacks} signals were assigned via fallback "
              f"({total_fallbacks/len(all_signals)*100:.1f}% of total)")
    print(f"{'='*60}")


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