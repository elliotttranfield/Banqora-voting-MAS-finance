import asyncio
import json
import argparse
import os
from pydantic import BaseModel, Field
from typing import List, Dict, Tuple, Optional
from agents.baselineagent import create_mas_agent
from autogen_agentchat.messages import TextMessage


# =============================================================================
# PYDANTIC OUTPUT SCHEMAS (Ensures the agents output a ranked list as described in the paper)
# =============================================================================

class CompanyRanking(BaseModel):
    ticker: str = Field(description="Company ticker symbol")
    rank: int = Field(description="Rank from 1 (best) to N (worst)")


class AgentRankingOutput(BaseModel):
    rankings: List[CompanyRanking]


class CompanyBordaResult(BaseModel):
    ticker: str
    borda_score: int
    final_rank: int
    signal: str = Field(description="GAINER or LOSER based on threshold")


class AgentSummary(BaseModel):
    agent_id: int
    agent_name: str
    assigned_metrics: List[str]
    status: str = Field(description="success or failed")
    rankings: Optional[List[CompanyRanking]] = None


class VotingOutput(BaseModel):
    method: str = Field(default="Voting_MAS_Borda_Count")
    n_agents: int
    n_companies: int
    threshold_mode: str = Field(description="'median' or 'top_n'")
    threshold_value: Optional[int] = Field(default=None, description="If top_n, the number of top companies classified as GAINER")
    successful_agents: int
    failed_agents: int
    failed_agent_ids: List[int] = Field(default_factory=list)
    agent_summaries: List[AgentSummary]
    borda_results: List[CompanyBordaResult]


# =============================================================================
# CONFIGURATION
# =============================================================================

MAX_RETRIES = 2
AGENT_TIMEOUT_SECONDS = 300  # 5 minutes per agent


# =============================================================================
# LOADING DATA
# =============================================================================

def load_dataset(input_file: str) -> dict:
    with open(input_file, 'r') as f:
        return json.load(f)

# =============================================================================
# PROMPTING
# =============================================================================

def build_ranking_prompt(companies_data: List[Dict]) -> str:
    """
    Constructs the user prompt for an MAS agent.
    Kept minimal — role, metric scope, ranking instructions, and tool guidance
    are all in the system prompt.
    """
    company_json = json.dumps(companies_data, indent=2)
    n = len(companies_data)

    prompt = f"""Rank the following {n} companies from most viable (rank 1) to least viable (rank {n}) for investment.

COMPANY DATA:
{company_json}

OUTPUT FORMAT — respond with exactly this JSON structure:
{{
    "rankings": [
        {{"ticker": "SYNTH_001.US", "rank": 1}},
        {{"ticker": "SYNTH_002.US", "rank": 2}},
        ...
    ]
}}

You MUST include a ranking for every company above. Ranks must be integers from 1 to {n} with no gaps or duplicates.
"""
    return prompt


def parse_ranking_response(
    content: str,
    expected_tickers: List[str],
) -> Tuple[Optional[List[CompanyRanking]], List[str]]:
    """
    Parses agent response into a validated ranked list.

    Returns:
        Tuple of (rankings_or_None, list_of_issues).
        If rankings is None, the entire agent output is unusable.
        Issues list contains warnings about fixable problems (duplicates, gaps, missing tickers).
    """
    issues = []
    n = len(expected_tickers)
    expected_set = set(expected_tickers)

    # Clean markdown fences
    clean = content.replace("```json", "").replace("```", "").strip()

    # Find JSON object
    start = clean.find('{')
    end = clean.rfind('}') + 1
    if start == -1 or end == 0:
        return None, ["Could not find JSON in response"]

    try:
        data = json.loads(clean[start:end])
        parsed = AgentRankingOutput(**data)
    except Exception as e:
        return None, [f"JSON parse/validation failed: {e}"]

    # --- Validate and repair ---

    # Deduplicate: keep first occurrence of each ticker
    seen_tickers = set()
    deduped = []
    for r in parsed.rankings:
        if r.ticker not in seen_tickers:
            seen_tickers.add(r.ticker)
            deduped.append(r)
        else:
            issues.append(f"Duplicate ticker {r.ticker} removed (kept first occurrence)")

    # Identify missing tickers
    missing = expected_set - seen_tickers
    if missing:
        issues.append(f"{len(missing)} missing tickers assigned median rank: {missing}")

    # Re-rank based on the order the agent provided (position = rank intent)
    # This handles non-contiguous or out-of-order rank values
    # We trust the ORDER the agent listed them in, not necessarily the rank numbers
    ranked_tickers = [r.ticker for r in deduped]

    # Assign clean contiguous ranks based on position
    final_rankings = []
    for i, ticker in enumerate(ranked_tickers):
        final_rankings.append(CompanyRanking(ticker=ticker, rank=i + 1))

    # Assign missing tickers the median rank (neutral position)
    if missing:
        median_rank = (n + 1) // 2
        for ticker in missing:
            final_rankings.append(CompanyRanking(ticker=ticker, rank=median_rank))
        issues.append(f"Missing tickers assigned neutral rank {median_rank}")

    return final_rankings, issues

# =============================================================================
# BORDA COUNT SCORING
# =============================================================================
def compute_borda_scores(
    all_rankings: Dict[int, List[CompanyRanking]],
    n_companies: int,
    failed_agent_ids: List[int],
) -> Dict[str, int]:
    """
    Computes Borda count scores from multiple agent rankings.

    For M companies, a company ranked at position r receives (M + 1) - r points.
    Scores are summed across all successful agents.
    Failed agents are excluded entirely.

    Args:
        all_rankings: Dict mapping agent_id -> list of CompanyRanking
        n_companies: Total number of companies (M)
        failed_agent_ids: Agent IDs to exclude from scoring

    Returns:
        Dict mapping ticker -> total Borda score
    """
    scores: Dict[str, int] = {}

    for agent_id, rankings in all_rankings.items():
        if agent_id in failed_agent_ids:
            continue

        for r in rankings:
            points = (n_companies + 1) - r.rank
            scores[r.ticker] = scores.get(r.ticker, 0) + points

    return scores


def apply_threshold(
    scores: Dict[str, int],
    mode: str = "median",
    top_n: Optional[int] = None,
) -> List[CompanyBordaResult]:
    """
    Applies a threshold to Borda scores to classify companies as GAINER or LOSER.

    Args:
        scores: Dict mapping ticker -> Borda score
        mode: "median" for median-split, "top_n" for top N companies as GAINER
        top_n: Number of top companies to classify as GAINER (only used if mode="top_n")

    Returns:
        Sorted list of CompanyBordaResult (highest score first)
    """
    # Sort by score descending
    sorted_companies = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    if mode == "top_n" and top_n is not None:
        cutoff_count = top_n
    else:
        # Median split: top half = GAINER
        cutoff_count = len(sorted_companies) // 2

    results = []
    for i, (ticker, score) in enumerate(sorted_companies):
        signal = "GAINER" if i < cutoff_count else "LOSER"
        results.append(CompanyBordaResult(
            ticker=ticker,
            borda_score=score,
            final_rank=i + 1,
            signal=signal,
        ))

    return results


# =============================================================================
# MAIN RUNTIME LOGIC
# =============================================================================

async def run_voting_mas(
    input_file: str,
    output_file: str,
    threshold_mode: str = "median",
    top_n: Optional[int] = None,
):
    """
    Runs the decentralised voting MAS with Borda count aggregation.

    Each agent processes all companies with its assigned metric subset,
    produces a full ranking, and rankings are aggregated via Borda count.

    Args:
        input_file: Path to MAS dataset JSON from load_data_for_MAS_methods
        output_file: Path to save results
        threshold_mode: "median" or "top_n"
        top_n: Number of top companies as GAINER (only if threshold_mode="top_n")
    """
    dataset = load_dataset(input_file)
    metadata = dataset["metadata"]
    agent_datasets = dataset["agent_datasets"]
    n_agents = len(agent_datasets)
    n_companies = metadata["total_companies"]

    print(f"Loaded MAS dataset: {n_companies} companies, {n_agents} agents")
    print(f"Threshold mode: {threshold_mode}" + (f" (top {top_n})" if top_n else ""))

    # Get expected tickers from agent 0 (all agents see the same companies)
    expected_tickers = [c["ticker"] for c in agent_datasets[0]["companies"]]

    # --- Run each agent sequentially ---
    all_rankings: Dict[int, List[CompanyRanking]] = {}
    agent_summaries: List[AgentSummary] = []
    failed_agent_ids: List[int] = []

    for agent_data in agent_datasets:
        agent_id = agent_data["agent_id"]
        assigned_metrics = agent_data["assigned_metrics"]
        companies_data = agent_data["companies"]
        agent_name = f"Voting_Agent_{agent_id}"

        print(f"\n{'='*60}")
        print(f"Agent {agent_id}/{n_agents - 1}: {agent_name}")
        print(f"  Metrics: {assigned_metrics}")
        print(f"  Companies: {len(companies_data)}")

        # Retry loop
        rankings = None
        all_issues = []

        for attempt in range(MAX_RETRIES + 1):
            try:
                agent = create_mas_agent(
                    name=agent_name,
                    companies_data=companies_data,
                    assigned_metrics=assigned_metrics,
                )

                prompt = build_ranking_prompt(companies_data)

                response = await asyncio.wait_for(
                    agent.on_messages(
                        [TextMessage(content=prompt, source="user")],
                        cancellation_token=None,
                    ),
                    timeout=AGENT_TIMEOUT_SECONDS,
                )

                content = response.chat_message.content
                rankings, issues = parse_ranking_response(content, expected_tickers)
                all_issues.extend(issues)

                if rankings is not None:
                    break
                elif attempt < MAX_RETRIES:
                    print(f"  Parse failed (attempt {attempt + 1}), retrying...")

            except asyncio.TimeoutError:
                all_issues.append(f"Timeout on attempt {attempt + 1}")
                print(f"  TIMEOUT on attempt {attempt + 1} after {AGENT_TIMEOUT_SECONDS}s")
                if attempt < MAX_RETRIES:
                    print(f"  Retrying...")

            except Exception as e:
                all_issues.append(f"Error on attempt {attempt + 1}: {e}")
                print(f"  ERROR on attempt {attempt + 1}: {e}")
                if attempt < MAX_RETRIES:
                    print(f"  Retrying...")

        # Record result
        if rankings is not None:
            all_rankings[agent_id] = rankings
            status = "success"

            # Count how many tickers got the neutral/median rank
            median_rank = (n_companies + 1) // 2
            neutral_count = sum(1 for r in rankings if r.rank == median_rank)
            # Subtract 1 because one company legitimately holds the median rank
            imputed_neutral = max(0, neutral_count - 1)

            print(f"  SUCCESS: {len(rankings)} companies ranked")
            if imputed_neutral > 0:
                print(f"  NOTE: {imputed_neutral} companies assigned neutral rank (missing from agent output)")
            if all_issues:
                print(f"  Issues: {all_issues}")

            agent_summaries.append(AgentSummary(
                agent_id=agent_id,
                agent_name=agent_name,
                assigned_metrics=assigned_metrics,
                status=status,
                rankings=rankings,
            ))

        else:
            failed_agent_ids.append(agent_id)
            status = "failed"
            print(f"  FAILED after {MAX_RETRIES + 1} attempts. Agent excluded from Borda count.")
            print(f"  Issues: {all_issues}")

            agent_summaries.append(AgentSummary(
                agent_id=agent_id,
                agent_name=agent_name,
                assigned_metrics=assigned_metrics,
                status=status,
                rankings=None,
            ))

    # --- Compute Borda scores ---
    print(f"\n{'='*60}")
    print(f"Computing Borda count...")
    print(f"  Successful agents: {n_agents - len(failed_agent_ids)}/{n_agents}")
    if failed_agent_ids:
        print(f"  Failed agents (excluded): {failed_agent_ids}")

    scores = compute_borda_scores(all_rankings, n_companies, failed_agent_ids)

    # --- Apply threshold ---
    borda_results = apply_threshold(scores, mode=threshold_mode, top_n=top_n)

    # --- Build output ---
    output = VotingOutput(
        n_agents=n_agents,
        n_companies=n_companies,
        threshold_mode=threshold_mode,
        threshold_value=top_n if threshold_mode == "top_n" else None,
        successful_agents=n_agents - len(failed_agent_ids),
        failed_agents=len(failed_agent_ids),
        failed_agent_ids=failed_agent_ids,
        agent_summaries=agent_summaries,
        borda_results=borda_results,
    )

    # --- Save ---
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        f.write(output.model_dump_json(indent=2))

    # --- Print summary ---
    gainers = sum(1 for r in borda_results if r.signal == "GAINER")
    losers = sum(1 for r in borda_results if r.signal == "LOSER")

    print(f"\n{'='*60}")
    print(f"RESULTS")
    print(f"{'='*60}")
    print(f"Total companies scored: {len(borda_results)}")
    print(f"GAINERs: {gainers}")
    print(f"LOSERs:  {losers}")
    print(f"Successful agents: {n_agents - len(failed_agent_ids)}/{n_agents}")
    if failed_agent_ids:
        print(f"FAILED agents (excluded from scoring): {failed_agent_ids}")
        if len(failed_agent_ids) >= 3:
            print(f"WARNING: {len(failed_agent_ids)} agents failed. "
                  f"Consider excluding this run from results (>=3 failures).")
    print(f"\nTop 5 by Borda score:")
    for r in borda_results[:5]:
        print(f"  {r.final_rank}. {r.ticker}: {r.borda_score} pts -> {r.signal}")
    print(f"Bottom 5 by Borda score:")
    for r in borda_results[-5:]:
        print(f"  {r.final_rank}. {r.ticker}: {r.borda_score} pts -> {r.signal}")
    print(f"\nOutput saved to {output_file}")
    print(f"{'='*60}")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run decentralised voting MAS with Borda count aggregation"
    )
    parser.add_argument(
        "input_file",
        help="Path to MAS dataset JSON from load_data_for_MAS_methods"
    )
    parser.add_argument(
        "output_file",
        help="Path to save results (e.g., data/outputs/voting_results_0_randoms.json)"
    )
    parser.add_argument(
        "--threshold",
        type=str,
        default="median",
        choices=["median", "top_n"],
        help="Threshold mode: 'median' for median-split, 'top_n' for top N as GAINER (default: median)"
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=None,
        help="Number of top companies to classify as GAINER (only used with --threshold top_n)"
    )

    args = parser.parse_args()

    if not os.path.exists(args.input_file):
        print(f"Error: {args.input_file} not found")
        exit(1)

    if args.threshold == "top_n" and args.top_n is None:
        print("Error: --top_n required when --threshold is 'top_n'")
        exit(1)

    asyncio.run(run_voting_mas(
        input_file=args.input_file,
        output_file=args.output_file,
        threshold_mode=args.threshold,
        top_n=args.top_n,
    ))


## Median split (default) (python experiments/voting_model.py mas_data_0_randoms_5_agents.json data/outputs/voting_results_0_randoms.json)
## Top 10 as gainers (python experiments/voting_model.py mas_data_0_randoms_5_agents.json data/outputs/voting_results_0_randoms.json --threshold top_n --top_n 10)
