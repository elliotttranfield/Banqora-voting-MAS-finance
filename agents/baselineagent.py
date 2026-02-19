import asyncio
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import date
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient

# =============================================================================
# CONFIGURATION
# =============================================================================
from tools.tools import create_tools_factory

# --- Model Client ---
model_client = OpenAIChatCompletionClient(
    model="local-model",
    base_url="http://127.0.0.1:1234/v1",
    api_key="placeholder",
    model_capabilities={
        "vision": False,
        "function_calling": True,
        "json_output": False,
        "structured_output": False
    }
)

# --- System Prompt Templates (loaded once, formatted per agent) ---
_baseline_prompt_file = Path(__file__).parent / "systemPrompts" / "baselineAgentSystemPrompt.txt"
with open(_baseline_prompt_file, "r", encoding="utf-8") as f:
    _baseline_prompt_template = f.read()

_mas_prompt_file = Path(__file__).parent / "systemPrompts" / "masAgentSystemPrompt.txt"
with open(_mas_prompt_file, "r", encoding="utf-8") as f:
    _mas_prompt_template = f.read()

_orchestrator_prompt_file = Path(__file__).parent / "systemPrompts" / "orchestratorSystemPrompt.txt"
with open(_orchestrator_prompt_file, "r", encoding="utf-8") as f:
    _orchestrator_prompt_template = f.read()


# =============================================================================
# METRIC DESCRIPTIONS (for dynamic injection into MAS prompt)
# =============================================================================

METRIC_DESCRIPTIONS = {
    "revenue": "revenue — Total revenue",
    "cost_of_revenue": "cost_of_revenue — Cost of goods sold",
    "gross_profit": "gross_profit — Revenue minus cost of revenue",
    "operating_income": "operating_income — Income from operations",
    "ebitda": "ebitda — Earnings before interest, tax, depreciation, amortization",
    "net_income": "net_income — Bottom-line profit/loss",
    "total_assets": "total_assets — Total assets",
    "total_current_assets": "total_current_assets — Current assets (liquid within 1 year)",
    "cash": "cash — Cash and cash equivalents",
    "total_liabilities": "total_liabilities — Total liabilities",
    "total_current_liabilities": "total_current_liabilities — Current liabilities (due within 1 year)",
    "long_term_debt": "long_term_debt — Long-term debt obligations",
    "short_term_debt": "short_term_debt — Short-term debt obligations",
    "total_stockholder_equity": "total_stockholder_equity — Total shareholder equity",
    "retained_earnings": "retained_earnings — Cumulative retained earnings",
    "intangible_assets": "intangible_assets — Intangible asset value",
    "goodwill": "goodwill — Goodwill from acquisitions",
    "operating_cash_flow": "operating_cash_flow — Cash from operations",
    "investing_cash_flow": "investing_cash_flow — Cash used in investing activities",
    "financing_cash_flow": "financing_cash_flow — Cash from financing activities",
    "free_cash_flow": "free_cash_flow — Operating cash flow minus capital expenditures",
    "capital_expenditures": "capital_expenditures — Capital spending",
}


# =============================================================================
# TASK-SPECIFIC PROMPT BLOCKS
# =============================================================================

TASK_VOTING = {
    "task_description": """YOUR PRIMARY TASK:
Rank ALL provided companies from MOST viable (rank 1) to LEAST viable (rank N) for investment, based on your assigned fundamental metrics and pricing data.

This is a RANKING task, not a binary classification. You must produce a complete ordering of every company. Rank 1 = strongest investment candidate. Rank N = weakest.

RANKING GUIDANCE:
- Assess each company using ONLY your assigned metrics and pricing tools
- Compare companies RELATIVE to each other within this universe
- Consider: trend direction, magnitude of growth/decline, consistency across quarters, and pricing context
- If two companies look identical on your metrics, use pricing data to differentiate
- Every company MUST receive a unique rank (no ties in your output)""",

    "output_format": """Respond with a JSON object matching this exact schema:
{{
    "rankings": [
        {{"ticker": "SYNTH_001.US", "rank": 1}},
        {{"ticker": "SYNTH_002.US", "rank": 2}},
        ...
    ]
}}

You MUST include a ranking for EVERY company. Ranks must be integers from 1 to N with no gaps or duplicates."""
}

TASK_META_MODEL = {
    "task_description": """YOUR PRIMARY TASK:
Evaluate ALL provided companies as candidates for investment. For each company, determine whether it is viable for investment (GAINER) or not (LOSER), based on your assigned fundamental metrics and pricing data.

CLASSIFICATION GUIDANCE:
- Assess each company using ONLY your assigned metrics and pricing tools
- Compare companies RELATIVE to each other within this universe
- Consider: trend direction, magnitude of growth/decline, consistency across quarters, and pricing context
- Be decisive — every company must receive a clear GAINER or LOSER classification""",

    "output_format": """Respond with a JSON object matching this exact schema:
{{
    "signals": [
        {{"ticker": "SYNTH_001.US", "signal": "GAINER"}},
        {{"ticker": "SYNTH_002.US", "signal": "LOSER"}}
    ]
}}

You MUST include a signal for EVERY company. Signal must be exactly "GAINER" or "LOSER"."""
}


# =============================================================================
# BASELINE AGENT (for single-agent method)
# =============================================================================

def create_baseline_agent(name: str, companies_data: List[Dict[str, Any]]) -> AssistantAgent:
    """
    Creates a worker agent using the baseline configuration and tools.
    Uses the full system prompt with all metrics listed.
    """
    if not companies_data:
        raise ValueError("companies_data is required. Agent cannot function without fundamental data.")

    today = date.today().strftime("%Y-%m-%d")
    system_prompt = _baseline_prompt_template.format(today=today)
    agent_tools = create_tools_factory(companies_data)

    return AssistantAgent(
        name=name,
        model_client=model_client,
        system_message=system_prompt,
        tools=agent_tools,
    )


# =============================================================================
# MAS AGENT (for voting and meta-model sub-agents)
# =============================================================================

def create_mas_agent(
    name: str,
    companies_data: List[Dict[str, Any]],
    assigned_metrics: List[str],
    task: str = "voting",
) -> AssistantAgent:
    """
    Creates a MAS worker agent with a system prompt tailored to its assigned metrics
    and the specific task (voting = ranked list, meta_model = binary classification).

    Args:
        name: Agent name (e.g., "Voting_Agent_0" or "MetaModel_Agent_0")
        companies_data: Pre-filtered company data for this agent
        assigned_metrics: List of fundamental metric names assigned to this agent
        task: "voting" for ranked list output, "meta_model" for GAINER/LOSER output
    """
    if not companies_data:
        raise ValueError("companies_data is required.")
    if not assigned_metrics:
        raise ValueError("assigned_metrics is required.")
    if task not in ("voting", "meta_model"):
        raise ValueError(f"task must be 'voting' or 'meta_model', got '{task}'")

    today = date.today().strftime("%Y-%m-%d")

    # Build dynamic metric description block
    metrics_desc_lines = []
    for metric in assigned_metrics:
        desc = METRIC_DESCRIPTIONS.get(metric, f"{metric} — (no description available)")
        metrics_desc_lines.append(f"- {desc}")
    assigned_metrics_description = "\n".join(metrics_desc_lines)

    # Build metric list string for trend_analyser hint
    assigned_metrics_list = json.dumps(assigned_metrics)

    # Select task-specific blocks
    task_blocks = TASK_VOTING if task == "voting" else TASK_META_MODEL

    # Format the MAS prompt with all dynamic injections
    system_prompt = _mas_prompt_template.format(
        today=today,
        assigned_metrics_description=assigned_metrics_description,
        assigned_metrics_list=assigned_metrics_list,
        task_description=task_blocks["task_description"],
        output_format=task_blocks["output_format"],
    )

    agent_tools = create_tools_factory(companies_data)

    return AssistantAgent(
        name=name,
        model_client=model_client,
        system_message=system_prompt,
        tools=agent_tools,
    )


# =============================================================================
# ORCHESTRATOR AGENT (for meta-model method only)
# =============================================================================

def create_orchestrator_agent(name: str, n_agents: int) -> AssistantAgent:
    """
    Creates the orchestrator agent for the meta-model method.
    No tools, no company data — purely synthesises sub-agent outputs.

    Args:
        name: Agent name (e.g., "Orchestrator")
        n_agents: Number of sub-agents (used to set max_agent_id in prompt)
    """
    today = date.today().strftime("%Y-%m-%d")

    system_prompt = _orchestrator_prompt_template.format(
        today=today,
        max_agent_id=n_agents - 1,
    )

    return AssistantAgent(
        name=name,
        model_client=model_client,
        system_message=system_prompt,
        tools=[],  # No tools — synthesis only
    )