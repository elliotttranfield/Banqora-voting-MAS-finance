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

#creating the model_client object that is then used for creating an agent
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
# BASELINE AGENT (for single-agent method)
# =============================================================================

def create_baseline_agent(name: str, companies_data: List[Dict[str, Any]]) -> AssistantAgent:
    """
    Creates a worker agent using the baseline configuration and tools.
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
# MAS AGENT (for voting and meta-model methods, note both agents have the exact same tools and setup with only the systen prompt being adjusted to adjust to the assigned metrics)
# =============================================================================

def create_mas_agent(name: str, companies_data: List[Dict[str, Any]], assigned_metrics: List[str]) -> AssistantAgent:
    """Creates a MAS worker agent with a system prompt tailored to its assigned metrics. 
    The prompt dynamically lists only the metrics this agent has access to and instructs it to produce a ranked list of the companies based on the assigned metrics.
    Args:
        name: Agent name (e.g., "Voting_Agent_0")
        companies_data: Pre-filtered company data for this agent that comes out of load_dataMAS.py
        assigned_metrics: List of fundamental metric names assigned to this agent that comes out of load_dataMAS.py
    """
    if not companies_data:
        raise ValueError("companies_data is required. Agent cannot function without fundamental data.")
    if not assigned_metrics:
        raise ValueError("assigned_metrics is required. Agent needs to know which metrics it has.")

    today = date.today().strftime("%Y-%m-%d")

    # Build the dynamic metric description block
    metrics_desc_lines = []
    for metric in assigned_metrics:
        desc = METRIC_DESCRIPTIONS.get(metric, f"{metric} — (no description available)")
        metrics_desc_lines.append(f"- {desc}")
    assigned_metrics_description = "\n".join(metrics_desc_lines)

    # Build the metric list string for trend_analyser hint
    assigned_metrics_list = json.dumps(assigned_metrics)

    # Format the MAS prompt with dynamic injections
    system_prompt = _mas_prompt_template.format(
        today=today,
        assigned_metrics_description=assigned_metrics_description,
        assigned_metrics_list=assigned_metrics_list,
    )

    agent_tools = create_tools_factory(companies_data)

    return AssistantAgent(
        name=name,
        model_client=model_client,
        system_message=system_prompt,
        tools=agent_tools,
    )