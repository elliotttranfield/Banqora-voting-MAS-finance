import asyncio
import json
from pathlib import Path
import argparse
from typing import List, Dict, Any, Union
from datetime import date
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
from tools.tools import (
    ratio_calculator,
    trend_analyser,
    get_price_range,
    get_returns,
    get_52w_stats,
    compare_performance,
)
# =============================================================================
# CONFIGURATION
# =============================================================================

# Configure the model client for local LLM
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

# Get current date for the system prompt
today = date.today().strftime("%Y-%m-%d")

# =============================================================================
# BASELINE AGENT TEMPLATE
# =============================================================================

prompt_file = Path(__file__).parent / "systemPrompts" / "baselineAgentSystemPrompt.txt"
with open(prompt_file, "r", encoding="utf-8") as f:
    system_prompt = f.read()

def create_baseline_agent(name: str) -> AssistantAgent:
    """Creates a worker agent using the baseline configuration and tools."""
    return AssistantAgent(
        name=name,
        model_client=model_client,
        system_message=BASELINE_SYSTEM_MESSAGE + "\n\nYOU HAVE TOOLS: Use `ratio_calculator`, `trend_analyser`, `get_price_range`, `get_returns`, `get_52w_stats`, and `compare_performance` to assist your analysis.",
        tools=[ratio_calculator, trend_analyser, get_price_range, get_returns, get_52w_stats, compare_performance],
    )
