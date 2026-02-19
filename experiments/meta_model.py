import asyncio
import json
import argparse
import os
from pydantic import BaseModel, Field
from typing import List, Dict, Tuple, Optional
from agents.baselineagent import create_mas_agent, create_orchestrator_agent
from autogen_agentchat.messages import TextMessage


# =============================================================================
# PYDANTIC OUTPUT SCHEMAS
# =============================================================================

class CompanySignal(BaseModel):
    ticker: str = Field(description="Company ticker symbol")
    signal: str = Field(description="GAINER or LOSER")


class AgentSignalsOutput(BaseModel):
    signals: List[CompanySignal]


class OrchestratorQuestionItem(BaseModel):
    ticker: str
    question: str


class OrchestratorAgentQuestions(BaseModel):
    agent_id: int
    items: List[OrchestratorQuestionItem]


class OrchestratorQuestionsOutput(BaseModel):
    questions: List[OrchestratorAgentQuestions]


class AgentRevision(BaseModel):
    ticker: str
    signal: str = Field(description="GAINER or LOSER")


class AgentRevisionsOutput(BaseModel):
    revisions: List[AgentRevision]


class AgentSummary(BaseModel):
    agent_id: int
    agent_name: str
    assigned_metrics: List[str]
    round1_status: str = Field(description="success or failed")
    round1_signals: Optional[List[CompanySignal]] = None
    round2_status: Optional[str] = Field(default=None, description="success, failed, or skipped")
    round2_revisions: Optional[List[AgentRevision]] = None
    final_signals: Optional[List[CompanySignal]] = None


class MetaModelOutput(BaseModel):
    method: str = Field(default="Meta_Model_MAS")
    n_agents: int
    n_companies: int
    successful_agents_round1: int
    failed_agents_round1: int
    failed_agent_ids_round1: List[int] = Field(default_factory=list)
    orchestrator_round1_status: str
    orchestrator_round2_status: str
    agent_summaries: List[AgentSummary]
    final_signals: List[CompanySignal]


# =============================================================================
# CONFIGURATION
# =============================================================================

MAX_RETRIES = 2
AGENT_TIMEOUT_SECONDS = 300
ORCHESTRATOR_TIMEOUT_SECONDS = 300


# =============================================================================
# CORE FUNCTIONS
# =============================================================================

def load_dataset(input_file: str) -> dict:
    with open(input_file, 'r') as f:
        return json.load(f)


def build_classification_prompt(companies_data: List[Dict]) -> str:
    """
    Constructs the user prompt for a meta-model sub-agent (Round 1).
    Kept minimal — system prompt handles role, metrics, and output format.
    """
    company_json = json.dumps(companies_data, indent=2)
    n = len(companies_data)

    prompt = f"""Evaluate the following {n} companies for investment viability.

COMPANY DATA:
{company_json}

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


def parse_signals_response(
    content: str,
    expected_tickers: List[str],
) -> Tuple[Optional[List[CompanySignal]], List[str]]:
    """
    Parses agent GAINER/LOSER response.
    Returns (signals_or_None, issues).
    """
    issues = []
    expected_set = set(expected_tickers)

    clean = content.replace("```json", "").replace("```", "").strip()
    start = clean.find('{')
    end = clean.rfind('}') + 1

    if start == -1 or end == 0:
        return None, ["Could not find JSON in response"]

    try:
        data = json.loads(clean[start:end])
        parsed = AgentSignalsOutput(**data)
    except Exception as e:
        return None, [f"JSON parse/validation failed: {e}"]

    # Validate signals
    results = []
    seen_tickers = set()
    for s in parsed.signals:
        if s.ticker in seen_tickers:
            issues.append(f"Duplicate ticker {s.ticker} removed")
            continue
        seen_tickers.add(s.ticker)

        if s.signal.upper() not in ("GAINER", "LOSER"):
            issues.append(f"{s.ticker}: invalid signal '{s.signal}', excluded")
            continue

        results.append(CompanySignal(ticker=s.ticker, signal=s.signal.upper()))

    # Check for missing tickers
    missing = expected_set - seen_tickers
    if missing:
        issues.append(f"{len(missing)} missing tickers excluded: {missing}")

    return results, issues


def parse_orchestrator_questions(
    content: str,
    n_agents: int,
) -> Tuple[Optional[OrchestratorQuestionsOutput], List[str]]:
    """
    Parses orchestrator Round 1 output (questions for each agent).
    """
    issues = []

    clean = content.replace("```json", "").replace("```", "").strip()
    start = clean.find('{')
    end = clean.rfind('}') + 1

    if start == -1 or end == 0:
        return None, ["Could not find JSON in orchestrator response"]

    try:
        data = json.loads(clean[start:end])
        parsed = OrchestratorQuestionsOutput(**data)
    except Exception as e:
        return None, [f"Orchestrator JSON parse failed: {e}"]

    # Check all agents are represented
    agent_ids_present = {q.agent_id for q in parsed.questions}
    for i in range(n_agents):
        if i not in agent_ids_present:
            issues.append(f"No questions for agent {i} — will send generic confirmation request")

    return parsed, issues


def parse_revisions_response(content: str) -> Tuple[Optional[List[AgentRevision]], List[str]]:
    """
    Parses sub-agent Round 2 response (revisions only).
    """
    issues = []

    clean = content.replace("```json", "").replace("```", "").strip()
    start = clean.find('{')
    end = clean.rfind('}') + 1

    if start == -1 or end == 0:
        return None, ["Could not find JSON in revision response"]

    try:
        data = json.loads(clean[start:end])
        parsed = AgentRevisionsOutput(**data)
    except Exception as e:
        return None, [f"Revision JSON parse failed: {e}"]

    valid_revisions = []
    for r in parsed.revisions:
        if r.signal.upper() not in ("GAINER", "LOSER"):
            issues.append(f"Invalid revision signal for {r.ticker}: '{r.signal}'")
            continue
        valid_revisions.append(AgentRevision(ticker=r.ticker, signal=r.signal.upper()))

    return valid_revisions, issues


def build_orchestrator_round1_prompt(
    agent_outputs: Dict[int, List[CompanySignal]],
    agent_metrics: Dict[int, List[str]],
    failed_agent_ids: List[int],
) -> str:
    """
    Builds the Round 1 prompt for the orchestrator with all sub-agent outputs.
    """
    sections = []

    for agent_id in sorted(agent_outputs.keys()):
        metrics = agent_metrics.get(agent_id, [])
        signals = agent_outputs[agent_id]
        gainers = [s.ticker for s in signals if s.signal == "GAINER"]
        losers = [s.ticker for s in signals if s.signal == "LOSER"]

        section = f"""AGENT {agent_id} (metrics: {', '.join(metrics)}):
  GAINERs ({len(gainers)}): {', '.join(gainers)}
  LOSERs ({len(losers)}): {', '.join(losers)}"""
        sections.append(section)

    if failed_agent_ids:
        sections.append(f"\nFAILED AGENTS (no output available): {failed_agent_ids}")

    all_outputs = "\n\n".join(sections)

    prompt = f"""Below are the investment classifications from all sub-agents. Each agent analysed all companies using a different subset of fundamental metrics.

{all_outputs}

ROUND 1 TASK:
Review all agent outputs. Identify companies where there is significant disagreement or where classifications seem questionable. Then produce targeted clarifying questions for EACH agent.

Respond with the JSON question structure as specified in your instructions. You must include questions for every agent (agent_id 0 through {max(agent_outputs.keys())}).
"""
    return prompt


def build_round2_questions_for_agent(
    questions: Optional[OrchestratorAgentQuestions],
) -> str:
    """
    Builds the Round 2 message to send to a specific sub-agent.
    """
    if questions is None or len(questions.items) == 0:
        return """The Investment Committee Director has reviewed your classifications.

Please confirm or revise any classifications you are uncertain about.

Respond with a JSON object listing ONLY companies you want to change:
{
    "revisions": [
        {"ticker": "SYNTH_001.US", "signal": "GAINER"},
        {"ticker": "SYNTH_002.US", "signal": "LOSER"}
    ]
}

If you stand by all your original classifications, respond with:
{"revisions": []}
"""

    question_lines = []
    for item in questions.items:
        question_lines.append(f"- {item.ticker}: {item.question}")

    questions_text = "\n".join(question_lines)

    return f"""The Investment Committee Director has reviewed your classifications and has the following questions:

{questions_text}

Please reconsider the companies mentioned above. Respond with a JSON object listing ONLY companies you want to change:
{{
    "revisions": [
        {{"ticker": "SYNTH_001.US", "signal": "GAINER"}},
        {{"ticker": "SYNTH_002.US", "signal": "LOSER"}}
    ]
}}

If you stand by all your original classifications after reconsidering, respond with:
{{"revisions": []}}
"""


def build_orchestrator_round2_prompt(
    agent_revisions: Dict[int, List[AgentRevision]],
    agent_round2_status: Dict[int, str],
) -> str:
    """
    Builds the Round 2 prompt for the orchestrator with all agent revisions.
    """
    sections = []

    for agent_id in sorted(agent_revisions.keys()):
        status = agent_round2_status.get(agent_id, "unknown")
        revisions = agent_revisions[agent_id]

        if status == "failed":
            sections.append(f"AGENT {agent_id}: Failed to respond in Round 2. Original classifications stand.")
        elif len(revisions) == 0:
            sections.append(f"AGENT {agent_id}: No revisions — stands by all original classifications.")
        else:
            revision_lines = [f"  {r.ticker}: changed to {r.signal}" for r in revisions]
            sections.append(f"AGENT {agent_id}: Revised {len(revisions)} companies:\n" + "\n".join(revision_lines))

    all_revisions = "\n\n".join(sections)

    return f"""All agents have responded to your clarifying questions. Here are their revisions:

{all_revisions}

ROUND 2 TASK:
Based on the original classifications AND these revisions, produce your FINAL investment classification for EVERY company. You have full authority to override any agent.

Respond with the JSON signals structure as specified in your instructions. You must include a signal for EVERY company.
"""


def apply_revisions(
    original_signals: List[CompanySignal],
    revisions: List[AgentRevision],
) -> List[CompanySignal]:
    """
    Applies revisions to an agent's original signal list.
    Returns a new list with revisions merged in.
    """
    revision_map = {r.ticker: r.signal for r in revisions}
    updated = []
    for s in original_signals:
        if s.ticker in revision_map:
            updated.append(CompanySignal(ticker=s.ticker, signal=revision_map[s.ticker]))
        else:
            updated.append(s)
    return updated


# =============================================================================
# MAIN RUNNER
# =============================================================================

async def run_meta_model(input_file: str, output_file: str):
    """
    Runs the centralised meta-model MAS with 2-round orchestrator protocol.

    Round 1: All sub-agents classify companies as GAINER/LOSER
    Orchestrator reviews, generates clarifying questions for each agent
    Round 2: Sub-agents revise, orchestrator produces final synthesis
    """
    dataset = load_dataset(input_file)
    metadata = dataset["metadata"]
    agent_datasets = dataset["agent_datasets"]
    n_agents = len(agent_datasets)
    n_companies = metadata["total_companies"]

    print(f"Loaded MAS dataset: {n_companies} companies, {n_agents} agents")

    expected_tickers = [c["ticker"] for c in agent_datasets[0]["companies"]]

    # =========================================================================
    # ROUND 1 — Sub-agent classifications
    # =========================================================================
    print(f"\n{'='*60}")
    print("ROUND 1: Sub-agent classifications")
    print(f"{'='*60}")

    agent_outputs: Dict[int, List[CompanySignal]] = {}
    agent_conversations: Dict[int, List[TextMessage]] = {}  # Maintain threads
    agent_instances: Dict[int, object] = {}  # Keep agent objects alive for Round 2
    agent_metrics_map: Dict[int, List[str]] = {}
    agent_summaries: List[AgentSummary] = []
    failed_agent_ids_round1: List[int] = []

    for agent_data in agent_datasets:
        agent_id = agent_data["agent_id"]
        assigned_metrics = agent_data["assigned_metrics"]
        companies_data = agent_data["companies"]
        agent_name = f"MetaModel_Agent_{agent_id}"
        agent_metrics_map[agent_id] = assigned_metrics

        print(f"\n  Agent {agent_id}/{n_agents - 1}: {agent_name}")
        print(f"    Metrics: {assigned_metrics}")

        signals = None
        all_issues = []

        for attempt in range(MAX_RETRIES + 1):
            try:
                agent = create_mas_agent(
                    name=agent_name,
                    companies_data=companies_data,
                    assigned_metrics=assigned_metrics,
                    task="meta_model",
                )

                prompt = build_classification_prompt(companies_data)
                user_msg = TextMessage(content=prompt, source="user")

                response = await asyncio.wait_for(
                    agent.on_messages([user_msg], cancellation_token=None),
                    timeout=AGENT_TIMEOUT_SECONDS,
                )

                content = response.chat_message.content
                signals, issues = parse_signals_response(content, expected_tickers)
                all_issues.extend(issues)

                if signals is not None:
                    # Store agent instance and conversation for Round 2
                    agent_instances[agent_id] = agent
                    agent_conversations[agent_id] = [
                        user_msg,
                        TextMessage(content=content, source=agent_name),
                    ]
                    break
                elif attempt < MAX_RETRIES:
                    print(f"    Parse failed (attempt {attempt + 1}), retrying...")

            except asyncio.TimeoutError:
                all_issues.append(f"Timeout attempt {attempt + 1}")
                print(f"    TIMEOUT attempt {attempt + 1}")
            except Exception as e:
                all_issues.append(f"Error attempt {attempt + 1}: {e}")
                print(f"    ERROR attempt {attempt + 1}: {e}")

        if signals is not None:
            agent_outputs[agent_id] = signals
            gainers = sum(1 for s in signals if s.signal == "GAINER")
            losers = sum(1 for s in signals if s.signal == "LOSER")
            print(f"    SUCCESS: {gainers} GAINERs, {losers} LOSERs")
            if all_issues:
                print(f"    Issues: {all_issues}")
        else:
            failed_agent_ids_round1.append(agent_id)
            print(f"    FAILED after {MAX_RETRIES + 1} attempts.")

    print(f"\n  Round 1 complete: {n_agents - len(failed_agent_ids_round1)}/{n_agents} agents succeeded")

    # =========================================================================
    # ORCHESTRATOR ROUND 1 — Generate clarifying questions
    # =========================================================================
    print(f"\n{'='*60}")
    print("ORCHESTRATOR ROUND 1: Generating clarifying questions")
    print(f"{'='*60}")

    orchestrator = create_orchestrator_agent("Orchestrator", n_agents=n_agents)
    orchestrator_round1_prompt = build_orchestrator_round1_prompt(
        agent_outputs, agent_metrics_map, failed_agent_ids_round1,
    )

    orch_r1_msg = TextMessage(content=orchestrator_round1_prompt, source="user")
    orchestrator_conversation = [orch_r1_msg]

    orchestrator_questions = None
    orch_r1_status = "failed"

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = await asyncio.wait_for(
                orchestrator.on_messages(orchestrator_conversation, cancellation_token=None),
                timeout=ORCHESTRATOR_TIMEOUT_SECONDS,
            )

            content = response.chat_message.content
            orchestrator_conversation.append(TextMessage(content=content, source="Orchestrator"))

            parsed_questions, issues = parse_orchestrator_questions(content, n_agents)

            if parsed_questions is not None:
                orchestrator_questions = parsed_questions
                orch_r1_status = "success"
                print(f"  SUCCESS: Generated questions for {len(parsed_questions.questions)} agents")
                for aq in parsed_questions.questions:
                    print(f"    Agent {aq.agent_id}: {len(aq.items)} questions")
                if issues:
                    print(f"  Issues: {issues}")
                break
            elif attempt < MAX_RETRIES:
                print(f"  Parse failed (attempt {attempt + 1}), retrying...")

        except asyncio.TimeoutError:
            print(f"  TIMEOUT attempt {attempt + 1}")
        except Exception as e:
            print(f"  ERROR attempt {attempt + 1}: {e}")

    if orchestrator_questions is None:
        print("  CRITICAL: Orchestrator failed to generate questions.")
        print("  Falling back: skipping Round 2, orchestrator will synthesise from Round 1 only.")

    # =========================================================================
    # ROUND 2 — Sub-agent revisions
    # =========================================================================
    print(f"\n{'='*60}")
    print("ROUND 2: Sub-agent revisions")
    print(f"{'='*60}")

    agent_revisions: Dict[int, List[AgentRevision]] = {}
    agent_round2_status: Dict[int, str] = {}

    # Build a lookup for orchestrator questions by agent_id
    questions_by_agent: Dict[int, OrchestratorAgentQuestions] = {}
    if orchestrator_questions is not None:
        for aq in orchestrator_questions.questions:
            questions_by_agent[aq.agent_id] = aq

    for agent_id in range(n_agents):
        agent_name = f"MetaModel_Agent_{agent_id}"

        # Skip agents that failed Round 1
        if agent_id in failed_agent_ids_round1:
            agent_round2_status[agent_id] = "skipped"
            agent_revisions[agent_id] = []
            print(f"\n  Agent {agent_id}: Skipped (failed Round 1)")
            continue

        print(f"\n  Agent {agent_id}: Sending clarifying questions...")

        # Get questions for this agent (may be None if orchestrator missed it)
        agent_questions = questions_by_agent.get(agent_id, None)
        round2_message = build_round2_questions_for_agent(agent_questions)

        # Send on the existing conversation thread
        conversation = agent_conversations.get(agent_id, [])
        conversation.append(TextMessage(content=round2_message, source="Orchestrator"))

        agent = agent_instances.get(agent_id)
        if agent is None:
            agent_round2_status[agent_id] = "failed"
            agent_revisions[agent_id] = []
            print(f"    No agent instance available. Skipping.")
            continue

        revisions = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = await asyncio.wait_for(
                    agent.on_messages(conversation, cancellation_token=None),
                    timeout=AGENT_TIMEOUT_SECONDS,
                )

                content = response.chat_message.content
                conversation.append(TextMessage(content=content, source=agent_name))

                revisions, issues = parse_revisions_response(content)
                if revisions is not None:
                    break
                elif attempt < MAX_RETRIES:
                    print(f"    Parse failed (attempt {attempt + 1}), retrying...")

            except asyncio.TimeoutError:
                print(f"    TIMEOUT attempt {attempt + 1}")
            except Exception as e:
                print(f"    ERROR attempt {attempt + 1}: {e}")

        if revisions is not None:
            agent_revisions[agent_id] = revisions
            agent_round2_status[agent_id] = "success"
            if len(revisions) > 0:
                print(f"    Revised {len(revisions)} companies")
            else:
                print(f"    No revisions — stands by original classifications")
        else:
            agent_revisions[agent_id] = []
            agent_round2_status[agent_id] = "failed"
            print(f"    FAILED — original classifications stand")

    # =========================================================================
    # ORCHESTRATOR ROUND 2 — Final synthesis
    # =========================================================================
    print(f"\n{'='*60}")
    print("ORCHESTRATOR ROUND 2: Final synthesis")
    print(f"{'='*60}")

    orch_r2_prompt = build_orchestrator_round2_prompt(agent_revisions, agent_round2_status)
    orchestrator_conversation.append(TextMessage(content=orch_r2_prompt, source="user"))

    final_signals = None
    orch_r2_status = "failed"

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = await asyncio.wait_for(
                orchestrator.on_messages(orchestrator_conversation, cancellation_token=None),
                timeout=ORCHESTRATOR_TIMEOUT_SECONDS,
            )

            content = response.chat_message.content
            final_signals, issues = parse_signals_response(content, expected_tickers)

            if final_signals is not None:
                orch_r2_status = "success"
                break
            elif attempt < MAX_RETRIES:
                print(f"  Parse failed (attempt {attempt + 1}), retrying...")

        except asyncio.TimeoutError:
            print(f"  TIMEOUT attempt {attempt + 1}")
        except Exception as e:
            print(f"  ERROR attempt {attempt + 1}: {e}")

    if final_signals is None:
        print("  CRITICAL: Orchestrator failed to produce final synthesis.")
        print("  No output will be generated for this run.")
        orch_r2_status = "failed"
        final_signals = []

    # =========================================================================
    # BUILD AGENT SUMMARIES
    # =========================================================================
    for agent_data in agent_datasets:
        agent_id = agent_data["agent_id"]
        agent_name = f"MetaModel_Agent_{agent_id}"
        assigned_metrics = agent_data["assigned_metrics"]

        r1_signals = agent_outputs.get(agent_id, None)
        r1_status = "failed" if agent_id in failed_agent_ids_round1 else "success"

        r2_revisions = agent_revisions.get(agent_id, None)
        r2_status = agent_round2_status.get(agent_id, None)

        # Compute final signals per agent (Round 1 + Round 2 revisions applied)
        final_agent_signals = None
        if r1_signals is not None:
            final_agent_signals = apply_revisions(
                r1_signals,
                r2_revisions if r2_revisions else [],
            )

        agent_summaries.append(AgentSummary(
            agent_id=agent_id,
            agent_name=agent_name,
            assigned_metrics=assigned_metrics,
            round1_status=r1_status,
            round1_signals=r1_signals,
            round2_status=r2_status,
            round2_revisions=r2_revisions,
            final_signals=final_agent_signals,
        ))

    # =========================================================================
    # SAVE OUTPUT
    # =========================================================================
    output = MetaModelOutput(
        n_agents=n_agents,
        n_companies=n_companies,
        successful_agents_round1=n_agents - len(failed_agent_ids_round1),
        failed_agents_round1=len(failed_agent_ids_round1),
        failed_agent_ids_round1=failed_agent_ids_round1,
        orchestrator_round1_status=orch_r1_status,
        orchestrator_round2_status=orch_r2_status,
        agent_summaries=agent_summaries,
        final_signals=final_signals,
    )

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        f.write(output.model_dump_json(indent=2))

    # =========================================================================
    # PRINT SUMMARY
    # =========================================================================
    gainers = sum(1 for s in final_signals if s.signal == "GAINER")
    losers = sum(1 for s in final_signals if s.signal == "LOSER")

    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"Total companies: {n_companies}")
    print(f"Final classifications: {gainers} GAINERs, {losers} LOSERs")
    print(f"Orchestrator Round 1: {orch_r1_status}")
    print(f"Orchestrator Round 2: {orch_r2_status}")
    print(f"Sub-agents Round 1: {n_agents - len(failed_agent_ids_round1)}/{n_agents} succeeded")
    if failed_agent_ids_round1:
        print(f"Failed agents: {failed_agent_ids_round1}")
        if len(failed_agent_ids_round1) >= 3:
            print("WARNING: >=3 agents failed. Consider excluding this run.")
    r2_revised = sum(1 for revs in agent_revisions.values() if len(revs) > 0)
    print(f"Agents that revised in Round 2: {r2_revised}/{n_agents}")
    print(f"\nOutput saved to {output_file}")
    print(f"{'='*60}")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run centralised meta-model MAS with 2-round orchestrator protocol"
    )
    parser.add_argument(
        "input_file",
        help="Path to MAS dataset JSON from load_data_for_MAS_methods"
    )
    parser.add_argument(
        "output_file",
        help="Path to save results (e.g., data/outputs/meta_model_results_0_randoms.json)"
    )

    args = parser.parse_args()

    if not os.path.exists(args.input_file):
        print(f"Error: {args.input_file} not found")
        exit(1)

    asyncio.run(run_meta_model(args.input_file, args.output_file))