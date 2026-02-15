# Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications

[![Paper](https://img.shields.io/badge/Paper-Preprint-blue)](link-to-paper)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green)](https://www.python.org/)

&gt; **Abstract:** This repository accompanies the paper *Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications*. It contains the full experimental codebase, input datasets and details that couldnt be included in the paper.


## 📋 Table of Contents

- [Overview](#overview)
- [The Company Selection Problem](#company-selection-problem)
- [Dataset Description](#dataset-description)
- [Architecture Designs](#architecture-designs)
- [Experimental Setup](#experimental-setup)
- [Results Summary](#results-summary)
- [Repository Structure](#repository-structure)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

---


## Overview

This repository accompanies the paper *Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications*. This work investigates how large language model (LLM)-based systems, more speciafically mulit-agent systems (MAS) can be deployed reliably for high-stakes financial decision-making. Current financial multi-agent system (MAS) literature is largely dominated by meta-model architectures, where a centralised orchestrator agent synthesises the outputs of specialised agents into a final decision. While effective for task decomposition, this centralised aggregation introduces subjectivity, non-determinism, and potential bias at the decision stage. This paper challenges that paradigm by isolating the aggregation problem and investigating structured voting-based mechanisms as an alternative. Three architectures are evaluated on a standardised Company Selection Problem, comparing single-agent, meta-model, and ranked voting frameworks under varying levels of noise and missing data to assess whether decentralised voting improves robustness, mitigates hallucinations and produces more stable investment recommendations in complex financial environments.

This repository includes all the code used for each of the following frameworks that we disucssed and evaluated in the paper:

1. **Single-Agent Baseline** – Direct evaluation of company fundamentals using a single LLM agent  
2. **Centralised Meta-Model MAS** – Role-based agents coordinated through an orchestrator  
3. **Decentralised Voting MAS (Proposed)** – Independent agents aggregated using ranked-choice (Borda count) voting  

The experimental framework evaluates these systems under varying levels of noise and missing data to assess robustness, aggregation stability, and resistance to systematic agent errors.

## The Company Selection Problem

### Problem Overview

The experimental task is framed as a supervised company classification and ranking problem under controlled data perturbation.

Given a universe of between 70 and 100 anonymised equities with their historical financial information, each system must determine which companies are likely to be **gainers** and which are likely to be **losers**, without access to any labelled ground truth.

Performance is evaluated by comparing model outputs against a pre-defined universe construction (described below).

---

## Dataset Construction

### Universe Composition (100 Stocks)

The universe is intentionally structured to contain both strong and weak performers:

- **35 stocks** from Yahoo Finance *52-Week Gainers* (treated as positive class)
- **35 stocks** from Yahoo Finance *52-Week Losers* (treated as negative class)
- **30 random stocks** from the S&P 500 index (added in intervals of 10 to evaluate effect of noise data)

All tickers are anonymised. A mapping file is provided in `data/raw/mapping.csv`.

| Source                                   | Count | Role in Evaluation |
|------------------------------------------|-------|-------------------|
| Yahoo Finance 52-Week Gainers           | 35    | Positive Class    |
| Yahoo Finance 52-Week Losers            | 35    | Negative Class    |
| S&P 500 (Random Sample)                 | 30    | Neutral Control   |
| **Total**                               | **100** | **Full Universe** |



---

## Data Coverage

Time range:

- **2022-12-31 to 2025-09-30**

For each company, the dataset includes:

### 1. Quarterly Fundamentals (22 features)

Examples include revenue, profitability metrics, balance sheet components, and capital structure indicators. The exact features are listed in the table below.

| Category              | Features Included                                                                 | Feature Count |
|-----------------------|------------------------------------------------------------------------------------|--------------|
| Income Statement      | revenue, cost_of_revenue, gross_profit, operating_income, ebitda, net_income     | 6            |
| Balance Sheet (Assets)| total_assets, total_current_assets, cash, intangible_assets, goodwill            | 5            |
| Balance Sheet (Liabilities) | total_liabilities, total_current_liabilities, long_term_debt, short_term_debt | 4 |
| Equity                | total_stockholder_equity, retained_earnings                                       | 2            |
| Cash Flow Statement   | operating_cash_flow, investing_cash_flow, financing_cash_flow, free_cash_flow, capital_expenditures | 5 |
| **Total Numeric Features** | —                                                                          | **22**       |

To simulate real-world data imperfections (This is all done before hand and not at runtime):

- Random quarterly intervals are removed for selected companies 
- Gaussian noise (~0.01%) is applied to all numeric fundamental fields


---

### 2. Daily Market Data (OHLCV)

For each stock:

- Date
- Open
- High
- Low
- Close
- Adjusted Close
- Volume

To simulate real-world data imperfections (This is all done before hand and not at runtime):

- Random daily pricing data was removed for selected stocks. 
- Gaussian noise (~1%) is applied to all OHLCV fields to simulate market microstructure noise.

| Data Type        | Perturbation Method        | Magnitude      | Experimental Purpose                          |
|------------------|---------------------------|---------------|-----------------------------------------------|
| Quarterly Fundamentals | Gaussian Noise          | ~0.01%        | Simulate low-level reporting distortion        |
| Quarterly Fundamentals | Random Missing Quarters | Variable      | Simulate incomplete financial disclosures      |
| OHLCV Market Data | Gaussian Noise          | ~1%           | Simulate market microstructure noise           |
| OHLCV Market Data | Random Missing dates         | Variable      | Simulate incomplete market data           |

## Experimental Setup

### Objective

Systems must classify companies as:

- **Likely Gainers**
- **Likely Losers**

Agents do not have access to the original Yahoo Finance labels. Instead, they are provided with synthetic tickers to prevent any source-based bias during evaluation. The original labels are used solely for post-hoc accuracy assessment, as described in Section 6 of the paper.

## Architectures

Our paper evaluates three distinct architectures for the Company Selection Problem, comparing our proposed voting-based approach against both a single-agent baseline and a meta-model framework representative of current financial MAS literature. The architectures differ primarily in how agent outputs are aggregated and where final decision authority resides.

### 1️⃣ Single-Agent Baseline

![Single-Agent Architecture](images/SINGLE4README.PNG)

**Structure**  
A single baseline analyst agent evaluates each company independently using the full available feature set.

**Decision Mechanism**  
- Sequential evaluation of companies in batches (10 is what was used in our experiments) using the full feature set 
- Final classification determined directly by the same agent that performed the analysis

**Structural Characteristics**
- Centralised reasoning
- No diversity of analytical pathways
- Fully exposed to model-specific bias and hallucination patterns

**Primary Limitation**
- Context window constraints  
- Systematic reasoning errors cannot be mitigated  

### 2️⃣ Centralised Meta-Model MAS

![Meta-Model Architecture](images/METAMODEL4README.PNG)

**Structure**  
Multiple baseline analyst agents evaluate disjoint subsets of financial features. A central orchestrator aggregates their outputs through a two-step conversational process. First, each analyst submits its independent assessment to the orchestrator. The orchestrator may then request clarification or additional analysis before the analysts provide any revisions. After this exchange, the orchestrator synthesises the final decision. (Note: The only interagent communication that was allowed in this model was between the analyst agents and the orchestrator)

**Decision Mechanism**
- Feature partitioning across agents  
- Agent-level reasoning outputs  
- Final synthesis performed by a coordinating meta-model  

**Structural Characteristics**
- Aggregation authority remains centralised

**Primary Limitation**
- Single-point-of-failure at orchestration layer  
- Coordination drift if meta-model misinterprets agent outputs  

### 3️⃣ Decentralised Voting MAS (Proposed)

![Voting-Based Architecture](images/Voting.PNG)

**Structure**  
Independent agents analyse partitioned feature subsets without inter-agent communication.

**Decision Mechanism**
- Each agent produces ranked company preferences, for example:  

$$Agent 1: $\text{SYNTH.001} \succ \text{SYNTH.003} \succ \text{SYNTH.002} \succ \text{SYNTH.004} \succ ...$$ 

$$Agent 2: $\text{SYNTH.003} \succ \text{SYNTH.002} \succ \text{SYNTH.001} \succ \text{SYNTH.004} \succ ...$$ 

$$Agent 3: $\text{SYNTH.002} \succ \text{SYNTH.001} \succ \text{SYNTH.003} \succ \text{SYNTH.004} \succ ...$$

- Aggregation is then performed using Borda count voting
Scores are assigned to each company using the following:
The Borda score for company $c$ is defined as:

$$\mathrm{Score}(c) = \sum_{i=1}^{n} (m - r_i(c))$$

where $m$ is the number of companies in the universe and $r_i(c)$ is the rank assigned to company $c$ by agent $i$.

These scores are then added across all agents to produce a final ranking of companies.

- No model synthesises reasoning text across agents  

**Structural Characteristics**
- Decentralised aggregation  
- Independent reasoning pathways  
- No orchestration bottleneck  

**Primary Limitation**
- Sensitivity to voting-theoretic properties (e.g., IIA effects under noise)


## Comparative Summary

| Architecture | Aggregation Authority | Diversity of Reasoning | Single Point of Failure | Aggregation Method |
|-------------|----------------------|------------------------|------------------------|-------------------|
| Single-Agent | Single model | None | Yes | Direct output |
| Meta-Model MAS | Central orchestrator | Moderate | Yes | Model synthesis |
| Voting MAS (Proposed) | Distributed | High | No | Borda count |


## Experimental Setup

All architectures are executed under a controlled and standardised evaluation pipeline. All systems where evaulted on a variety of models with some hosted locally and others through API access. Temperate was set to 0 for all models and top k sampling to 40 across all models to mitiage randomness and ensure reproducibility. Additonally due to hardware constaints all local models where kept to a 40k tokens context window and all code was written according to this constraint, even when run using a model acessed through API.   
Each method differs only in aggregation logic — data, noise, universe composition and the underlying baseline agent definition (apart from minor tweaks between the single agent and multi-agent definitions that can be seen in `agents/baselineagent.py` and `agents/systemPrompts/`) remain constant across all experiments.


### 1️⃣ Single-Agent Baseline

**Execution Flow**

1. Load universe and perturbed dataset  
2. Iterate through companies in batches (configurable, default batch size of 10)  
3. Pass each batch's fundamentals as pretty-printed JSON to a single LLM instance; agents retrieve OHLCV data on demand via pricing tool calls  
4. Parse the agent's JSON response with up to 2 retries per batch on timeout or malformed output  
5. Store predicted classification (Gainer / Loser) in a running summary; pass the last 20 results as lightweight cross-batch context to subsequent batches for threshold calibration  
6. Exclude any unparseable or missing signals from results and log failed tickers separately for transparency
7. Aggregate predictions across all batches into a single output file, reporting total fallback count for transparency  

**Implementation Characteristics**

- Implemented in `experiments/singleAgent.py`  
- Limited inter-company comparison: a running summary of prior batch results provides relative context, but full cross-batch reasoning is constrained by the 40k token context window  
- Company data passed in structured, shuffled batches with a seeded random order for reproducibility  
- Retry logic with configurable timeout (default 300s) guards against local model hangs and transient failures  
- Failed classifications are excluded rather than imputed, ensuring accuracy metrics are computed only over genuine model outputs; runs with >10% failure rate are flagged as degraded

**Structural Implication**

Huge amounts of compression occuring with the system passing results of previous batches in a summary
All decision authority resides in one model instance.  
Systematic reasoning bias propagates directly to final outputs, though retry logic and unbiased fallbacks mitigate the impact of one-off failures.


### 2️⃣ Centralised Meta-Model MAS

**Execution Flow**

1. Partition 22 quarterly features randomly across agents  
2. Each agent evaluates all companies using its assigned feature subset  
3. Agents produce structured reasoning outputs  
4. An orchestrator model synthesises agent outputs  
5. Final classification determined by the meta-model  

**Implementation Characteristics**

- Implemented in `experiments/meta_model.py`
- Feature partitioning enforced at runtime
- Agent outputs passed to orchestrator as structured summaries
- Final decision determined by synthesising textual reasoning

**Structural Implication**

Massive risk of bias created by the orchestrator model synthesising the agent outputs, as well as the risk of the orchestrator model misinterpreting the agent outputs.


### 3️⃣ Decentralised Voting MAS (Proposed)

**Execution Flow**

1. Partition 22 quarterly features randomly across independent agents  
2. Each agent evaluates all companies using its feature subset  
3. Each agent produces a ranked ordering of companies  
4. Rankings are aggregated using Borda count  
5. Final classifications derived from aggregated ranking scores  

**Implementation Characteristics**

- Implemented in `experiments/voting_model.py`
- No inter-agent communication
- No reasoning synthesis model
- Aggregation performed mathematically (non-LLM)

**Structural Implication**

Decision authority is distributed.  
No single model instance can override collective judgment.

---
## Progressive Noise Stress Testing

To evaluate robustness under increasing data corruption, each architecture was executed under progressively noisier universe compositions.

### Noise Injection Protocol

The experimental universe was expanded incrementally:

| Total Companies | Clean (Labelled) | Noisy Additions | Noise Ratio |
|-----------------|------------------|----------------|------------|
| 70              | 70               | 0              | 0%         |
| 80              | 70               | 10             | 12.5%      |
| 90              | 70               | 20             | 22.2%      |
| 100             | 70               | 30             | 30%        |

- The 70 clean companies consist of 35 gainers and 35 losers.
- Additional companies are drawn from the neutral S&P 500 subset.
- These neutral additions act as structured noise in the ranking task and where **not appended to the end** of the universe.

## Evaluation Protocol

After systems produce classifications:

- Predictions are compared against the known gainers/losers composition
- Accuracy is computed relative to the 35 labelled gainers and 35 labelled losers
- The 30 random S&P 500 stocks act as neutral controls

This setup enables evaluation of:

- Classification accuracy
- Robustness under noise and missing data
- Stability of aggregation mechanisms
- Sensitivity to partial information allocation

The task is deliberately structured to test whether decentralised aggregation improves resilience to data corruption and agent-level reasoning errors.

---

## Repository Structure

```
agents/
├── baseline_agent.py
├── orchestrator_agent.py
└── systemPrompts/
    ├── baselineAgentSystemPrompt.txt
    └── orchestratorAgentSystemPrompt.txt

data/
├── inputs/
├── outputs/
└── raw/
    ├── mappings.csv
    ├── prices_anonymized.csv
    ├── quarterly_fundamentals_anonymized.csv

pipelines/
├── load_dataMAS.py
└── load_data.py

experiments/
├── singleAgent.py
├── meta_model.py
└── voting_model.py

tools/
└── tools.py
```    

---

## Acknowledgements

This research was conducted with the support of Banqora, which provided access to computational resources, model infrastructure, and datasets used in the experimental evaluation. The author also acknowledges colleagues at Banqora for their constructive feedback and ongoing support throughout the research process, with a special thanks to Dr Nicholas Holden for his guidance and support throughout this project.

## Citation

```bibtex
@article{tranfield2025rethinking,
  title={Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications},
  author={Tranfield, Elliott and Holden, Nicholas},
  journal={arXiv preprint arXiv:xxx},
  year={2025}
}
```
