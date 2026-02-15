# Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications

[![Paper](https://img.shields.io/badge/Paper-Preprint-blue)](link-to-paper)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green)](https://www.python.org/)

&gt; **Abstract:** This is the accompanying repository  for the Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications paper. In this repositroy you will find all code used for testing alongside the data used for testing and other details that were not includes in the paper around the experimental setup.


## 📋 Table of Contents

- [Overview](#overview)
- [The Company Selection Problem](#company-selection-problem)
- [Dataset Description](#dataset-description)
- [Architecture Designs](#architecture-designs)
- [Experimental Setup](#experimental-setup)
- [Results Summary](#results-summary)
- [Repository Structure](#repository-structure)
- [Reproducibility](#reproducibility)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

---


## Overview

This repository accompanies the paper *Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications*. The work investigates how collective decision aggregation should be structured when deploying LLM-based multi-agent systems in high-stakes buy-side investment settings.

Existing financial MAS frameworks commonly rely on centralised meta-model orchestrators to synthesise agent outputs. While effective for task decomposition, this approach introduces a structural vulnerability in that the final decision is ultimately determined by a single coordinating model, making the system sensitive to that model’s biases, hallucinations, and non-deterministic reasoning. Despite extensive research into agent collaboration, aggregation diversity in financial multi-agent decision-making remains limited.

This repository implements and evaluates the three architectures dicussed in the paper under a standardised Company Selection Problem:

1. **Single-Agent Baseline** – Direct evaluation of company fundamentals using a single LLM agent  
2. **Centralised Meta-Model MAS** – Role-based agents coordinated through an orchestrator  
3. **Decentralised Voting MAS (Proposed)** – Independent agents aggregated using ranked-choice (Borda count) voting  

The experimental framework evaluates these systems under varying levels of noise and missing data to assess robustness, aggregation stability, and resistance to systematic agent errors.

## The Company Selection Problem

### Problem Overview

The experimental task is framed as a supervised company classification and ranking problem under controlled data perturbation.

Given a universe of 100 anonymised equities and their historical financial information, each system must determine which companies are likely to be **gainers** and which are likely to be **losers**, without access to any labelled ground truth.

Performance is evaluated by comparing model outputs against a pre-defined universe construction (described below).

---

## Dataset Construction

### Universe Composition (100 Stocks)

The universe is intentionally structured to contain both strong and weak performers:

- **35 stocks** from Yahoo Finance *52-Week Gainers* (treated as positive class)
- **35 stocks** from Yahoo Finance *52-Week Losers* (treated as negative class)
- **30 random stocks** from the S&P 500 index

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

### 1. Quarterly Fundamentals (28 features)

Examples include revenue, profitability metrics, balance sheet components, and capital structure indicators.

To simulate real-world data imperfections:

- Random quarterly intervals are removed for selected companies  
- Gaussian noise (~0.01%) is applied to all numeric fundamental fields

This introduces controlled missingness and low-level reporting distortion.

| Category            | Example Features                                  | Feature Count |
|---------------------|---------------------------------------------------|--------------|
| Income Statement    | Revenue, Gross Profit, EBITDA, Net Income         | 8            |
| Balance Sheet       | Total Assets, Total Liabilities, Shareholder Equity | 8         |
| Cash Flow           | Operating Cash Flow, Free Cash Flow               | 6            |
| Capital Structure   | Debt-to-Equity, Shares Outstanding, Interest Coverage | 6      |
| **Total**           | —                                                 | **28**       |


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

Gaussian noise (~1%) is applied to all OHLCV fields to simulate market microstructure noise.

| Data Type        | Perturbation Method        | Magnitude      | Experimental Purpose                          |
|------------------|---------------------------|---------------|-----------------------------------------------|
| Quarterly Fundamentals | Gaussian Noise          | ~0.01%        | Simulate low-level reporting distortion        |
| Quarterly Fundamentals | Random Missing Quarters | Variable      | Simulate incomplete financial disclosures      |
| OHLCV Market Data | Gaussian Noise          | ~1%           | Simulate market microstructure noise           |


## Experimental Setup

### Objective

Systems must classify companies as:

- **Likely Gainers**
- **Likely Losers**

Agents do not have access to the original Yahoo Finance labels. These are used only for post-hoc accuracy evaluation and how the accuracy results where calculated in section 6 of the paper.

---

## Architectures

![Architecture Diagram](images/SingleAgent.PNG)
![Architecture Diagram](images/MetaModel.PNG)
![Architecture Diagram](images/VotingModel.PNG)

| Architecture | Aggregation Method | Limitations |
|-------------|-------------------|----------------|
| **Single-Agent** | N/A | Context window constraints, systematic hallucinations |
| **Meta-Model MAS** | Orchestrator synthesis | Coordination drift, single-point failure |
| **Voting MAS (Ours)** | Borda count | IIA sensitivity (noise effects) |

### Why Voting-Based Aggregation?

- **Independence**: No inter-agent communication prevents coordination drift
- **Scalability**: Partitioned metric assignment fits within context windows
- **Resilience**: Multiple reasoning paths mitigate individual agent hallucinations
- **Adjustability**: Configurable thresholds for risk appetite tuning

---

## Architecture-Specific Data Access

### Single-Agent Baseline

Due to context window constraints:

- Companies are evaluated sequentially
- Each company’s data is passed independently to the agent
- Final classifications are aggregated across evaluation rounds

This setup introduces potential inconsistency due to limited cross-sectional visibility.

---

### Multi-Agent Architectures

For both the Meta-Model MAS and Voting MAS:

- The 28 quarterly fundamental features are randomly partitioned across agents  
- No overlap exists between agent feature subsets  
- All agents receive identical OHLCV data via tool access  

This enforces informational decentralisation while preserving market observability.

Agents operate independently when forming company-level judgments.

---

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

## Reproducibility

This repository is structured to enable replication of the experimental results presented in:

**Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications**

All core experiments, robustness evaluations, and ranking outputs can be reproduced using the instructions below.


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
