# Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications

[![Paper](https://img.shields.io/badge/Paper-Preprint-blue)](link-to-paper)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green)](https://www.python.org/)

&gt; **Abstract:** This is the accompanying repository  for the Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications paper. In this repositroy you will find all code used for testing alongside the data used for testing and other details that were not includes in the paper around the experimental setup.


## 📋 Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Key Contributions](#key-contributions)
- [Architecture Comparison](#architecture-comparison)
- [Installation](#installation)
- [Usage](#usage)
- [Experimental Setup](#experimental-setup)
- [Results](#results)
- [Citation](#citation)
- [Contact](#contact)

---

##  Overview

Financial decision-making presents unique challenges for AI systems: massive multidimensional datasets, conflicting metrics (growth vs. leverage), and high-stakes outcomes where errors are costly. Traditional approaches rely on single LLM agents or hierarchical multi-agent systems with meta-model orchestrators—both of which suffer from context limitations, coordination drift, and single-point-of-failure vulnerabilities.

This repository implements and evaluates three distinct architectures:

1. **Single-Agent Baseline** - Direct LLM evaluation of financial data
2. **Centralized Meta-Model MAS** - Orchestrator-based aggregation (MoA pattern)
3. **Decentralized Voting MAS** - Ranked-choice voting with Borda count aggregation (Proposed)

##  Repository Structure

your_project/
├── agents/
│   ├── baseline_agent.py
│   ├── orchstrator_agent.py           
│   └── systemPrompts/
│       ├── baselineAgentSystemPrompt.txt
│       └── orchstratorAgentSytemPrompt.txt
├── data/         
│   ├── inputs/
│   ├── outputs/          
│   └── raw/
│       ├── mappings.csv
│       ├── prices_anonymized.csv
│       └── quarterly_fundamentals_anonymized.csv
├── pipelines/
│   ├── load_dataMAS.py
│   └── load_data.py               
├── experiments/
│   ├── singleAgent.py
│   ├── meta_model.py      
│   └── voting_model.py
└── tools/
    └── tools.py      

---

## ✨ Key Contributions

- **Novel Aggregation Method**: First application of ranked-choice voting (Borda count) for financial multi-agent decision aggregation, eliminating meta-model bottlenecks
- **Robustness Analysis**: Systematic evaluation of noise resistance (0-30 distractor companies) and missing data scenarios
- **Empirical Validation**: Demonstrates that decentralized voting outperforms dictatorial orchestration on company selection tasks
- **Modular Framework**: Standardized base agent design enabling fair comparison across coordination strategies

---

## 🏗️ Architecture Comparison

| Architecture | Aggregation Method | Key Limitation | Best For |
|-------------|-------------------|----------------|----------|
| **Single-Agent** | N/A | Context window constraints, systematic hallucinations | Simple, low-stakes screening |
| **Meta-Model MAS** | Orchestrator synthesis | Coordination drift, single-point failure | Task decomposition workflows |
| **Voting MAS (Ours)** | Borda count | IIA sensitivity (noise effects) | **High-stakes, noisy environments** |

### Why Voting-Based Aggregation?

- **Independence**: No inter-agent communication prevents coordination drift
- **Scalability**: Partitioned metric assignment fits within context windows
- **Resilience**: Multiple reasoning paths mitigate individual agent hallucinations
- **Adjustability**: Configurable thresholds for risk appetite tuning

---

## Acknowledgements

This research was conducted with the support of Banqora, which provided access to computational resources, model infrastructure, and datasets used in the experimental evaluation. The author also acknowledges colleagues at Banqora for their constructive feedback and ongoing support throughout the research process, with a special thanks to Dr Nicholas Holden for his guidance and support throughout this project.
