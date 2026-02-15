# Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications

[![Paper](https://img.shields.io/badge/Paper-Preprint-blue)](link-to-paper)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green)](https://www.python.org/)

&gt; **Abstract:** This is the accompanying repository  for the Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications paper. In this repositroy you will find all code used for testing alongside the data used for testing and other details that were not includes in the paper around the experimental setup.


## 📋 Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Architecture Comparison](#architecture-comparison)
- [Experimental Setup](#experimental-setup)
- [Results](#results)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

---


## Overview

This repository accompanies the paper *Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications*. The work investigates how collective decision aggregation should be structured when deploying LLM-based multi-agent systems in high-stakes buy-side investment settings.

Existing financial MAS frameworks commonly rely on centralised meta-model orchestrators to synthesise agent outputs. While effective for task decomposition, this approach introduces a structural vulnerability: the final decision is ultimately determined by a single coordinating model, making the system sensitive to that model’s biases, hallucinations, and non-deterministic reasoning. Despite extensive research into agent collaboration, aggregation diversity in financial multi-agent decision-making remains limited.

This repository implements and evaluates the three architectures dicussed in the paper under a standardised Company Selection Problem:

1. **Single-Agent Baseline** – Direct evaluation of company fundamentals using a single LLM agent  
2. **Centralised Meta-Model MAS** – Role-based agents coordinated through an orchestrator  
3. **Decentralised Voting MAS (Proposed)** – Independent agents aggregated using ranked-choice (Borda count) voting  

The experimental framework evaluates these systems under varying levels of noise and missing data to assess robustness, aggregation stability, and resistance to systematic agent errors.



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

## ✨ Key Contributions

- **Novel Aggregation Method**: First application of ranked-choice voting (Borda count) for financial multi-agent decision aggregation, eliminating meta-model bottlenecks
- **Robustness Analysis**: Systematic evaluation of noise resistance (0-30 distractor companies) and missing data scenarios
- **Empirical Validation**: Demonstrates that decentralized voting outperforms dictatorial orchestration on company selection tasks
- **Modular Framework**: Standardized base agent design enabling fair comparison across coordination strategies

---

## 🏗️ Architecture Comparison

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
