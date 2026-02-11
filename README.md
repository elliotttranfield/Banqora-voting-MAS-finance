# Rethinking Multi-Agent Coordination: A Voting-Based Multi-Agent Architecture for Financial Applications

[![Paper](https://img.shields.io/badge/Paper-Preprint-blue)](link-to-paper)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green)](https://www.python.org/)
[![License](https://media.licdn.com/dms/image/v2/D4E0BAQGVcaJnUfP_6w/company-logo_200_200/B4EZueCyoAIkAM-/0/1767883091131/banqora_logo?e=1772668800&v=beta&t=fgfvQgwC57VEouJP-cXdvedj1uwPJ80Um0nWG6XQPtI)](https://www.banqora.com/)

&gt; **Abstract:** This paper introduces a novel voting-based multi-agent architecture for financial decision-making that eliminates meta-model bottlenecks through decentralized ranked-choice aggregation. We demonstrate that Borda count voting outperforms traditional orchestrator-based multi-agent systems and single-agent baselines in company selection tasks, showing superior robustness to noise, missing data, and systematic errors.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Contributions](#key-contributions)
- [Architecture Comparison](#architecture-comparison)
- [Installation](#installation)
- [Usage](#usage)
- [Experimental Setup](#experimental-setup)
- [Results](#results)
- [Citation](#citation)
- [Contact](#contact)

---

## 🎯 Overview

Financial decision-making presents unique challenges for AI systems: massive multidimensional datasets, conflicting metrics (growth vs. leverage), and high-stakes outcomes where errors are costly. Traditional approaches rely on single LLM agents or hierarchical multi-agent systems with meta-model orchestrators—both of which suffer from context limitations, coordination drift, and single-point-of-failure vulnerabilities.

This repository implements and evaluates three distinct architectures:

1. **Single-Agent Baseline** - Direct LLM evaluation of financial data
2. **Centralized Meta-Model MAS** - Orchestrator-based aggregation (MoA pattern)
3. **Decentralized Voting MAS** - Ranked-choice voting with Borda count aggregation (Proposed)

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

## 🚀 Installation

```bash
# Clone the repository
git clone https://github.com/banqora/voting-mas-finance.git
cd voting-mas-finance

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure API keys (for Claude/OpenAI models)
cp .env.example .env
# Edit .env with your API credentials