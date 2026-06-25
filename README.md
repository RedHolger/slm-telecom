# Fine-Tuning a Small Language Model for Telecom Troubleshooting

## Project Overview

This project implements an end-to-end pipeline for fine-tuning a Small Language Model (SLM) to serve as a **domain-grounded solution planner** for automated telecom network troubleshooting. Inspired by the NVIDIA NeMo + Tech Mahindra pipeline ("Building Telco Reasoning Models") and the MAS+SLM paper (arXiv:2511.00651).

### Key Objectives

1. **Collect** telecom troubleshooting documents from public sources (3GPP specs, TM Forum docs)
2. **Fine-tune** a small model (Qwen3-32B preferred) using SFT + RL (GRPO)
3. **Build** a ReAct-style agent that uses the fine-tuned model for solution planning
4. **Evaluate** against a held-out set of troubleshooting scenarios

### Why This Matters

- Telecom networks are growing in complexity, requiring SMEs to manually correlate data sources
- Existing models are narrow, require labeled data, and struggle to generalize
- Fine-tuned SLMs can be cost-effective, privacy-aware, and domain-grounded
- The MAS+SLM approach reduces troubleshooting MTTR by up to 6× per node

---

## Technical Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Base Model** | Qwen3-32B (32.8B params) | Primary model for fine-tuning |
| **Alternative Models** | Llama-3.2-3B, Phi-3-mini | Smaller alternatives for edge deployment |
| **Fine-tuning** | HuggingFace TRL (SFT + GRPO) | Training pipeline |
| **Inference** | vLLM | High-throughput model serving |
| **Agent Framework** | LangChain / LlamaIndex | ReAct agent implementation |
| **Evaluation** | lm-evaluation-harness | Benchmark suite |
| **Data Processing** | Pandas, PySpark | Document parsing and cleaning |
| **Experiment Tracking** | Weights & Biases | Training metrics |

---

## Project Structure

```
huawei/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── pyproject.toml               # Project configuration
├── Makefile                     # Common commands
├── .env.example                 # Environment variables template
│
├── data/
│   ├── raw/                     # Raw downloaded documents
│   │   ├── 3gpp/               # 3GPP specifications
│   │   ├── tmforum/            # TM Forum documents
│   │   └── other/              # Other telecom sources
│   ├── processed/               # Cleaned, structured data
│   │   ├── sft_dataset.jsonl   # SFT training data
│   │   ├── dpo_dataset.jsonl   # DPO preference data
│   │   └── eval_dataset.jsonl  # Evaluation dataset
│   └── evaluation/              # Held-out test scenarios
│       ├── scenarios.json      # Troubleshooting scenarios
│       └── expected_outputs/   # Ground truth answers
│
├── src/
│   ├── data_collection/
│   │   ├── __init__.py
│   │   ├── collector.py        # Document downloaders
│   │   ├── parser.py           # Document parsers (PDF, HTML)
│   │   ├── preprocessor.py     # Text cleaning and chunking
│   │   └── synthetic.py        # Synthetic data generation
│   │
│   ├── fine_tuning/
│   │   ├── __init__.py
│   │   ├── dataset.py          # Dataset preparation
│   │   ├── sft_trainer.py      # SFT training script
│   │   ├── grpo_trainer.py     # GRPO/RL training script
│   │   ├── dpo_trainer.py      # DPO training script
│   │   ├── rewards.py          # Custom reward functions
│   │   └── configs/            # Training configurations
│   │       ├── sft_config.yaml
│   │       ├── grpo_config.yaml
│   │       └── dpo_config.yaml
│   │
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── react_agent.py      # ReAct agent implementation
│   │   ├── tools.py            # Agent tools (DB queries, APIs)
│   │   ├── orchestrator.py     # Multi-agent orchestrator
│   │   └── prompts.py          # Agent prompt templates
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluator.py        # Main evaluation script
│   │   ├── metrics.py          # Custom metrics (accuracy, BLEU, etc.)
│   │   └── scenarios.py        # Scenario management
│   │
│   └── utils/
│       ├── __init__.py
│       ├── config.py           # Configuration management
│       ├── logging.py          # Logging utilities
│       └── hardware.py         # GPU/memory detection
│
├── configs/
│   ├── model_config.yaml       # Model hyperparameters
│   ├── training_config.yaml    # Training settings
│   └── inference_config.yaml   # vLLM serving config
│
├── scripts/
│   ├── download_data.sh        # Download 3GPP/TM Forum docs
│   ├── prepare_dataset.py      # Prepare training datasets
│   ├── train_sft.py            # Run SFT training
│   ├── train_grpo.py           # Run GRPO training
│   ├── evaluate.py             # Run evaluation
│   └── serve.sh                # Start vLLM server
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_dataset_creation.ipynb
│   ├── 03_sft_training.ipynb
│   ├── 04_grpo_training.ipynb
│   ├── 05_evaluation.ipynb
│   └── 06_agent_demo.ipynb
│
├── docs/
│   ├── data_sources.md         # Data collection guide
│   ├── training_guide.md       # Training documentation
│   ├── evaluation_guide.md     # Evaluation methodology
│   └── architecture.md         # System architecture
│
└── models/
    ├── base/                   # Base model weights
    ├── finetuned/              # Fine-tuned model checkpoints
    └── quantized/              # Quantized models for deployment
```

---

## Data Collection Strategy

### Primary Sources

#### 1. 3GPP Specifications (Public)
- **URL**: https://portal.etsi.org/new3g/specs/download.htm
- **Key Series**:
  - **TS 23.xxx**: Network architecture and procedures
  - **TS 36.xxx**: LTE/E-UTRA specifications
  - **TS 38.xxx**: NR (5G) specifications
  - **TS 24.xxx**: Signaling protocols
  - **TS 33.xxx**: Security aspects
- **Focus Areas**:
  - Fault management procedures
  - Network element failure scenarios
  - Handover and mobility issues
  - Quality of Service (QoS) problems
  - Security and authentication failures

#### 2. TM Forum Documents
- **URL**: https://www.tmforum.org/
- **Key Resources**:
  - **TM Forum Open APIs**: Standards for network management
  - **Business Process Framework (eTOM)**: Troubleshooting workflows
  - **Information Framework (SID)**: Network data models
  - **Digital Maturity Model**: Operational metrics

#### 3. Additional Sources
- **ITU-T Recommendations**: International telecom standards
- **ETSI Standards**: European telecom specifications
- **Cisco/Juniper Documentation**: Vendor-specific troubleshooting
- **Open-source projects**: FreeNAS, OpenBTS for practical examples

### Data Collection Pipeline

```python
# Example: Downloading 3GPP specifications
import requests
from pathlib import Path

class TelecomDocumentCollector:
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def download_3gpp_specs(self, spec_series: list[str]):
        """Download 3GPP specifications by series."""
        base_url = "https://www.3gpp.org/ftp/Specs/archive/"
        for series in spec_series:
            # Download all specs in the series
            # Parse PDF content
            # Extract troubleshooting procedures
            pass
    
    def download_tmforum_docs(self, categories: list[str]):
        """Download TM Forum documentation."""
        # Access TM Forum resources
        # Parse technical documents
        # Extract process workflows
        pass
```

### Data Processing Pipeline

```python
class DocumentProcessor:
    def process_document(self, raw_text: str) -> dict:
        """Process raw document into structured format."""
        return {
            "title": self.extract_title(raw_text),
            "content": self.clean_text(raw_text),
            "category": self.classify_document(raw_text),
            "troubleshooting_steps": self.extract_steps(raw_text),
            "network_elements": self.extract_network_elements(raw_text),
            "severity_level": self.assess_severity(raw_text),
            "related_specs": self.extract_references(raw_text)
        }
    
    def create_sft_example(self, doc: dict) -> dict:
        """Create SFT training example from document."""
        return {
            "instruction": f"Troubleshoot: {doc['title']}",
            "input": doc['content'],
            "output": self.format_solution(doc)
        }
    
    def create_dpo_pair(self, good_doc: dict, bad_doc: dict) -> dict:
        """Create DPO preference pair."""
        return {
            "prompt": good_doc['title'],
            "chosen": self.format_solution(good_doc),
            "rejected": self.format_solution(bad_doc)
        }
```

---

## Model Selection

### Primary Choice: Qwen3-32B

**Why Qwen3-32B?**
- **Hybrid Reasoning**: Supports both thinking and non-thinking modes
- **Agent Capabilities**: Native support for tool calling and agentic tasks
- **Multilingual**: 100+ languages (useful for global telecom docs)
- **Apache 2.0 License**: Commercially friendly
- **Proven in Telecom**: Used in NVIDIA NeMo + Tech Mahindra pipeline

**Technical Specifications:**
- Parameters: 32.8B
- Context Length: 32,768 tokens (131K with YaRN)
- Architecture: Dense transformer with GQA
- License: Apache 2.0

### Alternative Models

| Model | Size | Use Case | Trade-offs |
|-------|------|----------|------------|
| **Qwen3-32B** | 32B | Primary training | Requires 2× A100 80GB |
| **Llama-3.2-3B** | 3B | Edge deployment | Lower accuracy, faster inference |
| **Phi-3-mini** | 3.8B | Mobile/edge | Microsoft, good reasoning |
| **Mistral-7B** | 7B | Balanced option | Good code/tech understanding |

---

## Fine-Tuning Approach

### Phase 1: Supervised Fine-Tuning (SFT)

**Objective**: Teach the model domain-specific terminology and procedures

**Dataset Format:**
```json
{
    "instruction": "A RAN engineer reports high handover failure rates in LTE cells after a software upgrade.",
    "context": "Cell IDs: 1001-1050. Software version: v18.2.1. Handover failures increased from 2% to 15% after upgrade.",
    "output": "## Troubleshooting Plan\n\n1. **Immediate Assessment**\n   - Check handover failure logs for cells 1001-1050\n   - Verify neighbor cell relationships\n   - Compare KPIs before/after upgrade\n\n2. **Root Cause Analysis**\n   - Review change logs for v18.2.1\n   - Check for known bugs in release notes\n   - Analyze measurement reports\n\n3. **Remediation**\n   - If bug confirmed: rollback to v18.2.0\n   - Adjust handover parameters (TTT, A3 offset)\n   - Verify with drive test\n\n4. **Validation**\n   - Monitor KPIs for 24 hours\n   - Confirm handover success rate < 5%\n   - Document findings"
}
```

**Training Configuration:**
```yaml
# configs/sft_config.yaml
model:
  name: "Qwen/Qwen3-32B"
  torch_dtype: "bfloat16"
  device_map: "auto"
  attn_implementation: "flash_attention_2"

training:
  output_dir: "./models/finetuned/qwen3-32b-sft"
  num_train_epochs: 3
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 8
  learning_rate: 2e-5
  warmup_ratio: 0.1
  lr_scheduler_type: "cosine"
  max_seq_length: 4096
  logging_steps: 10
  save_steps: 100
  evaluation_strategy: "steps"
  eval_steps: 50

peft:
  method: "lora"
  r: 64
  lora_alpha: 128
  lora_dropout: 0.05
  target_modules:
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"
```

### Phase 2: Reinforcement Fine-Tuning (GRPO)

**Objective**: Align model outputs with domain-specific quality metrics

**Reward Functions:**
```python
import re
from typing import List

def accuracy_reward(completion: str, expected: str) -> float:
    """Reward based on content accuracy."""
    # Check if key troubleshooting steps are present
    key_phrases = [
        "root cause",
        "remediation",
        "validation",
        "monitor"
    ]
    score = sum(1 for phrase in key_phrases if phrase.lower() in completion.lower())
    return score / len(key_phrases)

def structure_reward(completion: str) -> float:
    """Reward for proper formatting and structure."""
    # Check for markdown headers
    has_headers = bool(re.search(r'^#{1,3}\s', completion, re.MULTILINE))
    # Check for numbered lists
    has_lists = bool(re.search(r'^\d+\.\s', completion, re.MULTILINE))
    # Check for code blocks (for CLI commands)
    has_code = bool(re.search(r'```', completion))
    
    return (has_headers + has_lists + has_code) / 3

def safety_reward(completion: str) -> float:
    """Penalize unsafe recommendations."""
    unsafe_patterns = [
        r"delete\s+all",
        r"drop\s+table",
        r"format\s+device",
        r"factory\s+reset"
    ]
    penalty = sum(1 for pattern in unsafe_patterns if re.search(pattern, completion.lower()))
    return max(0, 1 - penalty * 0.3)

def domain_relevance_reward(completion: str) -> float:
    """Reward for using telecom-specific terminology."""
    telecom_terms = [
        "RAN", "core network", "handover", "cell",
        "eNodeB", "gNodeB", "MME", "SGW", "PGW",
        "QoS", "bearer", "APN", "PLMN"
    ]
    score = sum(1 for term in telecom_terms if term.lower() in completion.lower())
    return min(1.0, score / 5)  # Normalize to 0-1
```

**GRPO Configuration:**
```yaml
# configs/grpo_config.yaml
model:
  name: "./models/finetuned/qwen3-32b-sft"
  torch_dtype: "bfloat16"
  device_map: "auto"

training:
  output_dir: "./models/finetuned/qwen3-32b-grpo"
  num_train_epochs: 1
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 4
  learning_rate: 5e-6
  max_seq_length: 4096
  
  # GRPO-specific
  num_generations: 4  # Generate 4 completions per prompt
  max_completion_length: 1024
  temperature: 0.7
  top_p: 0.9
  
  # KL penalty
  beta: 0.05  # KL penalty coefficient
  
  # Reward functions
  reward_funcs:
    - "accuracy_reward"
    - "structure_reward"
    - "safety_reward"
    - "domain_relevance_reward"

peft:
  method: "lora"
  r: 32
  lora_alpha: 64
```

### Phase 3: Direct Preference Optimization (DPO) [Optional]

**Objective**: Further align with human preferences using preference pairs

**Dataset Format:**
```json
{
    "prompt": "Troubleshoot high latency in 5G NR cells",
    "chosen": "Systematic approach: 1) Check RF conditions (RSRP, SINR), 2) Analyze scheduler utilization, 3) Review transport network, 4) Check for interference",
    "rejected": "Just reboot the gNodeB and see if it helps"
}
```

---

## Agent Architecture

### ReAct-Style Agent Design

The agent follows the **ReAct (Reasoning + Acting)** paradigm:

```
┌─────────────────────────────────────────────────────────────┐
│                      ORCHESTRATOR                           │
│  (Routes queries to appropriate agents)                     │
└─────────────────┬───────────────────────────────────────────┘
                  │
    ┌─────────────┴─────────────┐
    │                           │
    ▼                           ▼
┌─────────────┐           ┌─────────────┐
│   RETRIEVER │           │   PLANNER   │
│ (RAG/Vector │◄─────────►│ (Fine-tuned │
│  Store)     │           │  SLM)       │
└─────────────┘           └─────────────┘
    │                           │
    │                           │
    ▼                           ▼
┌─────────────┐           ┌─────────────┐
│   EXECUTOR  │           │   ANALYZER  │
│ (Tool calls,│           │ (Root cause │
│  API calls) │           │  analysis)  │
└─────────────┘           └─────────────┘
```

### Agent Tools

```python
from langchain.tools import Tool
from langchain.agents import AgentExecutor, create_react_agent

class TelecomTools:
    def __init__(self, db_connection, api_client):
        self.db = db_connection
        self.api = api_client
    
    def get_network_status(self, site_id: str) -> str:
        """Query real-time network status."""
        return self.api.get_status(site_id)
    
    def get_historical_alerts(self, site_id: str, hours: int) -> str:
        """Retrieve historical alerts."""
        return self.db.query_alerts(site_id, hours)
    
    def get_troubleshooting_guide(self, issue_type: str) -> str:
        """Retrieve relevant documentation."""
        return self.db.query_docs(issue_type)
    
    def execute_command(self, command: str) -> str:
        """Execute network commands (with safety checks)."""
        # Safety validation
        if self._is_safe(command):
            return self.api.execute(command)
        return "Command rejected for safety reasons"
    
    def _is_safe(self, command: str) -> bool:
        """Validate command safety."""
        blocked = ["delete", "drop", "format", "factory"]
        return not any(word in command.lower() for word in blocked)
```

### Multi-Agent Orchestration

Following the MAS+SLM paper architecture:

1. **Orchestrator Agent**: Routes queries, manages workflow
2. **Solution Planner** (Fine-tuned SLM): Generates troubleshooting steps
3. **Data Retriever**: Fetches relevant documentation and history
4. **Root-Cause Analyzer**: Identifies underlying issues
5. **Executor**: Performs actions with safety validation
6. **Dashboard Display**: Formats results for visualization

---

## Evaluation Methodology

### Held-Out Test Set

Create 100+ troubleshooting scenarios covering:

| Category | Examples | Count |
|----------|----------|-------|
| **RAN Issues** | Handover failures, coverage holes, interference | 30 |
| **Core Network** | MME overload, SGW failures, PDN connectivity | 25 |
| **5G-Specific** | Network slicing, beam management, MEC | 20 |
| **Security** | Authentication failures, handover attacks | 15 |
| **Performance** | Throughput degradation, latency spikes | 10 |

### Evaluation Metrics

```python
class TroubleshootingEvaluator:
    def evaluate(self, predictions, references):
        return {
            # Content metrics
            "accuracy": self.compute_accuracy(predictions, references),
            "completeness": self.compute_completeness(predictions, references),
            
            # Quality metrics
            "safety_score": self.compute_safety(predictions),
            "domain_relevance": self.compute_domain_relevance(predictions),
            
            # Format metrics
            "structure_score": self.compute_structure(predictions),
            "readability": self.compute_readability(predictions),
            
            # Efficiency metrics
            "mttr_reduction": self.estimate_mttr_improvement(predictions),
            "actionability": self.compute_actionability(predictions)
        }
```

### Benchmark Comparison

Compare against:
1. **Base Qwen3-32B** (no fine-tuning)
2. **GPT-4o-mini** (closed-source baseline)
3. **Human SME** (gold standard)

---

## Hardware Requirements

### Training

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **GPU** | 2× A100 80GB | 4× A100 80GB |
| **RAM** | 128 GB | 256 GB |
| **Storage** | 1 TB NVMe | 2 TB NVMe |
| **Network** | 10 Gbps | 25 Gbps |

### Inference (vLLM)

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **GPU** | 1× A100 80GB | 2× A100 80GB |
| **RAM** | 64 GB | 128 GB |
| **Storage** | 200 GB | 500 GB |

### Cost Estimation

- **Training**: ~$500-1000 (cloud GPUs)
- **Inference**: ~$2-5/hour (single A100)
- **Storage**: ~$100/month

---

## Implementation Timeline

### Phase 1: Data Collection (Week 1-2)

- [ ] Set up data collection scripts
- [ ] Download 3GPP specifications (TS 23.xxx, 36.xxx, 38.xxx)
- [ ] Download TM Forum documentation
- [ ] Create data processing pipeline
- [ ] Generate synthetic troubleshooting scenarios
- [ ] Create held-out evaluation set

### Phase 2: SFT Training (Week 3-4)

- [ ] Prepare SFT dataset (10k+ examples)
- [ ] Configure training environment
- [ ] Run SFT training with LoRA
- [ ] Monitor training metrics
- [ ] Evaluate intermediate checkpoints

### Phase 3: GRPO Training (Week 5-6)

- [ ] Design reward functions
- [ ] Prepare GRPO dataset
- [ ] Run GRPO training
- [ ] Tune hyperparameters
- [ ] Compare with SFT-only model

### Phase 4: Agent Development (Week 7-8)

- [ ] Implement ReAct agent
- [ ] Create agent tools
- [ ] Build multi-agent orchestrator
- [ ] Integrate with vLLM serving
- [ ] Test end-to-end workflows

### Phase 5: Evaluation (Week 9-10)

- [ ] Run evaluation on held-out set
- [ ] Compare with baselines
- [ ] Analyze failure cases
- [ ] Iterate on improvements
- [ ] Document findings

### Phase 6: Deployment (Week 11-12)

- [ ] Optimize model for inference (quantization)
- [ ] Set up vLLM serving
- [ ] Create API endpoints
- [ ] Build demo interface
- [ ] Write documentation

---

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd huawei

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Collection

```bash
# Download 3GPP specifications
python scripts/download_data.py --source 3gpp --series 23,36,38

# Process documents
python scripts/prepare_dataset.py --input data/raw --output data/processed
```

### 3. Training

```bash
# SFT Training
python scripts/train_sft.py --config configs/sft_config.yaml

# GRPO Training
python scripts/train_grpo.py --config configs/grpo_config.yaml
```

### 4. Evaluation

```bash
# Run evaluation
python scripts/evaluate.py --model models/finetuned/qwen3-32b-grpo
```

### 5. Inference

```bash
# Start vLLM server
vllm serve models/finetuned/qwen3-32b-grpo --host 0.0.0.0 --port 8000

# Test inference
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-32b-grpo",
    "messages": [
      {"role": "system", "content": "You are a telecom troubleshooting expert."},
      {"role": "user", "content": "High handover failure rate in LTE cells after software upgrade"}
    ]
  }'
```

---

## References

1. **MAS+SLM Paper**: [Leveraging Multi-Agent System (MAS) and Fine-Tuned Small Language Models (SLMs) for Automated Telecom Network Troubleshooting](https://arxiv.org/abs/2511.00651)
2. **NVIDIA NeMo + Tech Mahindra**: [Building Telco Reasoning Models for Autonomous Networks](https://developer.nvidia.com/blog/building-telco-reasoning-models-for-autonomous-networks-with-nvidia-nemo/)
3. **HuggingFace TRL**: [TRL Documentation](https://huggingface.co/docs/trl/index)
4. **vLLM**: [vLLM Documentation](https://docs.vllm.ai/)
5. **Qwen3-32B**: [Qwen3-32B Model Card](https://huggingface.co/Qwen/Qwen3-32B)

---

## License

This project is for educational and research purposes. Please ensure compliance with:
- 3GPP specification usage terms
- TM Forum documentation licenses
- Model licenses (Apache 2.0 for Qwen3)

---

## Contact

For questions or collaboration, please open an issue or contact the project maintainers.
