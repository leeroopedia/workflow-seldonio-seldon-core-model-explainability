# Seldon Core 2: Model Explainability

> Deploy interpretable ML model explanations using Alibi Explain on Seldon Core 2, giving human-readable reasons for every prediction.

## Overview

### What is this?

This workflow adds explainability to machine learning models deployed on Seldon Core 2. Instead of getting just a prediction (e.g., "income <= 50K"), you get an explanation of *why* the model made that prediction (e.g., "because Marital Status = Never-Married AND Relationship = Own-child"). It uses the [Alibi Explain](https://github.com/SeldonIO/alibi) library to generate these explanations automatically.

### Why use this?

ML models are often black boxes — they produce predictions but don't explain their reasoning. This creates problems for:

- **Regulatory compliance** — regulations like GDPR require a "right to explanation" for automated decisions
- **Debugging** — understanding why a model makes incorrect predictions on specific inputs
- **Trust** — stakeholders and end users need confidence that the model is making decisions for the right reasons
- **Auditing** — keeping records of what drove each prediction for accountability

Without this workflow, you would need to manually build and maintain separate explanation infrastructure, handle the integration between explainers and models, and manage the deployment lifecycle yourself.

### When to use this?

Use this workflow when you have a classification or regression model deployed on Seldon Core 2 and need to understand individual predictions. It supports three explainability techniques:

- **Anchor Tabular** — for tabular/structured data (e.g., income prediction from census features)
- **Anchor Text** — for text classification (e.g., sentiment analysis on movie reviews)
- **Kernel SHAP** — for per-feature importance scores on any model type

**Example use cases:**

- Explaining why a loan application was approved or denied
- Understanding which words in a review drove a sentiment classification
- Auditing predictions for fairness by examining feature contributions
- Debugging model failures by identifying which inputs most influenced a wrong prediction

---

## Quick Start

### Prerequisites

- Python 3.10+
- A running Seldon Core 2 cluster (local via Docker Compose or Kubernetes)
- `seldon` CLI installed ([installation guide](https://docs.seldon.ai/seldon-core-2/getting-started/install))
- For Anchor Text: `python -m spacy download en_core_web_md`

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-seldonio-seldon-core-model-explainability.git
cd workflow-seldonio-seldon-core-model-explainability
pip install -r requirements.txt
```

### Basic Usage

**1. Train an explainer model locally:**

```bash
python scripts/train_explainer.py --type anchor_tabular --output-dir artifacts/
```

**2. Deploy a pre-built example on Seldon Core 2:**

```bash
# Deploy the income model + Anchor Tabular explainer
python scripts/deploy_explainer.py --example income
```

**3. Or use the Seldon CLI directly with provided manifests:**

```bash
# Load base model
seldon model load -f config/models/income.yaml
seldon model status income -w ModelAvailable

# Load explainer
seldon model load -f config/explainers/income-explainer.yaml
seldon model status income-explainer -w ModelAvailable

# Get an explanation
seldon model infer income-explainer \
  '{"inputs": [{"name": "predict", "shape": [1, 12], "datatype": "FP32", "data": [[47,4,1,1,1,3,4,1,0,0,40,9]]}]}'
```

---

## Project Structure

```
workflow-seldonio-seldon-core-model-explainability/
├── README.md
├── requirements.txt
├── .gitignore
├── config/                          # Kubernetes manifests
│   ├── models/                      #   Base model definitions
│   │   ├── income.yaml              #   Income sklearn classifier
│   │   └── moviesentiment.yaml      #   Movie sentiment classifier
│   ├── explainers/                  #   Explainer model definitions
│   │   ├── income-explainer.yaml    #   Anchor Tabular for income
│   │   ├── moviesentiment-explainer.yaml  # Anchor Text for sentiment
│   │   └── hf-sentiment-explainer.yaml    # Pipeline-based explainer
│   └── pipelines/                   #   Pipeline definitions
│       └── sentiment-explain.yaml   #   Sentiment explainability pipeline
├── src/                             # Source code
│   ├── models/                      #   Base model training
│   │   ├── income_classifier.py     #   Adult Census income classifier
│   │   └── sentiment_classifier.py  #   Movie sentiment classifier
│   ├── explainers/                  #   Explainer training
│   │   ├── anchor_tabular.py        #   Anchor Tabular explainer
│   │   ├── anchor_text.py           #   Anchor Text explainer
│   │   └── kernel_shap.py           #   Kernel SHAP explainer
│   ├── deployment/                  #   Seldon Core 2 deployment
│   │   ├── manifest_generator.py    #   YAML manifest generation
│   │   └── seldon_client.py         #   Seldon CLI wrapper
│   └── utils/                       #   Shared utilities
├── scripts/                         # Entry points
│   ├── train_explainer.py           #   Train explainer artifacts
│   ├── deploy_explainer.py          #   Deploy & test on Seldon Core 2
│   └── generate_manifests.py        #   Generate custom K8s manifests
└── tests/                           # Unit tests
    ├── test_manifest_generator.py
    └── test_seldon_client.py
```

**Why this structure?** This workflow spans both ML training (creating explainer artifacts) and inference serving (deploying on Seldon Core 2). The `src/` directory separates these concerns: `models/` and `explainers/` handle the training side, while `deployment/` handles the serving side. The `config/` directory contains ready-to-use Kubernetes manifests that can be applied directly, and `scripts/` provides clear entry points for each workflow step.

---

## Configuration

### Kubernetes Manifests

The `config/` directory contains ready-to-use Seldon Core 2 manifests. The key configuration fields for an explainer model are:

```yaml
apiVersion: mlops.seldon.io/v1alpha1
kind: Model
metadata:
  name: income-explainer
spec:
  storageUri: "gs://seldon-models/scv2/samples/mlserver_1.6.0/income-sklearn/anchor-explainer"
  explainer:
    type: anchor_tabular    # Explainer algorithm
    modelRef: income         # Base model to explain
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `explainer.type` | Alibi Explain algorithm (`anchor_tabular`, `anchor_text`, `kernel_shap`) | Required |
| `explainer.modelRef` | Base model name for black-box explanations | — |
| `explainer.pipelineRef` | Pipeline name for pipeline-level explanations (alternative to `modelRef`) | — |
| `spec.storageUri` | Remote URI to the explainer artifact | Required |
| `spec.requirements` | Runtime requirements (e.g., `["sklearn"]`) | `[]` |

### Training Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--type` | Explainer type: `anchor_tabular`, `anchor_text`, `kernel_shap`, `all` | Required |
| `--output-dir` | Directory for saved artifacts | `artifacts/` |
| `--n-estimators` | Number of trees in RandomForest (income model) | `50` |
| `--seed` | Random seed for reproducibility | `0` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Train Explainer Model

Train the explainer artifact using the Alibi Explain library. The explainer needs access to the base model's prediction function and representative training data.

```bash
# Train an Anchor Tabular explainer for income classification
python scripts/train_explainer.py --type anchor_tabular --output-dir artifacts/

# Train an Anchor Text explainer for sentiment analysis
python scripts/train_explainer.py --type anchor_text --output-dir artifacts/

# Train a Kernel SHAP explainer
python scripts/train_explainer.py --type kernel_shap --output-dir artifacts/

# Train all explainer types
python scripts/train_explainer.py --type all --output-dir artifacts/
```

#### Step 2: Deploy Base Model

The base model must be deployed and available before the explainer can be used:

```bash
seldon model load -f config/models/income.yaml
seldon model status income -w ModelAvailable
```

#### Step 3: Deploy Explainer Model

Deploy the explainer as a separate Model resource that references the base model:

```bash
seldon model load -f config/explainers/income-explainer.yaml
seldon model status income-explainer -w ModelAvailable
```

#### Step 4: Generate Explanations

Send inference requests to the explainer endpoint (not the base model):

```bash
# Tabular explanation (income)
seldon model infer income-explainer \
  '{"inputs": [{"name": "predict", "shape": [1, 12], "datatype": "FP32", "data": [[47,4,1,1,1,3,4,1,0,0,40,9]]}]}'

# Text explanation (sentiment)
seldon model infer sentiment-explainer \
  '{"parameters": {"content_type": "str"}, "inputs": [{"name": "predict", "shape": [1], "datatype": "BYTES", "data": ["This movie was fantastic"]}]}'
```

The response includes:
- **`anchor`** — the set of feature conditions sufficient for the prediction
- **`precision`** — how often the anchor holds (target: > 0.95)
- **`coverage`** — fraction of the input space covered by the anchor

#### Step 5: Integrate with Pipeline (Optional)

For pipeline-level explanations, deploy a pipeline that wraps the model with input/output transforms, then reference it from the explainer:

```bash
# Generate pipeline manifests
python scripts/generate_manifests.py --preset pipeline --output-dir manifests/

# Deploy the pipeline and pipeline-referenced explainer
seldon pipeline load -f config/pipelines/sentiment-explain.yaml
seldon pipeline status sentiment-explain -w PipelineReady
seldon model load -f config/explainers/hf-sentiment-explainer.yaml
```

### Advanced Options

**Generate custom manifests programmatically:**

```bash
python scripts/generate_manifests.py --preset all --output-dir my-manifests/
```

**Custom scheduler/inference hosts:**

```bash
python scripts/deploy_explainer.py --example income \
  --scheduler-host my-scheduler:9004 \
  --inference-host my-inference:9000
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project uses standard Python conventions:
- Type hints on all function signatures
- Docstrings on all public functions and classes
- `logging` module for all output (no print statements in library code)

---

## References

- [Seldon Core 2 Documentation](https://docs.seldon.ai/seldon-core-2)
- [Seldon Core 2 GitHub](https://github.com/SeldonIO/seldon-core)
- [Alibi Explain Library](https://github.com/SeldonIO/alibi)
- [Alibi Explain Documentation](https://docs.seldon.io/projects/alibi)
- [MLServer Alibi-Explain Runtime](https://github.com/SeldonIO/MLServer/tree/master/runtimes/alibi-explain)
- [V2 Inference Protocol (Open Inference Protocol)](https://docs.seldon.io/projects/seldon-core/en/latest/reference/apis/v2-protocol.html)

---

## License

Apache License 2.0 — see the [Seldon Core 2 license](https://github.com/SeldonIO/seldon-core/blob/v2/LICENSE) for details.
