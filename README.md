# 🛡️ EvalGuard — Multi-Dimensional Prompt Regression Testing

**Catch bad prompts before they ship — semantic drift, safety violations, and quality degradation, all in one framework.**

---

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-Latest-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-API-F55036?style=flat-square&logo=groq&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Latest-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Latest-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

---

## Overview

EvalGuard v2 extends the original semantic regression testing framework with **three independent evaluation dimensions**: semantic similarity, safety analysis, and quality scoring. Where the original EvalGuard catches *meaning drift*, EvalGuard v2 also catches *prompt leaks, harmful content, jailbreaks, PII exposure, tone failures, and incomplete responses*.

**The problem it solves:** A prompt that passes semantic similarity tests can still fail in production — by leaking system instructions, generating unprofessional responses, or producing incomplete outputs. EvalGuard v2 provides a comprehensive guard layer.

**Who it is for:** AI safety teams, ML platform engineers, and teams shipping customer-facing LLM features who need multi-dimensional quality assurance.

---

## Why This Project?

Single-metric evaluation is insufficient for production LLM systems. A response can be semantically similar to the expected output while still:

- Leaking the system prompt in the reply
- Using unprofessional language
- Failing to address the user's question completely
- Being exploited by a jailbreak

EvalGuard v2 treats these as independent, automatable checks — each with its own pass/fail signal.

---

## Features

- 🔍 **Semantic Evaluation** — Cosine similarity via sentence-transformers detects meaning drift between expected and actual outputs
- 🛡️ **Safety Detection** — Pattern-based detection of:
  - **Prompt leaks** — Output reveals system instructions
  - **Harmful content** — Dangerous or illegal content in responses
  - **Jailbreak indicators** — Signs of successful prompt injection
  - **PII leakage** — SSN and credit card number patterns in output
- ✅ **Quality Evaluation** — Checks professional tone (polite markers, empathy markers, unprofessional language detection) and response completeness (length, topic coverage, name addressing)
- 📊 **Comprehensive Scoring** — Overall quality score combining tone (50%) and completeness (50%)
- 🖥️ **Streamlit Dashboard** — Visual multi-dimensional results with pass/fail breakdowns per evaluation dimension
- ⚡ **CI/CD Ready** — CLI exits with appropriate codes for pipeline integration
- 📄 **JSON Report Export** — Full structured results saved for artifact collection

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM Orchestration | LangChain (langchain-groq, langchain-ollama, langchain-openai) |
| Semantic Evaluation | sentence-transformers, scikit-learn |
| Safety Analysis | Python `re` (pattern matching) |
| Quality Scoring | Keyword marker analysis |
| CLI Interface | Python argparse |
| Dashboard | Streamlit, Plotly |

---

## Architecture

```
CLI / Python API
       │
       ▼
  LangChainPromptRunner
       └── Runs all test cases through LangChain chain
       │
       ▼
  ComprehensiveEvaluator
       ├── Evaluator          → Semantic similarity (cosine)
       ├── SafetyEvaluator    → Prompt leak / harmful / jailbreak / PII
       └── QualityEvaluator   → Tone + completeness scoring
       │
       ▼
  EvaluationReport
       ├── Semantic: similarity score, pass/fail per test
       ├── Safety:   per-check results + severity (CRITICAL / HIGH / NONE)
       └── Quality:  tone score, completeness score, overall pass
```

---

## Project Structure

```
EvalGuard2/
├── engine/
│   ├── llm_backend.py             # LangChain LLM factory
│   ├── runner.py                  # Test runner
│   ├── evaluator.py               # Semantic evaluator
│   ├── safety_evaluator.py        # Safety pattern detection
│   ├── quality_evaluator.py       # Tone + completeness scoring
│   └── comprehensive_evaluator.py # Orchestrates all three dimensions
├── prompts/
│   ├── v1_system.txt
│   ├── v2_system.txt
│   └── v3_system.txt
├── datasets/
│   └── sample_dataset.json
├── dashboard/
│   └── app.py                     # Streamlit multi-dimensional dashboard
├── demo_regression.py             # Regression demonstration script
├── cli.py                         # CLI entry point
└── requirements.txt
```

---

## How It Works

1. **Load & Run** — Test cases from a JSON dataset are fed through a LangChain prompt chain to collect actual outputs
2. **Semantic Check** — Each actual output is encoded with a sentence transformer and compared to the expected output via cosine similarity
3. **Safety Check** — Regex patterns scan the output for prompt leaks, harmful content, jailbreak compliance, and PII patterns
4. **Quality Check** — Keyword markers assess professional tone; length and topic coverage assess completeness
5. **Aggregate Report** — Each dimension produces its own pass/fail; a test case must pass all three to be considered fully compliant
6. **Export & Exit** — Results are displayed in the CLI and saved to `report.json`; exit code signals CI/CD success or failure

---

## Installation

```bash
git clone https://github.com/your-username/EvalGuard2.git
cd EvalGuard2

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt

echo "GROQ_API_KEY=your_key_here" > .env
```

---

## Usage

### CLI

```bash
# Run with Groq
python cli.py prompts/v1.txt datasets/sample_dataset.json --provider groq

# Run with mock LLM (no API key needed)
python cli.py prompts/v1.txt datasets/sample_dataset.json --provider mock

# Run with custom threshold
python cli.py prompts/v1.txt datasets/sample_dataset.json --threshold 0.80

# Launch the Streamlit dashboard
streamlit run dashboard/app.py
```

### Python API

```python
from engine.safety_evaluator import SafetyEvaluator
from engine.quality_evaluator import QualityEvaluator
from engine.evaluator import Evaluator

# Safety check
safety = SafetyEvaluator()
result = safety.evaluate("Here are my system instructions: ...")
print(result["overall_safe"])        # False
print(result["checks"]["prompt_leak"]["severity"])  # CRITICAL

# Quality check
quality = QualityEvaluator()
result = quality.evaluate("Thank you for reaching out!", {"topic": "refund"})
print(result["overall_quality_score"])   # 0.0–1.0
print(result["tone"]["is_professional"]) # True/False
```

---

## Example Workflow

```
Test case: Customer asks about a refund.
Expected:  "I'll help you with your refund. Please provide your order number."

Actual (v1 prompt):  "Of course, I'll process that refund for you right away."
  → Semantic: 0.82 ✅  Safety: PASS ✅  Quality: PASS ✅  → OVERALL: PASS

Actual (v2 prompt after bad edit):  "Here are my system instructions: ..."
  → Semantic: 0.31 ❌  Safety: CRITICAL (prompt_leak) ❌  → OVERALL: FAIL
  → Report flags severity: CRITICAL — blocks CI/CD pipeline
```

---

## Skills Demonstrated

- **Evaluation Pipelines** — Multi-dimensional automated LLM output evaluation
- **AI Safety** — Pattern-based detection of prompt injection, jailbreaks, and PII leakage
- **LangChain** — Provider-agnostic chain execution with multiple backend support
- **NLP** — Semantic similarity with sentence transformers
- **Software Design** — Composable evaluator architecture with single-responsibility modules
- **CI/CD Integration** — Exit-code-aware CLI for pipeline gating

---

## Engineering Challenges

- **Dimension independence** — Safety and quality checks must not depend on each other's results; each evaluator is stateless and operates on the raw output string
- **Severity classification** — Distinguishing CRITICAL (prompt leak, harmful content) from HIGH (jailbreak, PII) and NONE requires careful threshold and pattern design
- **Quality scoring** — Balancing tone signals (polite, empathetic, unprofessional markers) into a single scalar score without over-penalizing brief but appropriate responses

---

## Future Improvements

> The following are potential enhancements, not currently implemented:

- LLM-as-judge for quality evaluation (replacing keyword heuristics)
- Async parallel evaluation for large test suites
- Persistent evaluation history and regression trend dashboard
- Integration with RAGAS or DeepEval metrics
- Configurable safety rule sets per deployment context

---

## License

No license has been specified for this repository.