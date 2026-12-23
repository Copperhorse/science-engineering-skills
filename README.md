# Science, Machine Learning & AI Engineering Agent Skill Library

A portable, production-oriented library of **29 Agent Skills** compliant with the [Agent Skills Specification](https://agentskills.io/specification). It turns general-purpose coding agents into rigorous practitioners across **Data Science**, **Data & Python Engineering**, **Machine Learning & Deep Learning**, **MLOps**, **Generative AI / RAG / Local LLM Engineering**, and **Scientific Methodology Review**.

---

## What This Library Provides

- **29 Modular Skills** across 6 domains—each encoding concrete decision trees, assumption checks, executable implementations, validation protocols, failure-mode diagnostics, and hardware/resource budgets.
- **Progressive Disclosure by Design:** Primary `SKILL.md` files stay concise (~150–300 lines, under 500 lines) so even local LLMs with small context windows can use them cleanly; deep mathematical formulas, extended API references, and worked examples live in `references/` and `examples/` and are loaded only on demand.
- **Shared Engineering Standards:** [`AGENT_PRINCIPLES.md`](AGENT_PRINCIPLES.md) enforces Ponytail-inspired minimalism, scientific rigor, leakage prevention, reproducibility, security, and resource awareness across all skills.
- **Explicit Skill Routing:** [`SKILL_ROUTING.md`](SKILL_ROUTING.md) defines end-to-end workflows, standalone triggers, overlap boundaries, and anti-patterns so agents load only the 1–3 skills needed per stage.
- **Built-in Evaluations & Static Validator:** Every skill includes a 3-scenario `evals/evals.json` (normal, edge-case, and common-mistake trap), plus 10 end-to-end integration scenarios in [`evals/cross_skill_evals.json`](evals/cross_skill_evals.json) and a zero-dependency validator in [`scripts/validate_skill_library.py`](scripts/validate_skill_library.py).

---

## Repository Layout

```text
science-engineering-skills/
├── README.md
├── AGENT_PRINCIPLES.md
├── SKILL_ROUTING.md
├── SKILL_COVERAGE_MATRIX.md
├── SOURCE_NOTES.md
├── evals/
│   └── cross_skill_evals.json
├── data-science/           # 10 skills (EDA, stats, causal, DQ, features, framing, leakage, eval, error analysis, time series)
├── data-engineering/       # 6 skills  (Python DS eng, SQL, pipelines, warehousing, orchestration, testing/profiling)
├── machine-learning/       # 5 skills  (scikit-learn, PyTorch, NN debugging, transfer learning, hardware-aware ML)
├── mlops/                  # 2 skills  (experiment tracking & reproducibility, model serving & monitoring)
├── ai-engineering/         # 5 skills  (RAG, retrieval eval & reranking, LLM/agents, LLM eval, local LLM inference)
├── critical-review/        # 1 skill   (scientific-methodology-reviewer)
└── scripts/
    └── validate_skill_library.py
```

See [`SKILL_COVERAGE_MATRIX.md`](SKILL_COVERAGE_MATRIX.md) for the complete catalog of all 29 skills and their scope boundaries.

---

## Installation & Agent Configuration

Most Agent Skills runtimes discover skills from a flat directory of `<skill-name>/SKILL.md` folders (either project-local or user-global). Because this library groups skills into 6 category folders for maintainability, copy or symlink the leaf skill directories into your agent's discovery path.

### Quick Install Helper (Symlink All 29 Skills Into a Target Directory)

```bash
# Replace TARGET_DIR with your agent's skill directory (see table below)
TARGET_DIR="$HOME/.agents/skills"
mkdir -p "$TARGET_DIR"

for skill_md in */*/SKILL.md; do
  skill_dir="$(cd "$(dirname "$skill_md")" && pwd)"
  skill_name="$(basename "$skill_dir")"
  ln -sfn "$skill_dir" "$TARGET_DIR/$skill_name"
done
```

Or copy only the category or individual skills you need:

```bash
cp -r data-science/model-validation-and-data-leakage-audit "$TARGET_DIR/"
```

### Configuring Specific Coding Agents

| Coding Agent / Harness | Project-Local Path | Global User Path | Notes |
|---|---|---|---|
| **Cross-Runtime Standard** (Codex, Gemini CLI, Copilot CLI) | `.agents/skills/<skill-name>/` | `~/.agents/skills/<skill-name>/` | Recognized across modern Agent Skills-compatible runtimes. |
| **Claude Code** | `.claude/skills/<skill-name>/` | `~/.claude/skills/<skill-name>/` | Supports progressive disclosure of `SKILL.md` + `references/` + `scripts/`. |
| **Antigravity / Gemini Agents** | `.agents/skills/<skill-name>/` or `.gemini/skills/<skill-name>/` | `~/.agents/skills/<skill-name>/` or `~/.gemini/antigravity/skills/<skill-name>/` | Also optionally reference `AGENT_PRINCIPLES.md` in project rules (`GEMINI.md` / `AGENTS.md`). |
| **Goose** | `.goose/skills/<skill-name>/` or `.agents/skills/<skill-name>/` | `~/.config/goose/skills/<skill-name>/` | Check Goose documentation for current skill root configuration. |

**Recommended:** Add a brief pointer to `AGENT_PRINCIPLES.md` and `SKILL_ROUTING.md` in your project's `AGENTS.md`, `CLAUDE.md`, or `GEMINI.md` so the agent applies shared engineering standards and routes cleanly across skills.

---

## How Progressive Disclosure Works

1. **Startup (Discovery):** The agent loads only each skill's YAML frontmatter (`name` + `description`, ~80–120 tokens per skill).
2. **Activation:** When a task matches a skill's `description`, the agent reads that skill's `SKILL.md` (~150–300 lines) containing decision trees, workflows, and verification gates.
3. **On-Demand Deep Dive:** Each `SKILL.md` explicitly states *when* to open files in `references/` (formulas, API checklists, dialect nuances), `examples/` (end-to-end worked patterns), or run deterministic helpers in `scripts/`.
4. **No Context Flooding:** Unrelated references and non-active skills are never loaded.

---

## Quick-Start: Which Skills to Use for Common Tasks

| Goal | Recommended Skill Sequence |
|---|---|
| Explore a raw dataset & build schema checks | `data-profiling-and-eda` -> `data-quality-and-validation` |
| Build a leak-free tabular ML model | `ml-problem-framing-and-baselines` -> `feature-engineering` -> `model-validation-and-data-leakage-audit` -> `scikit-learn-model-development` -> `model-evaluation-and-threshold-optimization` -> `model-error-analysis-and-interpretability` |
| Forecast time series with valid backtesting | `data-profiling-and-eda` -> `time-series-analysis-and-forecasting` -> `model-validation-and-data-leakage-audit` |
| Design/analyze an A/B test or causal study | `experimental-design-and-causal-inference` -> `statistical-analysis` -> `scientific-methodology-reviewer` |
| Debug a non-converging PyTorch model | `pytorch-model-development` -> `neural-network-training-and-debugging` -> `hardware-aware-ml-training-and-inference` |
| Build & evaluate a RAG pipeline | `rag-and-retrieval-engineering` -> `retrieval-evaluation-and-reranking` -> `llm-evaluation-and-benchmarking` |
| Run a local GGUF LLM on CPU or 8 GB VRAM | `local-llm-inference-optimization` -> `llm-evaluation-and-benchmarking` |
| Productionize an ETL + ML service | `data-pipeline-engineering` -> `pipeline-orchestration-and-observability` -> `experiment-tracking-and-reproducibility` -> `model-serving-and-monitoring` |
| Audit any analysis or model report for flaws | `scientific-methodology-reviewer` |

Full routing workflows and overlap rules are documented in [`SKILL_ROUTING.md`](SKILL_ROUTING.md).

---

## Validating and Maintaining the Library

Run the built-in static validator (uses Python 3 standard library only):

```bash
python3 scripts/validate_skill_library.py
```

The validator checks:
- Presence of all required `SKILL.md` files and exact `name == folder` matching.
- Agent Skills spec compliance for `name` (lowercase `a-z`, `0-9`, `-`, max 64 chars) and `description` (non-empty, <= 1024 chars).
- Primary `SKILL.md` line budgets (warning > 350 lines, failure > 500 lines).
- Resolution of all relative markdown links (`references/`, `examples/`, `scripts/`).
- Existence and JSON schema validity of every `evals/evals.json` and `evals/cross_skill_evals.json`.
- Zero unresolved placeholders (`TODO`, `TBD`, `FIXME`, `<insert`, `PLACEHOLDER`).
- Python syntax validity (`ast.parse`) of every bundled `.py` script.

### Adding a New Skill

1. Verify the capability does not overlap an existing skill in [`SKILL_COVERAGE_MATRIX.md`](SKILL_COVERAGE_MATRIX.md).
2. Create `<category>/<skill-name>/` with `SKILL.md`, `references/`, `examples/`, and `evals/evals.json` (add `scripts/` only for deterministic automation).
3. Keep `SKILL.md` under 350 lines (hard cap 500), include explicit routing handoffs and reference-loading triggers, and verify all APIs in [`SOURCE_NOTES.md`](SOURCE_NOTES.md).
4. Update `SKILL_COVERAGE_MATRIX.md` and `SKILL_ROUTING.md`, then run `python3 scripts/validate_skill_library.py`.
