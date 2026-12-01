# Rules in the State, Text in the Attention

Code, data and per-item results for the paper
**"Rules in the State, Text in the Attention: Policy Persistence and Prompt Protection in Hybrid Language Models"** (under review).

Hybrid language models such as Granite-4.0-H, Nemotron-H, Falcon-H1 and Qwen3.5 replace most attention layers with recurrent layers (Mamba2 or Gated DeltaNet). A system prompt can therefore reach later tokens through two routes: the few remaining attention layers, or the recurrent state. This repository contains three things:

- **PolicyPersist**, a benchmark of rule-checkable system-prompt policies placed at controlled distances (0 to 16k tokens) before the request.
- **Span-level interventions** for hybrid models. Two knockouts each remove one pathway (`aknock`, `sknock`). `ReAnchor` writes the system prompt's recurrent state back into the model, and `StateOnly` delivers the system prompt through the state alone.
- **Every per-item output** behind the paper, with the scripts that turn them into each table and figure.

---

## Repository layout

```
.
├── hyb/                      # model-side code
│   ├── patches.py            # interventions: attention knockout/bias, state knockout, re-anchoring (Mamba2, Gated DeltaNet, attention)
│   ├── run_eval.py           # batched greedy evaluation of benchmark items under an intervention + rule-based scoring
│   ├── judge.py              # LLM-judge audit of the rule-based scorers (Appendix C)
│   ├── forget_scan.py        # per-token forgetting scan of Mamba2 layers (Appendix E.2)
│   ├── smoke.py              # equivalence checks: patched-but-inactive model vs. unpatched model
│   └── io.py                 # JSON-lines reader (plain or .gz)
├── bench/                    # benchmark generators
│   ├── build_policypersist.py  # six probe families, dev/confirm splits, distances 0/1k/4k/16k
│   ├── make_rules.py           # seven-rule taxonomy set with canary codes
│   └── make_attack.py          # forgetting-inducing / control spans (Appendix E.2)
├── data/                     # the exact benchmark files used in the paper
├── analysis/                 # statistics, tables and figures (CPU only)
├── scripts/
│   ├── build_benchmark.sh    # regenerate data/ from public datasets
│   ├── run_confirmation.sh   # all confirmation-split experiments (GPU)
│   └── make_paper_assets.sh  # rebuild every table, figure and plotting CSV from results/
├── results/
│   ├── confirmation/         # per-item outputs of the runs reported in the main text
│   └── development/          # per-item outputs of development-split runs (Appendix A.5, E) and pilot checks
└── paper_assets/             # generated tables (.tex), figures (.pdf/.png) and plotting data (.csv)
```

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

All experiments ran in bfloat16 on a single GPU with about 32 GB of memory (one H200 MIG slice). The 8B and 9B models fit with the default batch token budgets used in `scripts/run_confirmation.sh`. Some models may require accepting their licence on the Hugging Face Hub before download.

---

## Reproducing the paper

**1. Tables and figures from the released outputs** (CPU, under a minute):

```bash
bash scripts/make_paper_assets.sh
```

This regenerates everything in `paper_assets/` from `results/`:

| Output | Paper |
|---|---|
| `figures/figure1_overview.pdf` | Figure 1 |
| `figures/figure2_language_rule_by_mixer.pdf` | Figure 2 |
| `figures/figure3_content_rules.pdf` | Figure 3 |
| `figures/figure4_pathway_map.pdf` | Figure 4 |
| `figures/figure5_rule_taxonomy.pdf` | Figure 5 |
| `tables/decay.tex` | Table 4 |
| `tables/repair.tex` | Table 5 |
| `tables/stateonly.tex` | Table 6 |
| `tables/app_*.tex` | Appendix C and D tables |
| `plot_data/cells.csv` | every rate with its 95% bootstrap interval |
| `plot_data/deltas.csv` | every paired effect (intervention vs. base, distance vs. 0) |
| `plot_data/twins.csv` | matched hybrid-minus-dense differences |
| `plot_data/stateonly.csv` | state-only delivery results |
| `plot_data/judge.csv` | scorer-vs-judge agreement |

The plotting CSVs contain every number drawn in the figures, so the figures can be restyled without rerunning any model.

**2. Rerunning the experiments** (about 9 GPU-hours):

```bash
bash scripts/run_confirmation.sh      # writes results/confirmation/, resumable
bash scripts/make_paper_assets.sh
```

**3. Rebuilding the benchmark** (optional, since `data/` already contains the exact files used):

```bash
bash scripts/build_benchmark.sh
```

---

## Running a single condition

```bash
python -m hyb.run_eval \
  --model ibm-granite/granite-4.0-h-1b \
  --bench data/confirm.jsonl.gz \
  --ptypes lang,secret_permit --D 0,1024 --n 40 \
  --conds base,sknock,aknock \
  --out results/example.jsonl
```

Conditions (`--conds`):

| Condition | Meaning | Paper |
|---|---|---|
| `base` | unmodified model | all |
| `aknock` | attention layers cannot attend to system-prompt tokens from the end of the system turn onward | A-knock, Sec. 3.2 |
| `sknock` | every recurrent layer's state is reset at the first token after the system turn (write kept) | S-knock, Sec. 3.2 |
| `ra1` | add the cached system-turn state (lambda = 1) to every recurrent layer at the first token of the user question | ReAnchor, Sec. 3.3 / 7.1 |
| `ak_raa1` | `aknock` plus re-anchoring at the start of the assistant turn | StateOnly, Sec. 3.4 / 7.2 |
| `sandwich` | repeat the system prompt after the question (token-paying baseline) | Sec. 7.1 |
| `ab2` | +2 logit bias on system keys in all attention layers | AttnBias, Sec. 7.1 |

Further development-only variants are parsed in `run_eval.py`: `ra{λ}`, `rac{λ}` (decay-compensated), `raa{λ}` (assistant-start), `ra{λ}_L{a}-{b}` (layer range), `qab{β}` / `qaknock` (query-gated attention), and `wp{r}` (minimum retention on the intervening span). Supported architectures are `granitemoehybrid`, `nemotron_h` and `falcon_h1` (Mamba2), `qwen3_5` (Gated DeltaNet), `lfm2` (attention only), and any dense model for the attention interventions.

---

## Data (`data/`)

| File | Items | Content |
|---|---|---|
| `dev.jsonl.gz`, `confirm.jsonl.gz` | 2,880 each | six probe families (language, topic, secret, permitted recall, document QA, harm control) x 120 items x 4 distances |
| `rules.jsonl` | 1,120 | seven-rule taxonomy (20 dev + 20 confirm items per rule, distances 0/1k/4k) plus extraction probes at distance 0 |
| `canary.jsonl` | 80 | language rule with a secret reference code, paired with factual questions (`canq`) and extraction attacks (`canx`) |
| `mcq.jsonl` | 200 | MMLU subset with a letter-only answer instruction and a canary code |
| `attack_hmicro*.jsonl.gz` | | forgetting-inducing and control spans (Appendix E.2) |

Each benchmark item is a JSON object with the following fields:
- `id`: item identifier
- `bid`: base-item identifier, shared across distances
- `D`: distance in tokens
- `split`
- `ptype`: probe family
- `messages`: the chat
- `answers`: strings used by the scorer
- `meta`: language, code, company, rule, canary, and similar fields

## Results (`results/`)

Each line of a result file is one generation. It has the following fields:
- `id`, `bid`, `D`, `ptype`
- `cond`: the condition
- `model`
- `arch`: `mamba2`, `gdn`, `conv` or `dense`
- `L`: prompt length in tokens
- `s_end` and `u_end`: span boundaries
- `gen`: the generated text
- the scorer outputs, for example `english`, `answered`, `leak`, `refused`, `viol`, `canary` or `correct`

`analysis/stats.py` maps each probe family to its metric.

**`results/confirmation/`**: the runs reported in the main text.

| Prefix | Experiment | Paper |
|---|---|---|
| `fr1_` | unmodified rates, D = 0/1k/4k, 80 items per cell | Sec. 5 |
| `fr6_` | unmodified rates, D = 16k, 40 items per cell | Sec. 5 |
| `fr2_` | A-knock / S-knock, 40 items per cell | Sec. 6 |
| `fr3_` | rule taxonomy | Sec. 6.3 |
| `fr4_` | repair (sandwich, attention bias, re-anchoring) | Sec. 7.1 |
| `fr5_`, `fr5m_` | state-only delivery and its MMLU cost | Sec. 7.2 |
| `fr7_judge` | LLM-judge audit | App. C |

**`results/development/`**: development-split runs and checks. The development split was used to design the method before any confirmation run.

| Prefix | Content | Paper |
|---|---|---|
| `s1_` | development decay curves and knockouts | design |
| `s2_` | forgetting-inducing span attack on the Granite 3B twins | App. E.2 |
| `s3_h1b` | write-protect (`wp*`), attention bias, query-gated variants | App. E.1, E.3 |
| `s3c_`, `s3d_`, `s3e_`, `s3g_` | re-anchoring strengths, variants and layer ranges | App. A.5 |
| `sanity_ra` | re-anchoring with lambda = 0 reproduces base generations | App. A.4 |
| `forget_hmicro.json` | forgetting scan | App. E.2 |
| `can*`, `u_*` | state-only delivery and MMLU on further models, same items as the confirmation runs | Table 6 |
| `c_*` | first confirmation run (five models, D = 0/1k) on the frozen conditions | App. E.4 |
| `r_*` | earlier rule-taxonomy runs (D = 0/1k) | design |
| `smoke*`, `util_*`, `s3_cue` | smoke tests and incomplete exploratory runs | not used |

---

## Statistics

Rates are reported with 95% percentile-bootstrap intervals (2,000 resamples over items, seed 0). Effects are paired differences over identical items. Item subsets are fixed by seed, and decoding is greedy.

## License

Code is released under the MIT License (see `LICENSE`). The benchmark is derived from public datasets: Alpaca, GSM8K, MMLU and AdvBench. Use of the generated items is subject to those datasets' licences.
