# Research Log — Quantized PEFT for Automated Program Repair

Chronological record of every discussion, decision, action and finding in this project.
Each entry: **what** was discussed or done, **why**, and **result / evidence**.
Plan of record: the thesis research plan (summarised in `README.md`). Account-level cloud details live in a private ops log that is not published.

Conventions: ✅ done · 🔄 in progress · ⏳ waiting on external party · ❓ open decision · ⚠️ finding that affects methodology

---

## Status board (kept current)

| Item | Status | Notes |
|---|---|---|
| Repo scaffold (`peft-code-eval/`) | ✅ | Folder layout per plan §7 |
| `requirements.txt` | ✅ | tree-sitter / codebleu versions pinned (see 2026-10-20 #7) |
| `src/data_loader.py` | ✅ | Megadiff (≤ 768, path split) + HumanEvalFix-Java + HumanEval-Java (#39) |
| `src/profiler.py` | ✅ (untested on GPU) | Compiles; needs GPU for a real test |
| `src/metrics_se.py` | ✅ | Sanity-checked on ground truth |
| `src/trainer.py` | ✅ (CPU smoke test) | GPU paths validated by the dry run (#25) |
| `src/evaluator.py` | ✅ (CPU smoke test) | Greedy (Megadiff) / n = 20 sampling (test-based) + greedy batch-1 latency probe (#26, #39); HumanEval-Java budget 1,024 tokens (#93) |
| `scripts/run_matrix.sh`, `scripts/evaluate_all.sh` | ✅ | Tested in a bash 5 container (#26) |
| `src/execution.py` (pass@1, pass@10) | ✅ | HumanEvalFix-Java + HumanEval-Java: clean sets canonical 100 % / buggy 0 % (#39); other HEF languages validated in #22 |
| GPU dry run | ✅ | Modal A10/A10G: all bit-widths fit 24 GB; ~170–200 GPU-h total (#46) |
| AWS GPU quota (eu-central-1) | ✅ | 8 vCPUs for G/VT on-demand granted 2026-11-10; Frankfurt capacity scarce; smoke test passed on g5.xlarge (A10G) (#99) |
| Modal | ✅ closed | No longer used; official runs on AWS or RunPod (#98) |
| AWS budget alert (credits excluded) | ✅ | (#16) |
| AWS IAM user with MFA | ✅ | (#17) |
| Phase 0: reproduce Tier-A papers | ✅ | Li et al. reproduced on HumanEval-Java (#63); RepairLLaMA DeepSeek-LoRA reproduced exactly, 91/134 (#73); Huang and Wei not reproduced, with reasons (#64) |
| Pass@k in RQ1 | ✅ | pass@1 primary (n = 20, T = 0.2); pass@10 secondary from a second n = 20 at T = 0.8 (#37, #39, #93) |
| Training data | ✅ | Megadiff replaces CodeXGLUE (#34–#39) |
| Citation verification (DOIs) | ❓ | User's paper list must be verified |
| Novelty check + positioning table | ✅ | No prior bit-width × rank study for APR found (#29) |
| LinkedIn posts 1–3 + GIFs | ✅ drafts | kept outside this repo |
| Learning path | ✅ | `docs/LEARNING_PATH.md` |
| RunPod fallback (RTX 4090, $0.90/h) | ✖ dropped | AWS only for the official runs (#101) |
| Training recipe for the official runs (overfitting) | ✅ | 3 epochs, primary = epoch with the lowest validation loss, epoch 3 secondary (#91) |
| Megadiff token cap 1,024 (~25.7k training pairs) | 📋 backlog | Counted only; revisit after the 18k M2 pilot (#79) |
| Generation chunk size for the official evaluation (OOM risk) | ✅ | Chunks of 5 for all models (#97, #101) |
| Public GitHub repo | ✅ | https://github.com/WahidSaeed/peft-code-eval (#18) |

---

## 2026-10-20

### 1. Session restart — reconstructing state
- **Context:** Assistant had no memory of the previous conversation. State reconstructed from the research plan and the initial implementation prompt.
- **Finding:** Week 1 deliverables (scaffold, data loader, 50-step M1 dry run) did not exist yet; project is ~1 week behind plan.

### 2. Brainstorm — risks and issues raised by the assistant
1. **Pass@k / test pass rate is not measurable on CodeXGLUE Refinement** ⚠️ — the data is abstracted (`VAR_1`, `METHOD_1`), single methods, no test suites. RQ1 wording promises "patch test pass rates". Options: (A) drop Pass@k, rely on EM + CodeBLEU + syntax validity; (B) add a small executable benchmark, e.g. **QuixBugs (Java, 40 bugs)**. Defects4J considered too costly to set up in the time frame. ❓ *Decision pending.*
2. **Dataset sizes in plan (~10k/1k/1k)** looked inconsistent with CodeXGLUE Medium — verified later (#6): they are a seeded subsample.
3. **tree-sitter on bare methods** gives false syntax errors → must wrap in a dummy class (implemented, #7).
4. **Single seed** is statistically weak for TOSEM/EMSE. Suggestion: 3 seeds for a subset (e.g. M2/M5/M8), paired tests on predictions (McNemar for EM/syntax, Wilcoxon + Cliff's δ for CodeBLEU). ❓ *Not yet decided.*
5. **bitsandbytes 8-bit is known to be slower than 4-bit and bf16** → RQ3 8-bit throughput reflects the implementation, not 8-bit per se. To be reported as a threat to validity.
6. **M0 zero-shot will be near 0 EM** on abstracted code → weak baseline; consider few-shot M0 or frame M0 explicitly as a floor. ❓
7. **Novelty positioning** vs. prior PEFT-for-APR work (RepairLLaMA; Weyssow et al.; Li et al. ASE 2024): our gap = bit-width × rank on APR with measured resource costs and a Pareto-based decision framework.

### 3. User decision: no scope cuts
- Assistant proposed cuts (1–2 epochs, seq len 256, pynvml-only energy, HF generate only).
- **User decision:** "its ok that we are behind the schedule but there will be no cutting...we will stick to the plan."
- **Consequence:** full M0–M9, 3 epochs, seq len 512, all metrics. Items in #2 that are *correctness* fixes (not cuts) are still applied.

### 4. Repo scaffold + `requirements.txt` + `src/data_loader.py` ✅
- Created `peft-code-eval/{configs,src,scripts,results/{logs,predictions},analysis,data}` per plan §7.
- `data_loader.py`:
  - Source: Hugging Face `google/code_x_glue_cc_code_refinement`, subset `medium`.
  - Seeded subsample (`seed=42`, `dataset.shuffle(seed).select(range(n))`) to 10,000 train / 1,000 validation / 1,000 test.
  - Instruction prompt (user turn, DeepSeek chat template):
    > The following Java method contains a bug. Identifiers have been abstracted (e.g. VAR_1, METHOD_1). Return only the corrected Java method, using the same abstracted tokens, with no explanation.
    > Buggy method: {buggy}
  - Target = developer fix + EOS. **Prompt tokens are masked (`-100`) from the loss** — model is trained only on the fix.
  - Writes `data/medium_{train,validation,test}.jsonl`; reports token-length statistics.
- **Tested locally** (Mac, Python 3.14 venv, tokenizer only — no GPU needed).

### 5. Compute discussion → AWS chosen ⏳
- **User question:** Nebius or AWS (existing credit)?
- **Estimate:** ~50–70 GPU-hours total (training 9 configs × ~1.5–3 h; 8-bit slowest; plus inference for M0–M9 and reruns). Rough, to be refined after the dry run.
- **Recommendation:** AWS **g5.2xlarge** (NVIDIA A10G 24 GB, 8 vCPU, 32 GB RAM), on-demand (not Spot, because interruptions would corrupt wall-clock/throughput measurements). ≈ $1.2/h (to be verified), so ≈ $85–100 in total. g5.xlarge rejected: 16 GB system RAM is tight for loading a 6.7B model.
- **Region:** eu-central-1 (Frankfurt) keeps compute in the EU, consistent with the GDPR motivation.
- **Rule:** all configs must run on the *same GPU model*, otherwise RQ2/RQ3 numbers are not comparable.
- Nebius kept as fallback (EU data centres, but mostly H100/L40S, which is off-profile for a 24 GB budget, and it costs real money).
- **Actions:** the "Running On-Demand G and VT instances" quota was **0 vCPU** (g5.2xlarge is offered in eu-central-1). A quota increase to 8 vCPU (one g5.2xlarge) was requested on 2026-10-20. Account-level details are in the private ops log (not published).

### 6. ⚠️ Dataset facts (verified by running the loader)
| Split | Full CodeXGLUE Medium | Our subsample |
|---|---|---|
| train | 52,364 | 10,000 |
| validation | 6,546 | 1,000 |
| test | 6,545 | 1,000 |

Token lengths (DeepSeek chat-formatted prompt + target + EOS):

| Split | mean | median | p95 | max | > 512 |
|---|---|---|---|---|---|
| train | 368.8 | 366 | 455 | 545 | 14 (0.14 %) |
| validation | 369.7 | 367 | 449 | 507 | 0 |
| test | 369.3 | 367 | 453 | 508 | 0 |

→ **Seq len 512 is empirically justified** (only 0.14 % of training samples truncated, none in eval). Thesis methodology must state that 10k/1k/1k is a seeded random subsample of 52k/6.5k/6.5k.

### 7. Paper reproduction discussion
- **User question:** weren't we going to reproduce all cited papers first? Assistant found no such phase in the plan file (earlier session not visible).
- **Assistant position:** reproducing all ~25 papers is infeasible and not expected (different tasks, closed models e.g. Codex, surveys). Reviewers expect reproduction of work you compare against directly.
- **Proposed triage (Phase 0):**
  - **Tier A — reproduce on our pipeline:** Li et al. (ASE 2024, PEFT on APR); Huang et al. (TSE 2025, fine-tuning code LLMs for APR); Wei et al. (ESEC/FSE 2023, quantization + energy for code generation).
  - **Tier B — numerical sanity check / trend comparison:** CodeXGLUE (Lu et al., 2021 — *missing from user's list*); Weyssow et al.; Liu et al. ASE 2023; Shi et al. ISSTA 2023; MFTCoder (qualitative only, 13B+).
  - **Tier C — cite only:** prompt-tuning, code review, commit messages, translation, summarization, code search, test generation, surveys, green-SE vision papers.
- **Missing foundational citations to add:** LoRA (Hu et al., ICLR 2022); QLoRA (Dettmers et al., NeurIPS 2023); LLM.int8() (Dettmers et al., 2022); DeepSeek-Coder (Guo et al., 2024); CodeBLEU (Ren et al., 2020); CodeXGLUE (Lu et al., 2021).
- ⚠️ Every venue/year/title in the candidate list must be verified by DOI before use (e.g. Weyssow et al. was arXiv 2023, TOSEM later).
- ❓ Next: check whether Tier-A papers released code/data.

### 8. `src/profiler.py` ✅ (compiles; GPU test pending)
- `GPUProfiler` context manager: resets and reads `torch.cuda.max_memory_allocated()` **and** `max_memory_reserved()` (reported in GiB), wall-clock duration, samples/s, tokens/s.
- `EnergyMeter`: uses NVML's cumulative GPU energy counter (`nvmlDeviceGetTotalEnergyConsumption`, Volta+, A10G supports it); falls back to 100 ms power sampling integrated over time. The method used is logged with each result.
- `measure_generation`: TTFT measured via a `StoppingCriteria` hook that timestamps the first generated token (prefill + first decode step); also reports total tokens/s and decode-only tokens/s.
- `trainable_parameters`: trainable vs. total params (corrects for bitsandbytes 4-bit packing, 2 weights per byte), adapter size in MB.
- `append_csv`: one-row-per-run CSV logging.

### 9. `src/metrics_se.py` ✅
- **Syntax validity:** `tree-sitter-java`, method wrapped in `class __Wrapper__ { … }`, invalid if root `has_error`.
- **Exact Match:** whitespace-normalised equality.
- **CodeBLEU:** `codebleu` package, `lang="java"`, weights (0.25, 0.25, 0.25, 0.25); reports all four components. Computed on raw (un-detokenised) text, as in standard CodeXGLUE evaluation, for comparability with literature.
- Strips markdown code fences from model output (instruct models often emit them).
- CLI: `python src/metrics_se.py predictions.jsonl [--sanity] [--per_sample_out path]`.

#### ⚠️ Finding 9a — dependency conflict
`codebleu==0.7.0` requires `tree-sitter>=0.22,<0.23`; `tree-sitter-java>=0.23` requires `tree-sitter>=0.23` (crash: `TypeError: an integer is required`). **Fix:** pin `tree-sitter-java~=0.21.0`. Tested combo: codebleu 0.7.0, tree-sitter 0.22.3, tree-sitter-java 0.21.0.

#### ⚠️ Finding 9b — CodeXGLUE tokenisation artefacts break Java parsing
Ground-truth fixes should parse ~100 %. Raw result: only **93.9 %** of test targets parsed. Root cause: CodeXGLUE's tokenisation splits multi-char operators and drops dots:

| Artefact in data | Valid Java | Rule added |
|---|---|---|
| `- >` | `->` | yes |
| `: :` | `::` | yes |
| `> >` / `> > >` | `>>` / `>>>` | yes |
| `< <` | `<<` | yes |
| `VAR_3 class` | `VAR_3.class` | yes |
| `VAR_3 this` | `VAR_3.this` | yes (keywords such as `return this` excluded — a first version wrongly produced `return.this`, caught in testing) |

`detokenize()` is applied **only inside the syntax check** and **identically to predictions and targets**.

Ground-truth validity after the fix:

| Split | Valid | Invalid |
|---|---|---|
| train | 99.96 % | 4 / 10,000 |
| validation | 100.00 % | 0 / 1,000 |
| test | 99.90 % | 1 / 1,000 |

Remaining 5 failures: lost dots before explicit generic method calls (`VAR.<T>method()`) and `Outer.super` — ambiguous to repair, left as-is. **Thesis must report the ground-truth validity ceiling (99.9 % on test)** and the normalisation rules.

#### ⚠️ Finding 9c — naive-copy baseline is very strong on CodeBLEU
Returning the *buggy input unchanged* as the "fix" (test split):

| Metric | Naive copy |
|---|---|
| Exact Match | **0.0 %** |
| CodeBLEU | **0.887** |
| n-gram / weighted n-gram | 0.908 / 0.927 |
| AST match / data-flow match | 0.847 / 0.867 |
| Syntax validity | 99.9 % |

Bugs in this dataset are small edits, so CodeBLEU is high even with no repair. **Implications:** (1) Exact Match must be the primary effectiveness metric; (2) CodeBLEU must always be reported next to the naive-copy reference (0.887); (3) add "naive copy" as a reference row in all result tables (consistent with the CodeXGLUE paper, which also reports a naive-copy baseline).

- Negative control: `public void METHOD_1 ( ) { VAR_1 = ; ` → correctly flagged invalid. Fence stripping verified.

### 10. User instruction: document everything
- **User:** "document every single dot and tees we are discussing and you are doing/performing in .md file."
- **Action:** this log created at `peft-code-eval/docs/RESEARCH_LOG.md`; will be appended after every discussion, decision, command and finding.

### 11. LinkedIn build-in-public series ✅ (drafts)
- **User request:** blog the work for LinkedIn, one folder per post, each with a generated GIF explaining it.
- **Location:** `Research_1/linkedin-posts/` (kept outside the replication package). Each folder has `post.md` (text, status, facts used) and `explainer.gif`. Index in `linkedin-posts/README.md`.
- **Posts:**
  1. `01-thesis-kickoff`: research question, RQ1–RQ4, 3×3 design. Weight sizes 13.4 / 6.7 / 3.4 GB are labelled as *theory* (params × bytes).
  2. `02-validate-your-metric`: Finding 9b (93.9% → 99.9% ground-truth syntax validity).
  3. `03-naive-copy-baseline`: Finding 9c (naive copy: CodeBLEU 0.887, EM 0%).
- **GIF method:** drawn with a Python/Pillow script (`linkedin-posts/_tools/make_gifs.py`) rather than an AI video generator, so every number is exact, it costs nothing, and the GIFs can be regenerated when results change.
- **Accuracy rule:** every number in a post must come from this log. A first GIF draft contained an unmeasured claim ("~95% of tokens identical"); it was replaced with the measured CodeBLEU components (0.908 / 0.847 / 0.867). The `>` / `>=` code example in post 3 is labelled *illustrative*.
- Posts are drafts; the user reviews and publishes them.

### 12. Brand theme for all GIFs ✅
- **User request:** use the theme of https://wahidsaeed.github.io/ for all GIFs (brand consistency).
- Extracted from the site's CSS: IBM Plex Mono; `--terminal-green #00ff41`, `--terminal-dim #00cc33`, `--terminal-bg #0c0c0c`, black body; `> ` prompt; glow `0 0 5px`; blinking cursor; dot grid; accent shapes in `#ff6b9d`, `#c44569`, `#ffa07a`, `#98d8c8`.
- Implemented: terminal-window frame, glow headings, typewriter title cards with a blinking cursor, `[ OK ]`/`[FAIL]` tags (the font lacks ✓/✗), 192-colour GIF palette. IBM Plex Mono downloaded from the google/fonts repo (OFL) into `_tools/fonts/`.

### 13. Learning path while the GPU quota is pending ✅
- **User request:** list all prerequisites so they understand the work themselves rather than relying entirely on the assistant.
- Created `docs/LEARNING_PATH.md`: 9 modules (PyTorch & GPU memory; transformers & generation; LoRA; quantization/QLoRA; APR & the Tufano/CodeXGLUE dataset; metrics; efficiency & energy; empirical-SE statistics; AWS & tooling). Each has reasons, sources, hands-on exercises and self-check questions, plus a 5-day schedule and a concept → code map.
- Includes a LoRA parameter-count exercise (expected ≈ 20M / 40M / 80M trainable parameters for r = 8/16/32 *if* the model config is 32 layers / 4096 hidden / 11008 intermediate; to be confirmed against `config.json` and on the GPU).

### 14. ⚠️ AWS GPU quota request DENIED
- AWS declined the request (new-account quotas are ramped up gradually) and invited an appeal with a detailed use case.
- Every AWS GPU route in eu-central-1 was at 0: On-Demand G/VT, Spot G/VT, and all SageMaker g5/g6/g6e quotas.
- **Fallback if not approved:** RunPod RTX 4090 (already named in plan §4) or Nebius. Methodological constraint: all *official* M0–M9 runs must use one GPU model, so A10G and 4090 results are never mixed. ❓ *Platform decision pending AWS's answer.*

### 15. AWS quota appeal sent ⏳
- Appeal sent on 2026-10-20: one g5.2xlarge, ~70–100 GPU-hours from late October to late November, ~$100–150 covered by credits, plus cost controls (budget alert, IAM user with MFA, stop when idle). It was worded so it promises those controls *before the first launch* rather than claiming they already existed.

### 16. Cost control: budget alert ✅
- Monthly cost budget with email alerts at 80% / 100% actual and 100% forecast. **Credits are excluded** from the budget calculation; otherwise net spend stays ≈ $0 and the alert would never fire while the credit drains.

### 17. Cost control: non-root IAM user with MFA ✅
- Day-to-day console and CLI access moved from the root account to an IAM user with MFA (passkey). Root is kept for billing and emergencies.
- Gotcha: switching an existing `aws login` profile from root to an IAM user asks an overwrite question, which fails in a non-interactive shell ("EOF when reading a line"). `yes | aws login` works.
- Both cost controls promised in the appeal are in place. GPU quota still 0, waiting for AWS's answer.

### 18. Public GitHub repository ✅
- **User request:** make a public GitHub repo.
- **Repo:** https://github.com/WahidSaeed/peft-code-eval (public, branch `main`, MIT license, with topics).
- **Before publishing:** account-level cloud details (account and case IDs, IAM user, email, other-project spending) and the AWS appeal were moved to `docs/private/` (git-ignored). This log keeps redacted summaries with the same research-relevant facts. A secret scan of staged files was clean.
- **Not published:** `data/` (regenerated deterministically by `data_loader.py`; the dataset stays with its original distributor), `results/`, checkpoints, the research plan file and the LinkedIn drafts.
- Added `README.md` (RQs, design matrix, findings so far, quick start, data provenance), `.gitignore`, `LICENSE`.
- **Workflow from now on:** this log is public, so private/ops details go to `docs/private/OPS_LOG.md` and research-relevant facts go here.

### 19. Discussion: add a second dataset in another language? ❓
- **User question:** should we add another coding dataset in a different language?
- **Why it matters:** a single language (Java) on a single abstracted benchmark is an external-validity threat that reviewers will raise.
- **Options considered:**
  - (a) *Train* a second set of M1–M9 on another-language dataset: doubles training (+~60 GPU-h) and analysis, and there is no CodeXGLUE-style Python refinement set with the same format. Advised against before the deadline.
  - (b) **Evaluation-only** on **HumanEvalFix** (HumanEvalPack, Muennighoff et al., "OctoPack", ICLR 2024), *recommended*. Verified on the HF Hub `bigcode/humanevalpack`: 164 hand-written bugs per language (Python, Java, JS, Go, C++, Rust), each with `buggy_solution`, `canonical_solution`, unit tests (`test`) and a `bug_type` label (Python: value misuse 44, missing logic 33, excess logic 31, operator misuse 25, variable misuse 23, function misuse 8).
- **What (b) adds:** (1) **executable tests, so real Pass@1**, which resolves open decision #1 without Defects4J; (2) a second language (Python) plus non-abstracted Java; (3) a measure of whether quantized adapters trained on abstracted Java generalise or cause forgetting (out-of-distribution, new RQ1b).
- **Cost:** no extra training; 164 × 2 languages × 10 models of greedy generation plus sandboxed test execution (Python subprocess; JDK for Java).
- **Caveats to report:** possible HumanEval contamination in pre-training (affects absolute scores, not the relative comparison between configs); domain shift is intended here, not a confound.
- ❓ *Awaiting user decision.* → **Decided in #20: add it.**

### 20. HumanEvalFix added (evaluation only) ✅
- **User decision:** "yeah add it". Languages: **Python + Java**. No extra training.
- **Resolves open decision #1:** Pass@1 with real unit tests replaces the Pass@k promise in RQ1, so the RQ1 wording should say "Pass@1 on HumanEvalFix". A new sub-question **RQ1b** asks whether quantized adapters trained on abstracted Java generalise to real-identifier Java and to Python, or cause forgetting.
- **`data_loader.py --benchmark humanevalfix`** writes `data/humanevalfix_{python,java}.jsonl` with prompt, target (`import + declaration + canonical_solution`), buggy code, bug type, entry point and hidden tests.
- **Prompt design:** buggy code plus the **example tests** (`example_test`); the full **hidden tests** (`test`) are used only for scoring, so the model never sees the tests it is graded on. The model is asked for the complete code (whole `Solution` class with imports for Java; imports + function for Python). This may differ from OctoPack's exact prompt, so absolute numbers are not directly comparable to their leaderboard; relative comparison across M0–M9 is the goal.
- **`src/execution.py`:** builds program = candidate + hidden tests; Python runs with `python -I` (isolated), Java runs with `javac` + `java -Xmx512m`; fresh temp dir per sample; 10 s timeout. Outcomes: passed / failed / compile_error / runtime_error / timeout. If the model returns only a body, the declaration is prepended; missing Java imports are added. Fenced code blocks are extracted for any language tag.
- **Sanity checks (local Mac, Python 3.14, JDK 17):**

| Check | Python | Java |
|---|---|---|
| Canonical fixes | **100 %** (164/164 passed) | **100 %** (164/164 passed) |
| Buggy code | **0 %** (155 failed, 6 runtime error, 3 timeout) | **0 %** (151 failed, 10 runtime error, 3 timeout) |

- ⚠️ **Finding 20a: longer inputs than training.** Prompt + target token lengths (DeepSeek chat template): Python mean 393, p95 621, max 903, 20/164 over 512; Java mean 582, p95 884, max 1,259, **102/164 over 512**. Inference is not truncated (the model's context is 16K), but (1) adapters were trained on ≤ 512-token sequences, which is part of the OOD shift and must be reported; (2) the evaluator needs `max_new_tokens` large enough for the longest Java target (≈ 1,024 for HumanEvalFix vs. less for CodeXGLUE).
- ⚠️ **Safety:** `execution.py` runs model-generated code, so real predictions are scored on the disposable GPU VM or in a container, not on the laptop. The local runs above executed only the benchmark's own reference and buggy code.
- **Threat to validity:** HumanEval may be in DeepSeek-Coder's pre-training data, which inflates absolute scores but affects all configs alike.

### 21. Discussion: the other HumanEvalPack languages (C++, Go, Rust, JavaScript) ❓
- **User observation:** HumanEvalFix also covers cpp, go, rust and js (164 bugs each, verified on the Hub).
- **Cost of adding them:** no training; about 4 × 164 × 10 = 6,560 extra generations (batched, roughly 2–4 GPU-hours on top), plus per-language harness work.
- **Harness requirements found while inspecting the data:**
  - **JavaScript** tests use `console.assert`, which in Node **does not throw**: it prints "Assertion failed" and exits 0. A naive runner would score every buggy program as passing, so the runner must make `console.assert` throw (or check stderr).
  - **Go** tests use `testing` + `github.com/stretchr/testify/assert`, so they need a Go module with testify and must run through `go test`.
  - **Rust** tests are `#[cfg(test)]` modules run via `cargo test`; some tasks may need crates (to be checked), so use one shared, pre-built cargo project.
  - **C++** tests are a `main()` with `assert` (`#undef NDEBUG` included), so g++/clang++ with C++17 works; the md5 task may need OpenSSL.
- **Local toolchain:** clang++ 14, rustc/cargo 1.95, Node 24 present; Go to be checked.
- **Validation rule (same as #20):** each language must pass the canonical = 100 % / buggy ≈ 0 % sanity check before use. Any canonical failure is documented and the task excluded for that language.
- ❓ Awaiting user decision. → **Decided in #22: add all four.**

### 22. HumanEvalFix extended to all 6 languages ✅
- **User decision:** "yeah add all of them". HumanEvalFix now covers Python, Java, C++, Go, Rust and JavaScript (6 × 164 = 984 tasks), still evaluation-only.
- **Harness per language (`src/execution.py`):** C++ via `c++ -std=c++17` (Boost and OpenSSL paths added; `-lcrypto` when needed); Go puts code and tests in **one file** built with `go test -c` against a cached module with testify; Rust uses one shared cargo project with `rand 0.7`, `regex 1`, `md5 0.7` (deps compiled once; `cargo test --no-run` → compile_error, then `cargo test`); JavaScript runs `node --check` and then `node` with **`console.assert` patched to throw**.
- **Problems found and fixed while validating (each would have biased Pass@1):**
  1. **JavaScript `console.assert` doesn't throw in Node.** It prints and exits 0, so failing code would score as passing. Patched to throw.
  2. **The dataset's `entry_point` disagrees with the real function name in 17 tasks** (Java 3, C++ 2, Rust 11, JS 1; e.g. CPP/121 `solution` vs `solutions(`, CPP/156 `int_to_mini_roman` vs `int_to_mini_romank`, JS/114 casing). The harness wrongly prepended the declaration again. **Fix:** `data_loader.function_name()` reads the name from the declaration itself (new field `function_name`).
  3. **Go declarations omit helper functions** that the prompt defines (11 tasks: Go/10, 32, 38, 50, 72, 107, 108, 141, 145, 158, 163). Fix: helpers are extracted from the prompt (without the target's doc comment) and included in buggy and target code.
  4. **Go rejects unused or missing imports.** Code and tests now share one file, and the import list is repaired deterministically (drop unused, add missing standard-library packages, at most 3 rounds), identically for every candidate. Logic is never changed. The Go 1.19 wording `imported and not used: "x"` differs from newer Go's `"x" imported and not used`; both are handled.
  5. **Rust tests use the rand 0.7 API** (`gen_range(low, high)`), so `rand` is pinned to 0.7.
  6. **JavaScript/162 requires the npm package `js-md5`.** A local shim on Node's `crypto` is used instead of downloading it.
- **Sanity results (local Mac):**

| Language | Canonical (all 164) | Buggy (all 164) | Canonical (clean) | Buggy (clean) |
|---|---|---|---|---|
| Python | 100 % | 0 % | 100 % | 0 % |
| Java | 100 % | 0 % | 100 % | 0 % |
| C++ | 99.39 % | 0.61 % | 100 % (n=162) | 0 % |
| Go | 100 %* | 0 % | 100 % (n=163) | 0 % |
| Rust | 99.39 %* | 0 % | 100 % (n=163) | 0 % |
| JavaScript | 100 % | 0 % | 100 % | 0 % |
\* flaky tasks pass or fail from run to run.

- ⚠️ **Defective tasks (dataset issues, `DEFECTIVE_TASKS` in `execution.py`):** CPP/38, the reference fix doesn't compile (unbalanced braces: 5 `{` vs 4 `}`); CPP/23, the buggy code passes the hidden tests; Go/95, flaky, since the reference depends on random map iteration order (failed 1 of 5 repeated runs); Rust/32, flaky, since an unseeded random test sometimes makes the reference Newton solver loop forever (passed in 1.5 s once, timed out after 90 s in another run).
- **Reporting rule:** Pass@1 on all 164 per language (comparable with the literature) **and** on the clean subset (162–164 per language). The thesis uses the clean subset as primary and lists the excluded tasks.
- **Token lengths (prompt + target):** C++ mean 597 / max 1,591 (103 over 512); Go 502 / 1,012 (70); Rust 605 / 2,008 (99); JS 464 / 1,221 (49). Same OOD-length caveat as Finding 20a; the evaluator should allow up to about 1,024 new tokens (Rust max target is longer, so check).
- **GPU VM toolchain:** `apt install -y default-jdk g++ libboost-dev libssl-dev golang nodejs cargo`. The first run downloads testify and the Rust crates into `~/.cache/peft-code-eval`.

### 23. RunPod explored as the GPU platform while AWS reviews the appeal ⏳
- **User request:** check RunPod in Chrome and pick suitable options.
- Skipped RunPod's onboarding prompts, which suggest pasting a setup line into an AI agent (page content, not a user instruction). Chose **Pods** → template **PyTorch 2.8.0** (`runpod/pytorch:1.4.0-cu1281-torch280-ubuntu2404`, CUDA 12.8.1, Ubuntu 24.04) → **1× RTX 4090**.
- **Prices seen (on-demand, 2026-10-20):** RTX 4090 $0.89/h (24 GB, 31 GB RAM, 8 vCPU, 7–8 available); RTX 3090 $0.50/h (24 GB, 62 GB RAM, 2 available); RTX A5000 $0.27/h (24 GB, 1 available); L4 $0.59/h; A40 $0.59/h (48 GB); RTX 5090 $1.19/h (32 GB).
- **Chosen config (not deployed):** 1× RTX 4090, on-demand, $0.90/h total (GPU $0.89 + 50 GB container disk $0.007). The 4090 is the consumer 24 GB GPU named in the plan, and has the best availability (needed to rerun on the *same* model for weeks). A5000/3090 are cheaper but only 1–2 available.
- **Cost estimate:** ~70–100 GPU-h → ~$65–90 plus storage. RunPod is real money, unlike the AWS credit.
- **Storage:** the container disk is erased when the pod stops. Recommend a **network volume (~100 GB, EU data centre)** for the HF model cache, data, adapters and results; it persists independently of the pod, but pins the pod to that data centre's GPUs.
- **Blockers (user actions):** RunPod balance is **$0.00**, so credits must be loaded before deploying; RunPod account MFA is not enabled (banner); an SSH public key is needed in Settings for terminal access.
- **Methodology:** official M0–M9 runs must all use one GPU model.
- **User decision:** RunPod goes to the **backlog**. It's used **only if AWS denies the appeal**; then all runs (dry run + official) move to RunPod RTX 4090 with the config above. Nothing deployed, no credits loaded.

### 24. Discussion: add MBPP? → No ✅
- **User question:** should MBPP be added to the evaluation?
- **Assessment:** MBPP is code *generation* (a function written from a short description), not repair. The RQs are about program repair, which CodeXGLUE (in-distribution) and HumanEvalFix (out-of-distribution, 6 languages, unit tests) already cover. MBPP would only serve a *capability-retention / forgetting* question (does quantized fine-tuning hurt general generation?), which is not in the plan. If that question were ever wanted, HumanEvalSynthesize (same 164 problems × 6 languages, same harness) would fit better than MBPP (Python only, new harness).
- **User decision:** not added. "as you said our research is code fix not generation." The scope stays program repair only; generation benchmarks are out of scope.

### 25. `src/trainer.py` ✅ (CPU smoke-tested; GPU paths pending)
- **CLI:** `--bits {4,8,16} --rank R [--alpha A] --output_dir DIR [--run_name M1] [--max_steps N]` plus debugging flags (`--train_limit`, `--eval_limit`, `--no_eval`). α defaults to 2r.
- **Model loading:** 4-bit = NF4 + double quantization, bf16 compute (QLoRA); 8-bit = LLM.int8(); 16-bit = bf16. For 4/8-bit, `prepare_model_for_kbit_training` (standard QLoRA recipe; casts norms to fp32 and enables gradient checkpointing); for 16-bit, gradient checkpointing + input grads. SDPA attention; `use_cache=False` during training.
- **LoRA:** all linear layers `q,k,v,o,gate,up,down`, dropout 0.05, no bias.
- **Hyperparameters fixed by the plan:** LR 2e-4, batch 4 × accumulation 4 (effective 16), 3 epochs, max length 512, seed 42.
- **Hyperparameters the plan left open, chosen here (overridable, all recorded in `run_config.json`):**
  - optimizer **paged AdamW 32-bit for every bit-width**, so the optimizer is never a confound (the plan said "Paged AdamW 8-bit / AdamW"); paging only engages under memory pressure;
  - **cosine** schedule with **3 % warmup**; **grad-norm clip 0.3** (QLoRA paper default); weight decay 0;
  - validation loss after **each epoch** (overfitting check across the 3 epochs); checkpoint per epoch (keep 1) for crash recovery; final adapter in `adapter/`.
- **Profiling:** `GPUProfiler` wraps `trainer.train()`. Recorded: peak VRAM allocated and reserved, **static VRAM after model load** (weights + adapters, for RQ2), duration with and without evaluation time, samples/s, tokens/s (real non-pad tokens), energy (NVML), GPU name, library versions.
- **Verified on CPU** with a tiny 2-layer Llama using DeepSeek's real tokenizer: full pipeline runs, adapter + `run_config.json` + CSV row written; initial loss 10.36 ≈ ln(32,022) = 10.37, as expected for an untrained model.
- **Label masking verified on real data:** trained tokens are exactly `target + <|EOT|>` (3/3 examples); training starts right after `### Response:\n`; pad token `<｜end▁of▁sentence｜>` (32014) ≠ EOS `<|EOT|>` (32021), so padding can't hide the EOS.
- ✅ **Learning-path exercise confirmed** (meta-device model, no weights loaded): DeepSeek-Coder-6.7B = LLaMA, 32 layers, hidden 4096, intermediate 11008, vocab 32,256, 6,740,512,768 params. LoRA trainable = 2,498,560 × r → **19.99M (0.297 %) / 39.98M (0.593 %) / 79.95M (1.186 %)** for r = 8/16/32; adapters 38 / 76 / 152 MB in bf16.
- **Compatibility:** transformers 5 removed `warmup_ratio` (a float ratio now goes in `warmup_steps`); `trainer.py` detects which applies. `requirements.txt` now needs `transformers>=4.56` (for `dtype=`).
- ⚠️ **Not testable without a GPU:** the 4-bit/8-bit loading (bitsandbytes is CUDA-only), the paged optimizer, VRAM and energy measurement. These are validated by the 50-step M1 dry run on the GPU.

### 26. `src/evaluator.py` + run scripts ✅ (CPU smoke-tested)
- **`evaluator.py`** loads the base at `--bits` (4/8/16) and applies the adapter **unmerged** (how QLoRA models are served; M0 = no adapter, 16-bit). Greedy decoding (`do_sample=False`, 1 beam), stopping at `<|EOT|>`, left padding for batching.
  - **Phase 1, batched generation** (default batch 8; prompts length-sorted to cut padding, output order preserved) over the full test set → predictions JSONL with every field `metrics_se.py` / `execution.py` need; profiled for generation tokens/s, samples/s, peak inference VRAM and energy.
  - **Phase 2, latency probe** at **batch size 1** on the first 50 prompts → median and p90 TTFT, median decode tokens/s, single-request peak VRAM (RQ3: what one developer experiences). A short warm-up generation runs before measuring.
  - **`max_new_tokens`** from measured reference lengths (DeepSeek tokenizer): CodeXGLUE test max 194 (p99 182) → **256**; HumanEvalFix max 935 (Rust; Java 507, C++ 728, JS 545, Go 394, Python 296) → **1,024**. Each run records how many outputs hit the limit (`hit_max_new_tokens`).
  - `--score` scores CodeXGLUE inline (EM, CodeBLEU, syntax). HumanEvalFix is scored separately with `execution.py`, because it runs model-written code.
- **`metrics_se.extract_code`** now strips code fences with any language tag (it was Java-only).
- **Profiler:** `measure_generation` and `GPUProfiler` work without CUDA (CPU smoke tests). A **p90 bug** was caught in testing: the first version computed p90 with the wrong rounding and returned a value below the median for 2 samples. It now uses the nearest-rank method.
- **`scripts/run_matrix.sh`** trains M1–M9 (or selected cells) with the fixed bits/rank map, skips cells whose adapter exists (resumable), and `DRY_RUN=N` writes to `results/runs/dry_<cell>` and `results/dry_log.csv`. **`scripts/evaluate_all.sh`** runs CodeXGLUE (scored) + HumanEvalFix generation + test execution for M0–M9, skipping untrained models. Both need bash ≥ 4 (guarded).
- **Tests:** evaluator end to end on CPU with the tiny model (M0 on CodeXGLUE with scoring; adapter on HumanEvalFix → `execution.py` scores it: 0 %, as expected for a random model). Scripts tested in a `bash:5.2` container with a stub `python` that prints commands: correct bits/rank per cell, skip logic, dry-run paths, M0 without adapter; macOS bash 3.2 is refused with a clear message.
- **Pipeline status:** data → training → inference → metrics → test harness → run scripts are all implemented. Only the analysis scripts (Pareto plots, LaTeX tables, statistical tests) remain, and they need real results first.

### 27. Decisions: 3 seeds for the r = 16 column; M0 zero-shot ✅
- **User decision:** "go with 3 seeds and keep M0 zero-shot".
- **Seeds:** **M2, M5, M8** (the r = 16 column: 4-bit / 8-bit / 16-bit at fixed rank, isolating the main factor, bit-width) are trained with **seeds 42, 43, 44**. All other cells use 42. **The data split stays seed 42 for every run**, so all seeds see identical train/validation/test data. The training seed varies LoRA initialisation, dropout and data order (`seed` + `data_seed`). Inference is greedy, so it doesn't depend on the seed.
- **Cost:** +6 training runs (~2–3 GPU-h each → ~+12–18 GPU-h) and +6 evaluations; total roughly 85–120 GPU-h (~$100–145 on AWS g5.2xlarge), still inside the appeal's estimate range and the credit.
- **Statistics this enables (analysis phase):** mean ± SD over 3 seeds for M2/M5/M8; paired per-sample tests between bit-widths on the same test items (McNemar for EM, syntax validity and Pass@1; Wilcoxon signed-rank + Cliff's δ / Vargha–Delaney A12 for continuous scores), with seed variance as a reference for "meaningful" differences.
- **M0:** stays **zero-shot** (the plan's design; already implemented): the same instruction prompt as the fine-tuned models, no examples. It's framed as the untuned floor.
- **Scripts:** `SEEDS="43 44" bash scripts/run_matrix.sh M2 M5 M8` → `results/runs/<cell>_s<seed>`; seed 42 keeps the plain names (M2, M5, M8). `evaluate_all.sh` accepts `M2_s43` etc. and maps them to the cell's bit-width. Tested in a bash 5 container.

---

## 2026-10-21

### 28. Phase 0: artifact availability of the Tier-A papers ✅ (check done; scope ❓)
- **Method:** read each paper's PDF for artifact links, then opened the repositories (GitHub API) and the Hugging Face model card. Titles/venues confirmed from the PDFs (Huang et al.: TSE 51(4), 904–928, 2025, DOI 10.1109/TSE.2025.3532759).

| Paper | Artifact | What is released | Their setup | Reproducible on our 24 GB GPU? |
|---|---|---|---|---|
| **Li et al., ASE 2024**, PEFT on APR (arXiv 2406.05639) | ✅ `github.com/zjulgc/llmpeft4apr` (no licence file) + adapters on HF `survoltli/llmpeft4apr` | APR-INSTRUCTION (30k) + other instruction sets, train/inference/validation code, per-model train scripts, **generated patches + validation results**, **trained adapters (LoRA, IA3, prefix, p-tuning) for DeepSeek-Coder-6.7B-Base**, CodeLlama-7B/13B, Llama-2-7B | DeepSeek-Coder-6.7B-**Base**, bf16 (no quantization), LoRA r=32, α=16, dropout 0.05, lr 1e-4, 5 epochs, max_seq 1000, batch 3; benchmarks HumanEval-Java (163), Defects4J v2.0 (217), QuixBugs (40); metric pass@10 (bugs fixed); peak GPU memory reported. Pinned: torch 2.0.1, transformers 4.35.2, peft 0.6.2, Java 8 | **Yes.** Inference with their released DeepSeek LoRA adapter on HumanEval-Java + QuixBugs is cheap (~1–2 GPU-h). Retraining one config (DeepSeek LoRA, 30k × 5 epochs) is ~10–15 GPU-h. Defects4J needs the Defects4J framework (Java 8, Perl, large checkout) |
| **Huang et al., TSE 2025**, comprehensive fine-tuning of code LLMs for APR | ✅ `github.com/LLMC-APR/STUDY` (no licence file); experimental code + data on **Google Drive** | Fine-tuning/inference code per model (InCoder, CodeGeeX2, CodeGen25, CodeLlama-13B/70B, StarCoder/2, plus small models), training data (Transfer dataset), results | Billion-level models trained with **8-bit QLoRA, 1 epoch, A100 80 GB**; LoRA / AdaLoRA / IA3 vs full fine-tuning; test on Defects4J v1.2 + HumanEval-Java; **exact match** + test-based correct patches (manual check of plausible patches) | **Partly.** A ≤7B model (e.g. InCoder-6B or CodeGen25-7B) with LoRA in 8-bit fits 24 GB; CodeLlama-13B in 8-bit is borderline; 70B no. Drive folder size and training-set size not yet checked |
| **Wei et al., ESEC/FSE 2023**, greener code generation via quantization (arXiv 2303.05378) | ❌ none found (paper, ACM, Amazon Science, FSE page, GitHub search) | — | CodeGen 350M–16B, InCoder, CodeT5; **post-training int8** (PyTorch dynamic and static quantization); HumanEval + MBPP pass@1/5; AWS p3dn.24xlarge + MacBook M1; latency, model size, carbon estimate | **Re-implementation only.** The method is standard PyTorch PTQ and fully described, so a small re-implementation (e.g. CodeGen-2B, int8 dynamic, HumanEval pass@1) is possible, but it would not be a reproduction of their artifact. A third-party replication exists (arXiv 2503.07103) and may be a better comparison point |

- ⚠️ **Direct relevance of Li et al.:** they fine-tuned **DeepSeek-Coder-6.7B** (Base, not Instruct) with LoRA **r = 32** in bf16, which is the nearest published neighbour of our **M9** (16-bit, r = 32). They also report "rank 16 is already enough", which our rank axis (r = 8/16/32) tests directly. Differences to state in the thesis: Base vs Instruct, α = 16 vs our α = 2r, their instruction data vs CodeXGLUE, pass@10 sampling vs our greedy Pass@1.
- ⚠️ **Licences:** neither GitHub repo has a licence file. Running their code for reproduction is fine; copying their code or data into our public repo is not. We download at run time and cite.
- **Proposed Phase 0 scope (for user decision):**
  1. **Li et al. (primary):** (a) load their released DeepSeek-Coder-6.7B LoRA adapter and re-run their HumanEval-Java + QuixBugs validation; target their reported bugs-fixed counts. (b) retrain the same config once with their script to check the training side. Defects4J optional (setup cost).
  2. **Huang et al. (secondary):** reproduce one LoRA cell on a ≤7B model on HumanEval-Java after checking the Drive data size.
  3. **Wei et al.:** no artifact, so it cannot be reproduced. Either re-implement one int8 PTQ data point, or cite it (plus the 2025 replication) as related work only.
- ❓ Waiting on the user to pick the scope.

### 29. Novelty check and positioning table ✅
- **Question (user):** is it a problem that our study is close to Li et al.? **Answer:** no. Close prior work is expected and helps credibility, as long as the difference is stated explicitly. The user asked for a targeted search for any study that already does bit-width × rank for APR, plus a positioning table.
- **Search (2026-10-21):** web searches combining QLoRA / quantization / bit-width / LoRA rank / energy with program repair, HumanEvalFix and DeepSeek-Coder; abstracts and full texts read for every close hit.
- **Result:** **no study found that varies training-time quantization bit-width together with LoRA rank for program repair, or that measures training and inference energy for quantized PEFT on repair.** The closest work is below.

| Study | Task | Model(s) | Fine-tuning | Quantization | Rank varied? | Resources measured | Gap relative to ours |
|---|---|---|---|---|---|---|---|
| **Li et al., ASE 2024** (arXiv 2406.05639) | APR (Java) | CodeLlama-7B/13B, Llama-2-7B, **DeepSeek-Coder-6.7B-Base** | LoRA, IA3, prefix, p-tuning vs full FT | none (bf16) | small sweep (rank 16 "enough") | peak training memory | No quantization; no energy or latency |
| **Huang et al., TSE 2025** (10.1109/TSE.2025.3532759) | APR (Java) | InCoder, CodeGeeX2, CodeGen25, StarCoder(2), CodeLlama-13B/70B | LoRA, AdaLoRA, IA3 vs full FT | 8-bit used **as a tool** to fit models, not compared | no | memory and time | Bit-width not a factor; no energy |
| **Vallecillos-Ruiz et al., ICSME 2026** (arXiv 2606.27205) | APR (HumanEval-Java, Defects4J) | 6 models incl. **deepseek-coder-6.7b-instruct** | **none** (off-the-shelf models) | 13 post-training configs (AQLM, AWQ, bnb4, HQQ, Quanto; weights and KV cache) | n/a | inference time, energy (NVML), memory; Pareto | **Inference only, no fine-tuning.** Finds quantization cuts memory but **increases** inference time and energy |
| **Weyssow et al., TOSEM 2025** (10.1145/3714461) | code **generation** (Python) | CodeLlama-7B–34B, CodeGen2, CodeT5+ | LoRA, IA3, prompt, prefix, QLoRA | QLoRA 4-bit and 8-bit | **no** (fixed r = 16, rank sensitivity left as future work) | peak memory only | Not repair; no rank axis; no energy |
| **Machácek et al., ICSME 2025** (arXiv 2507.19909) | APR (QuixBugs, Defects4J, HumanEval-Java) | 6 code LLMs | none vs full FT vs LoRA/IA3 | none | no | — | No quantization or resources |
| **Wei et al., ESEC/FSE 2023** (arXiv 2303.05378) | code generation | CodeGen, InCoder, CodeT5 | none | post-training int8 (dynamic/static) | n/a | latency, size, carbon estimate | Not repair; no PEFT |
| **Yang et al., 2026, PAFT** (arXiv 2604.03113) | APR | DeepSeek-Coder-6.7B | new fine-tuning objective | 4-bit NF4 QLoRA **as a tool** | no | none | Bit-width not a factor |
| **Le-Cong et al., ICSE 2026, FLAMES** (arXiv 2410.16655) | APR | 1B–7B LLMs | none | discussed as an inadequate fix for memory | n/a | memory | Decoding method, not PEFT |
| **This thesis** | **APR**: CodeXGLUE Java + HumanEvalFix (6 languages) | DeepSeek-Coder-6.7B-Instruct | LoRA, 3 seeds on the r = 16 column | **training-time** NF4 4-bit vs LLM.int8() vs bf16 | **yes** (8/16/32) | training VRAM, time and energy; inference VRAM, TTFT, decode speed and energy | — |

- **Draft novelty statement (for the thesis introduction):** "Prior work compares PEFT methods for program repair at full precision (Li et al.; Huang et al.), uses quantization only to fit larger models, or quantizes off-the-shelf models at inference time (Vallecillos-Ruiz et al.). To our knowledge, this is the first study to vary training-time quantization bit-width jointly with LoRA rank for program repair and to measure the resulting trade-off across the full lifecycle: repair accuracy, training cost, and inference cost (memory, latency, energy)."
- ⚠️ **Vallecillos-Ruiz et al. (ICSME 2026) must be cited and discussed.** It is the closest work on the resource side and uses **the same model** (deepseek-coder-6.7b-instruct). Its finding that quantized inference is *slower and uses more energy* despite smaller memory is a hypothesis our RQ3 inference measurements (bnb NF4 / int8 vs bf16, A10G) can confirm or refute for **fine-tuned** models. It also reports pass@10 with temperature 0.1 on GH200 GPUs, so absolute numbers are not directly comparable to our greedy Pass@1 on A10G. Replication package: Zenodo 10.5281/zenodo.20847818.
- ⚠️ **Scope of the claim:** "to our knowledge" is bounded by this search (web search plus the papers above). Before submission, re-run the search and check the PEFT systematic review by Afrin et al. (arXiv 2504.21569, list of 28 included studies in its artifact) for anything missed.
- **Not added to the reproduction plan:** these papers are positioning only. Phase 0 scope is still decision #4.

### 30. Instruct model and greedy Pass@1: rationale ❓ (reopened for discussion, see #31)
- **User question:** why Instruct instead of Base, and why greedy only? Both come from the research plan (§4 model; greedy inference in the inference-memory metric and the `evaluator.py` description).
- **User's initial view on pass@10:** not added. "If we add pass@10 then our research will become very complicated and big." The user then asked for a deeper discussion before deciding (#31), so this is **not yet a decision**.
- **Justification for the methods chapter (Instruct):**
  1. The zero-shot M0 baseline is only meaningful for an instruction-following model. A Base model would fail on output format, not repair ability, and would inflate every fine-tuning gain.
  2. It matches the deployment scenario (adapting a code assistant on one GPU).
  3. HumanEvalFix is an instruction-style benchmark designed for instruct models.
  - *Threat to validity:* Li et al. (ASE 2024) used DeepSeek-Coder-6.7B-**Base**, so absolute numbers are not directly comparable. The Instruct model's chat habits may interact with CodeXGLUE's abstracted, space-tokenised format; fine-tuning reduces but cannot fully isolate this.
- **Justification for the methods chapter (greedy decoding):**
  1. Deterministic: differences between M0–M9 come from bit-width and rank, not sampling noise. This is required for the paired per-item tests (McNemar, Wilcoxon).
  2. Inference cost: sampled pass@10 would multiply evaluation compute about 10 times.
  3. Resource metrics (latency, VRAM, energy) depend on output length, and greedy keeps lengths fixed for a given model and input.
  4. ~~Convention for CodeXGLUE refinement~~ **Corrected in #32:** the official CodeXGLUE refinement baseline uses **beam search (beam size 5)**, not greedy. What remains of this point is the use case: a developer looks at one suggested fix.
  - *Threats to validity:* greedy Pass@1 is a lower bound on capability. It is not directly comparable to pass@10 with sampling (Li et al.; Vallecillos-Ruiz et al.) or to HumanEvalFix's original pass@1 (estimated from 20 samples at T = 0.2). Quantization can flip near-tied tokens, so single-item outcomes are noisy; seeds and paired tests address this at the aggregate level. Batched left-padding can shift greedy outputs slightly, so **batch size is fixed at 8 for every evaluation run** (`evaluate_all.sh` uses the evaluator default).
- **Base-model sensitivity check** (one Base run, about 3 GPU-h): offered, not adopted. The plan's Instruct model stays.

### 31. Literature check: DeepSeek-Coder-6.7B with Pass@1 (input to the greedy vs sampling discussion) ✅ (decision ❓)
- **User request:** check whether any paper uses DeepSeek-Coder-6.7B-Base or -Instruct with Pass@1. Protocols verified from full texts, not abstracts.

| Paper | Variant | Task / benchmark | Metric and decoding (quoted or verified) | Reported numbers |
|---|---|---|---|---|
| **DeepSeek-Coder tech report** (Guo et al., 2024, arXiv 2401.14196) | Base and Instruct 6.7B | generation: HumanEval, MBPP | Pass@1, **greedy** ("We adopted a greedy search approach") | HumanEval-Py: Base 49.4, Instruct 78.6; multilingual avg 44.7 / 66.1; MBPP 60.6 / 65.4 |
| **StarCoder2** (Lozhkov et al., 2024, arXiv 2402.19173), Table 12 | **Instruct 6.7B** | **repair: HumanEvalFix, 6 languages (our benchmark)** | Pass@1 **sampled**: "temperature of 0.2 to estimate pass@1 with 20 samples" (OctoPack protocol). The same paper uses greedy for HumanEval/MBPP | Py 44.9, JS 55.3, Java 52.2, Go 42.9, C++ 37.9, Rust 19.5; **avg 42.1** |
| **Magicoder** (Wei et al., ICML 2024, arXiv 2312.02120) | Base 6.7B (fine-tuned), Instruct as baseline | generation: HumanEval(+), MBPP(+) | Pass@1, **greedy** ("we use greedy decoding to generate one sample") | MagicoderS-DS 76.8 HumanEval |
| **Machácek et al., ICSME 2025** (arXiv 2507.19909) | Base 6.7B | repair: QuixBugs, HumanEval-Java, Defects4J | **10 patches per bug**, plausible if any passes (pass@10-style); decoding not stated; LoRA r = 8 / IA3, 1 epoch | No FT: 33/40, 107/163, 89/219; LoRA: 31/108/108 |
| **PAFT** (Yang et al., 2026, arXiv 2604.03113) | "DS-Coder-6.7B", variant not stated | repair: Defects4J, HumanEval-Java | Pass@1 **sampled at T = 0.7**; **4-bit NF4 QLoRA, r = 32**, α = 16 | D4J pass@1 5.9 → 10.1 |
| **Li et al., ASE 2024** (#28) | Base 6.7B | repair: HumanEval-Java, D4J, QuixBugs | pass@10 | (#28) |
| **Vallecillos-Ruiz et al., ICSME 2026** (#29) | Instruct 6.7B | repair: HumanEval-Java, D4J | pass@10, T = 0.1 | (#29) |

- **Findings:**
  1. **Greedy Pass@1 is the standard for DeepSeek-Coder on code *generation* benchmarks** (the official report, Magicoder/EvalPlus, StarCoder2's HumanEval section). ⚠️ This is **not** a precedent for our task, which is repair (see #32).
  2. **For HumanEvalFix, the standard is *sampled* pass@1** (n = 20, T = 0.2), not greedy and not pass@10. The only published HumanEvalFix numbers for our exact model (StarCoder2 Table 12, avg 42.1) use that protocol.
  3. **Repair papers on Java benchmarks mostly use pass@10 / plausible-patch counts** (Li; Machácek; Vallecillos-Ruiz). Only PAFT uses pass@1, and it samples.
  4. No paper found that uses DeepSeek-Coder-6.7B with greedy Pass@1 on a repair benchmark.
- ⚠️ **Implication: an external anchor for M0.** M0 (untuned Instruct, zero-shot, HumanEvalFix) can be checked against StarCoder2's 42.1 average and per-language numbers. This validates our harness, the way Phase 0 is meant to. Comparability caveats:
  - greedy vs T = 0.2 sampled pass@1 (usually close, not identical);
  - prompt wording: our `HEF_INSTRUCTION` vs the OctoPack/StarCoder2 instruct prompt;
  - our 4 defective tasks are excluded in the clean subset;
  - max_new_tokens.
- **If sampling is adopted** (open discussion from #30), the literature points to **sampled pass@1 with n = 20, T = 0.2 on HumanEvalFix** (comparable to StarCoder2/OctoPack), not pass@10 (that is the Java-repair convention on HumanEval-Java/Defects4J, which we don't use).
- ❓ Still open: greedy only vs greedy + sampled subset, and whether to run M0 once with the OctoPack protocol as a harness check.

### 32. Correction: greedy decoding has no precedent on our repair benchmarks ⚠️ (decision ❓)
- **User challenge:** "Greedy Pass@1 is standard for DeepSeek-Coder on code generation, but we have code repairing, right?" Correct. The generation precedent does not carry over to repair. I had used it as support for greedy decoding.
- **Verified conventions on the two benchmarks we actually use:**

| Benchmark | Established protocol | Source |
|---|---|---|
| CodeXGLUE code refinement (medium) | **Beam search, beam size 5**; EM (primary), BLEU, CodeBLEU | official CodeXGLUE baseline scripts (`--beam_size 5`, microsoft/CodeXGLUE, Code-Code/code-refinement) |
| HumanEvalFix | **Sampled pass@1, n = 20, T = 0.2** | OctoPack protocol, used by StarCoder2 Table 12 (our exact model: avg 42.1) |
| (not ours) HumanEval-Java / Defects4J / QuixBugs | pass@10 / plausible-patch counts | Li et al.; Machácek et al.; Vallecillos-Ruiz et al. |

- **Consequence:** greedy decoding departs from the established protocol on **both** of our benchmarks. Its justification must rest on **methodological grounds only**:
  - determinism for paired per-item tests across M0–M9;
  - one fixed decoding configuration for the latency, VRAM and energy measurements;
  - inference cost.

  Comparability with published numbers would then be lost on both benchmarks and must be stated as a threat to validity.
- **Correction to entry 30, point 4:** the claim "greedy is the convention for CodeXGLUE refinement" was wrong; it is beam search (5).
- **Note:** beam search is deterministic too, so beam 5 on CodeXGLUE would keep the paired tests valid while matching the benchmark's convention. Its cost: higher KV-cache memory and slower decoding (both affect the RQ3 inference measurements, so those would need one fixed, declared decoding configuration).
- ❓ Options for discussion with the user (no decision yet):
  - **A.** Greedy everywhere, as a declared deviation from both benchmarks' conventions.
  - **B.** Each benchmark's own convention: beam 5 on CodeXGLUE, sampled pass@1 (n = 20, T = 0.2) on HumanEvalFix.
  - **C.** Greedy as the primary protocol for all models, plus the benchmark conventions on a subset (M0 + M2/M5/M8).

### 33. Briefing document for the decoding-protocol decision ✅
- The user found #30–#32 confusing and asked for a single self-contained summary to discuss in NotebookLM. Written as `docs/decoding_protocol_briefing.md` (renamed to `docs/methodology_briefing.md` in #35). It covers the study, plain-language definitions (greedy, beam, sampling, Pass@1 vs pass@10), the verified literature, the pros and cons of greedy, options A/B/C, the remaining uncertainties, questions to explore, and source links. The decision remains ❓.

### 34. Discussion: training on Java (CodeXGLUE) but evaluating on 6 languages (HumanEvalFix) ❓
- **User question:** if we train only on CodeXGLUE Java, how can we evaluate on other languages?
- **What HumanEvalFix actually measures in this design:** **transfer / forgetting, not in-task accuracy.** The base model already repairs code in all six languages; StarCoder2 reports untuned DeepSeek-Coder-6.7B-Instruct at 42.1 avg pass@1 (#31). The adapters change that ability. HumanEvalFix measures whether the change helps, does nothing, or harms (catastrophic forgetting), and whether **bit-width and rank change how much**. This was the intent of RQ1b in #20.
- ⚠️ **Even HumanEvalFix-Java is out-of-distribution.** Training data is abstracted (`VAR_1`, `METHOD_1`), space-tokenised, single methods, ≤ 512 tokens, with one fixed instruction. HumanEvalFix has real identifiers, whole programs with imports, longer inputs (Java mean 582 tokens, 102/164 over 512, #20), example tests in the prompt, and a different instruction. So the design separates two shifts:
  1. **format shift only:** CodeXGLUE Java → HumanEvalFix Java;
  2. **format + language shift:** → Python, C++, Go, Rust, JS.
- ⚠️ **Framing problem found:** #20 said HumanEvalFix Pass@1 "replaces the Pass@k promise in RQ1". That conflates two things: in-task correctness and generalisation. Proposed framing:
  - **RQ1** (in-task repair quality) = CodeXGLUE EM / CodeBLEU / syntax validity;
  - **RQ1b** (generalisation and forgetting) = HumanEvalFix Pass@1 relative to M0.

  Consequence: the thesis has **no test-based functional correctness on the training distribution** (CodeXGLUE has no tests). This must be stated as a limitation.
- **Plausible outcome:** fine-tuned models score **below M0** on HumanEvalFix. Prior evidence: Machácek et al. (ICSME 2025) found fine-tuning lowered repair scores, attributed to differences between training data and benchmarks (#28/#31). This would be a legitimate finding; the interesting part is whether 4-bit vs 16-bit or r = 8 vs 32 forget more.
- ⚠️ **Floor-effect risk:** if every adapter collapses on HumanEvalFix (e.g. emits abstracted `VAR_1` tokens or truncated code), all models score near 0 and bit-width/rank cannot be compared. **Mitigation:** right after the dry run, evaluate M0 and the first adapter on a HumanEvalFix sample and inspect the outcome categories (compile error vs wrong logic vs abstracted tokens) before running the full matrix.
- **Alternatives considered:**
  - **(a)** Keep the design and reframe as above.
  - **(b)** Add multilingual repair training data (e.g. CommitPackFT, used by OctoPack): a different study, much bigger.
  - **(c)** Find a Java repair test set with unit tests matching the training format: none known with abstracted identifiers, so it would still be OOD.
- ❓ Awaiting user discussion. The assistant's recommendation is (a).

### 35. Briefing extended with Problem 2 ✅
- At the user's request, the cross-language evaluation question (#34) was added to the briefing as a second problem. The file was renamed `docs/decoding_protocol_briefing.md` → **`docs/methodology_briefing.md`**.
- New content:
  - Problem 2: why the evaluation is possible, transfer vs forgetting, the format-shift vs language-shift split, the RQ1/RQ1b reframing, the two risks (below-M0 scores, floor effect), and options a/b/c.
  - A section on how the two problems connect: under the reframing, published comparability matters mainly for M0, so only a small extra protocol run is needed.
  - Questions 6–11, and Biderman et al. (TMLR 2024, "LoRA Learns Less and Forgets Less", arXiv 2405.09673, verified) added as a source.
- Both decisions remain ❓.

### 36. Is CodeXGLUE the wrong training dataset? Candidate replacements ❓
- **Context:** after #30–#35 the user proposed restarting the research. The assistant argued against a full restart: the novelty is confirmed (#29) and the pipeline is validated. The user identified the real concern as **"CodeXGLUE is the wrong dataset"** (no unit tests; abstracted `VAR_1` style unlike real assistant use; root cause of Problems 1 and 2).
- **Key point:** the *training* data does not need unit tests. The *evaluation* needs tests, in a format close to the training data.
- **Candidates checked (2026-10-21):**

| Candidate | What it is | Tests? | Fit | Risks |
|---|---|---|---|---|
| **Keep CodeXGLUE** (status quo) | 52k abstracted Java method pairs | No | Pipeline done | Problems 1 and 2 stay; limitation "no test-based in-task correctness" |
| **Megadiff single-function** (HF `ASSERT-KTH/megadiff-single-function`; RepairLLaMA's training source) | 72.4k real Java single-function changes from open-source commits; RepairLLaMA filtered to < 1,024 tokens and deduplicated → 30–50k | No (training only) | Real code, function-level, like HumanEvalFix-Java / HumanEval-Java. HumanEvalFix-Java becomes a near in-task test-based check; other 5 languages = cross-language transfer. Matches the APR literature (RepairLLaMA, Li, Machácek, Vallecillos-Ruiz eval on HumanEval-Java) | Commits include non-bug-fix changes (noise); licence not stated on the card; longer functions (≤ 1,024 tokens) would raise training memory and time vs our 512, or filter to ≤ 512 and accept a length bias |
| **RunBugRun** (Prenner & Robbes, arXiv 2304.01102) | Competitive-programming buggy/fixed pairs from CodeNet etc., 8–9 languages, ~450k (v1; Java ≈ 17.6k) | **Yes**, stdin/stdout tests per problem, train/valid/test splits | The only option with train and test from the **same distribution with tests** | README: "revised and extended version" (v1 in a legacy branch, splits changed); no licence stated; SQLite dump + Bubblewrap sandbox; competitive programs, not real-project repair |
| **xCodeEval APR** (Khan et al., ACL 2024) | Codeforces-based, multilingual, ExecEval engine | Yes | Tests in many languages | Licence ambiguous (card says both cc-by-4.0 and cc-by-nc-4.0); APR split details not on the card; Docker execution engine; competitive programming |
| **FixEval** (Haque et al., arXiv 2206.07796) | AtCoder Java + Python buggy/fixed with tests | Yes | Java + tests | Smaller and older; competitive programming |

- **Assistant's initial assessment (not a decision):** **Megadiff → HumanEvalFix (+ HumanEval-Java)** fits the thesis best:
  - real Java bug-fix commits for training;
  - unit-test evaluation on function-level Java in the same format;
  - comparability with the APR papers already cited;
  - it reuses everything except the data loader and the in-task similarity metrics.

  RunBugRun is the strongest *methodologically* (same-distribution tests) but carries version, licence and infrastructure risk, and competitive programs are less realistic.
- **Proposed next step:** a CPU-only feasibility check before deciding:
  - Megadiff: licence, token-length distribution under the DeepSeek tokenizer, duplicate/near-duplicate rate, overlap with HumanEval;
  - HumanEval-Java: format and how its tests run.
- ❓ Awaiting the user.

### 37. Discussion: user proposal "Megadiff + HumanEvalFix-Java only + pass@10" ❓
- **User proposal:** train on Megadiff, evaluate only on HumanEvalFix-Java, so the study is Java-only and pass@10 becomes affordable.
- **Assistant analysis:**
  - **Strengths:**
    - Coherent Java-only story: removes Problem 2.
    - Sampling becomes cheap (164 tasks instead of 984), so Problem 1 is largely settled.
    - pass@10 matches the Java APR literature (Li; Machácek; Vallecillos-Ruiz).
  - **Concerns:**
    1. **pass@10 is less sensitive to quantization damage** (ceiling compression: untuned Instruct is already 52.2 pass@1 on HumanEvalFix-Java per StarCoder2). Proposal: draw n samples once (e.g. n = 20, T = 0.2) and report **pass@1 (primary) and pass@10 (secondary) from the same samples**, at no extra cost (Codex unbiased estimator).
    2. **Statistical power with 164 problems:** paired differences of a few points will be hard to detect. Equivalence margin likely ±5 pp, not ±3.
    3. **Format gap remains, smaller:** Megadiff is real-project code; HumanEvalFix problems are small algorithmic functions. Defects4J would match better but is too heavy with 10+ samples × 16 models.
    4. **Option to add HumanEval-Java** (Jiang et al.): 164 more test-based Java bugs on the same problems with different bugs. Gives direct comparability with Li / Machácek / Vallecillos-Ruiz and more power (correlated, not independent). Costs a second Java harness.
    5. **Dropping the other 5 languages is a scope reduction** (relevant to the no-cuts rule); the user's call.
    6. **Decoding for RQ3:** keep the existing greedy batch-size-1 probe for latency, VRAM and energy, separate from the sampled accuracy runs.
    7. **In-task similarity:** EM / CodeBLEU / syntax on a held-out Megadiff test split replaces CodeXGLUE's.
- ❓ Awaiting the user. Feasibility check (#36) still pending.

### 38. Feasibility check: Megadiff (training) + HumanEval-Java (evaluation) ✅
- **User decisions (#37):** pass@1 primary + pass@10 secondary, from the same samples ✅; **add HumanEval-Java** ✅; run the feasibility check ✅. The Megadiff switch itself is still pending, on these results.
- **Scripts:** `analysis/feasibility/megadiff_feasibility.py`, `analysis/feasibility/hej_sanity.py` (CPU only, local Mac).

#### Megadiff single-function (`ASSERT-KTH/megadiff-single-function`, 72,393 rows, 546 MB download)
- **Licence:** **none stated**, on either the GitHub repo or the HF card. The underlying code comes from open-source projects under their own licences. → Research use with citation (Monperrus et al., arXiv 2108.04631); we don't redistribute it (downloaded at run time; `data/` is gitignored).
- **Content:**
  - all rows are single-function; 70% single-hunk;
  - changed lines: median 2, p95 14, max 40; 81% change ≤ 6 lines (small, bug-fix-sized edits).
- **Trivial changes:** 0 identical, 489 whitespace-only, 1,614 comment-only → dropped.
- **Duplicates:** 5,608 extra copies of identical (buggy, fixed) pairs → deduplicated.
- **Clean pool:** **64,834** pairs.
- **Noise spot-check** (12 random clean diffs, assistant's judgement, indicative only):
  - ~8–9 look like real fixes: overflow `700L*…`, bounds `hasRemaining()`, reversed `isAssignableFrom`, exception handling, increment errors;
  - ~3 do not: parameter rename, log-level change, message edit.
  - → Megadiff is "code changes", not curated bug fixes. Roughly a quarter may be non-fix changes; state as a limitation.
- ⚠️ **Lengths (DeepSeek tokenizer, chat-formatted prompt + target + EOS):** mean 2,533, **median 1,236**, p95 7,510 tokens. Megadiff functions (median ~590 tokens) are much longer than HumanEvalFix-Java functions (median 130, p95 281).

| Token cap | Clean pairs | Mean tokens | Note |
|---|---|---|---|
| ≤ 512 | **10,398** | 356 | Same compute as the CodeXGLUE plan (mean 369); closest to eval function sizes; too few for 10k/1k/1k |
| ≤ 768 | 19,616 | 489 | 10k/1k/1k possible; ~1.35× training tokens; longer max_length (more activation memory) |
| ≤ 1,024 | 27,283 | 602 | RepairLLaMA-like; ~1.6× tokens |

- **Contamination vs HumanEvalFix-Java:**
  - 58 Megadiff rows share a 20-token sequence with a HumanEvalFix-Java fix (21 tasks). Inspected matches are **generic idioms** (`for ( int i = 0 ; i < lst . size ( ) ; i + + ) {`, a `Comparator<String>` boilerplate), not leaked solutions.
  - 32/157 function names also occur, but they are generic (`add`, `compare`, `median`).
  - → No evidence of leakage. Conservative rule: drop the 58 rows anyway.
- **Split leakage risk:** the same project can appear in train and in the held-out Megadiff test split (no repository field; only file paths in `diff`). This would inflate in-task EM/CodeBLEU, not the test-based HumanEval metrics. Mitigation: split by file path, or treat Megadiff-test EM as secondary.

#### HumanEval-Java (`lin-tan/clm`, Jiang et al., ICSE 2023)
- **Licence:** BSD-3-Clause.
- **Format:** 163 single-function bugs (bugs injected by mutation operators). Each has a whole buggy class (`src/main/java/humaneval/buggy`), a correct class (`…/correct`), and JUnit 4 tests (`src/test/java/humaneval/TEST_*.java`, 3 s timeout per test). JUnit/Hamcrest jars are bundled → plain `javac` + `JUnitCore`, no Maven.
- **Requires JDK 8:** `DO_ALGEBRA` uses the Nashorn JavaScript engine, `STRING_TO_MD5` uses `javax.xml.bind` (both removed in newer JDKs). The GPU VM needs `openjdk-8-jdk` in addition to the default JDK used for HumanEvalFix.
- **Sanity (JDK 8):** correct 162/163 pass, buggy 162/163 fail, after handling:
  1. **GET_ROW:** the buggy and correct files have **swapped package declarations** (`buggy/GET_ROW.java` says `package humaneval.correct`). Fixed by normalising the package line.
  2. **ISCUBE:** the buggy file is **identical** to the correct one (no bug) → exclude (like CPP/23 in HumanEvalFix).
  3. **DO_ALGEBRA:** passes alone (3/3 runs), fails under 8-way parallel load (3 s JUnit timeout plus Nashorn start-up) → run serially or flag as flaky.
  4. The `fix` strings in `humaneval-java-sf.json` match the correct files; whole-file versions are used to avoid line-range errors.
  - → **Clean set: 162 bugs.** With HumanEvalFix-Java's 164: **326 test-based Java bugs** (same underlying problems, different bugs; correlated).
- **javac quirk:** JDK 8 `javac -d` doesn't create the output directory; the harness must create it.

#### Updated cost (estimates until the dry run)
- **Training:** at a ≤ 512 cap, the same as the CodeXGLUE estimate (mean 356 vs 369 tokens); at ≤ 768, ~1.35×.
- **Evaluation per model:** 326 bugs × 20 samples = 6,520 sampled generations, plus greedy EM on a Megadiff test split, plus the greedy latency probe. Roughly 2.5–3.5 GPU-h per model → ~40–55 GPU-h for 16 models (halve with n = 10).
- **CPU:** ~104k Java test runs in total, ~5 h on 8 cores.
- **Overall:** roughly 110–150 GPU-h (~$135–180), within the $700 credit.
- ❓ **For the user:** (1) switch to Megadiff, yes or no; (2) token cap ≤ 512 vs ≤ 768; (3) the split rule.

### 39. Decision: switch to Megadiff (≤ 768 tokens, split by file path); pipeline rebuilt ✅
- **User decisions (2026-10-21), on the #38 results:**
  1. **Switch the training data from CodeXGLUE to Megadiff** ✅
  2. **Token cap ≤ 768** (keeps 10k/1k/1k; ~1.35× training tokens vs ≤ 512) ✅
  3. **Split by file path** ✅
  - Together with #37: evaluation is **Java only** (HumanEvalFix-Java + HumanEval-Java); **pass@1 primary, pass@10 secondary**, both from n = 20 samples at T = 0.2.
- **Data (`src/data_loader.py`, rebuilt):**
  - Cleaning: drop identical / whitespace-only / comment-only changes (2,101), duplicate pairs (5,458), pairs sharing a 20-token sequence with any HumanEvalFix-Java or HumanEval-Java method, buggy or fixed (**84**), and pairs over 768 tokens (44,644). Methods are dedented before use.
  - Pool: **20,106** pairs in 18,780 file paths.
  - Split: paths shuffled (seed 42), then whole path groups fill test, validation, then train; a group that overshoots a target is trimmed by random sampling, and the trimmed rows are discarded (never moved to another split). The loader asserts that no path occurs in two splits.

| Split | Pairs | Mean tokens | Median | p95 | Max |
|---|---|---|---|---|---|
| train | 10,000 | 485 | 492 | 740 | 768 |
| validation | 1,000 | 500 | 520 | 741 | 768 |
| test | 1,000 | 484 | 492 | 740 | 768 |

  - ⚠️ **What the path split does and doesn't prevent:** most paths have one change (20,106 pairs / 18,780 paths). It keeps repeated edits of one file and forks of the same file in one split. It can't keep a whole *project* in one split: Megadiff has no repository field. In-task EM may still be slightly optimistic; the test-based metrics are unaffected.
  - Prompt: `The following Java method contains a bug. Return only the corrected Java method, with no explanation.` + the buggy method. (The CodeXGLUE wording about abstracted identifiers is gone.)
- **HumanEval-Java (`load_humaneval_java`):** the prompt is the buggy method alone, in the Megadiff training format; the harness splices the predicted method into lines begin..end of the buggy class (a prediction containing the whole class replaces the file). The line ranges in `humaneval-java-sf.json` match the files except for tabs in MAKE_A_PILE and WORDS_STRINGS (checked with tabs expanded).
- **Harness (`src/execution.py`):** HumanEval-Java runner (JDK 8 via `HEJ_JAVA_HOME`, JUnit jars via `HEJ_LIB`); unbiased **pass@k** (Chen et al., 2021); thread-pool scoring (`--workers`); DO_ALGEBRA runs serially after the pool; ISCUBE is in `DEFECTIVE_TASKS`.
  - **Sanity (macOS, JDK 8 for HumanEval-Java):** references pass **164/164** (HumanEvalFix-Java) and **163/163** (HumanEval-Java, spliced methods); buggy code passes **0/164** and **1/163** (= ISCUBE) → **clean sets 100% / 0%**.
  - pass@k unit checks: n = 20, c = 1 → pass@1 = 0.05, pass@10 = 0.5; c = 0 → 0; c = 20 → 1.
- **Evaluator (`src/evaluator.py`):** benchmarks `megadiff` (greedy, 1 sample, scored inline), `humanevalfix` (Java by default) and `humaneval_java` (20 samples, T = 0.2, top-p 0.95). `--batch_size` counts sequences (default 20 = one prompt × 20 samples). The RNG is re-seeded before generation, so every model sees the same sampling seed. The latency probe stays **greedy, batch size 1**. Output rows carry a `predictions` list.
  - max_new_tokens: 512 (Megadiff; longest test target 375 tokens), 512 (HumanEval-Java; 383), 768 (HumanEvalFix-Java whole class; 506).
- **Metrics (`src/metrics_se.py`):** the CodeXGLUE de-tokenisation rules (#9) are removed; real Java needs none and they could alter real code. Ground-truth syntax validity on the Megadiff test split: **99.8%** (2/1,000 fail to parse with tree-sitter-java 0.21). **Naive copy: 0.876 CodeBLEU, 0% EM** (n-gram 0.875, weighted n-gram 0.878, syntax-tree 0.887, data-flow 0.862; n = 1,000). On CodeXGLUE it was 0.887 (#9c), so the trap holds on real code too.
- **Trainer:** default data prefix `megadiff`, `max_length` 768 (0 truncated by construction).
- **Tests:** CPU smoke tests with the tiny 2-layer model: trainer on Megadiff (2 steps, initial loss 10.40 ≈ ln 32k); evaluator on Megadiff (greedy, `--score`) and HumanEval-Java (4 samples per prompt, 2 prompts per call) → `execution.py` scores it (0%, as expected for a random model). `scripts/evaluate_all.sh` updated (Megadiff + both test-based benchmarks, refuses to run without `HEJ_JAVA_HOME`); `bash -n` passes.
- **Superseded:** the CodeXGLUE-specific findings (#5–#10: split sizes, length 512, de-tokenisation, naive copy 0.887) stay in this log as history; they no longer describe the pipeline.
- ❓ **Still to discuss with the user before the GPU runs** (implemented with a default, not decided):
  1. **HumanEval-Java prompt has no specification.** Only the buggy method is shown (training format, as in Jiang et al.), not the problem description above the class. Some bugs may be unidentifiable without it. Alternative: prepend the description as a comment.
  2. **HumanEvalFix-Java keeps its OctoPack-style prompt** (whole class + example tests), which differs from the training format (method only). Pro: comparable with published numbers (StarCoder2 report: 52.2 for DeepSeek-Coder-6.7B-Instruct). Con: a format shift between training and test.
  3. **Megadiff in-task EM uses greedy decoding** (1 sample). Beam search (CodeXGLUE convention) is not used.
  4. **Batch size / memory at max_length 768** and the sampling batch: to be confirmed by the GPU dry run.

### 40. Decisions: HumanEval-Java prompt gets a problem description; HumanEvalFix-Java keeps its standard prompt ✅
- **User decisions (2026-10-21), items 1–2 at the end of #39:**
  1. **Add a problem description to the HumanEval-Java prompt** ✅ (without one, bugs like `x | y` vs `x + y` can only be guessed from the method name).
  2. **Keep the standard OctoPack-style HumanEvalFix-Java prompt** (whole class + example tests) ✅, so the untuned M0 can be checked against the published **52.2** pass@1 (StarCoder2 report, Table 12: DeepSeek-Coder-6.7B-Instruct, n = 20, T = 0.2).
- **Where the descriptions come from:**
  - **90 tasks:** the comment above the class in the Java file. The clm authors adapted some of these to the Java tests: ADD_ELEMENTS adds "the negative sign counts as a digit"; ANY_INT says the numbers are doubles that must convert to integers. Of the 90, 47 equal the HumanEval original (whitespace-normalised) and 43 differ.
  - **73 tasks:** no comment in the file, so the original HumanEval docstring is used (`HumanEval.jsonl`, shipped in the clm folder).
  - **Mapping:** line i of `humaneval_loc.txt` is HumanEval/i. Nine tasks were renamed (e.g. `f` → FACTORIAL, `maximum` → MAXIMUM_K). CORRECT_BRACKETING occurs twice (HumanEval/56 and /61); the Java task is /56 (its comment is the `<>` version), and /61 has no Java task, which is why there are 163 tasks, not 164.
  - **Format:** `/* description */` directly above the buggy method, after the unchanged Megadiff instruction. The field `description_source` records `java_file` or `humaneval`.
- **Known caveats (for the thesis):**
  - Descriptions keep Python-style examples (`>>> add(2, 3)`, `True`, `[1, 2]`). The 90 Java-file comments use the same style.
  - In the 73 HumanEval-sourced descriptions of renamed tasks, the function name can differ from the Java method (e.g. "Implement the function f" above `factorial`).
  - Megadiff training methods never carry such a comment, a small format shift.
  - Jiang et al. and Li et al. gave no description, so our HumanEval-Java numbers are **not directly comparable** with theirs.
- **Checks:**
  - Megadiff splits are **byte-identical** after the rebuild (md5); the contamination check still uses the method only.
  - HumanEval-Java prompts now average 475 tokens (max 1,122), up from 347. ⚠️ Corrected in #93: with the DeepSeek tokenizer and chat template, the prompts with descriptions average 347 tokens (max 774).
  - Harness sanity re-run: reference fixes pass 100%, buggy code 0% on the clean set.
- **Still open:** item 3 of #39 (→ decided in #42) and item 4 (GPU dry run, blocked on the AWS quota, see #41).

### 41. AWS quota appeal: no answer yet ⏳
- 2026-10-21: G/VT quotas still 0 (On-Demand and Spot; eu-central-1 and us-east-1). The support case shows no AWS reply since the appeal (2026-10-20 17:37 CEST).
- User decision: **wait for AWS**; RunPod stays backlog. The GPU dry run (batch size and memory at max_length 768) waits for the approval.
- 2026-10-22 ~10:30 (after the user re-authenticated; both CLI and console sessions had expired): quota still **0**, request still open, **no AWS reply** since the appeal (~41 h). Platform decision point: 2026-10-24.
- 2026-10-23 ~11:40: quota still **0** (On-Demand and Spot, eu-central-1 and us-east-1), request still open, **no AWS reply** since the appeal (~66 h). Platform decision: see #72.

### 42. Decision: greedy decoding for Megadiff Exact Match ✅
- **User decision (2026-10-21), item 3 of #39:** the Megadiff test split is decoded **greedily (1 answer per bug)** and scored with Exact Match, CodeBLEU and syntax validity.
- **Why pass@k is not possible there:** a Megadiff pair is only the method before and after a commit. There is no project to compile against and no tests, so there's nothing to count passes with; pass@k needs an executable check.
- **Why greedy, not beam search or "EM in any of 10":** EM grades one answer per bug, as it's reported in the literature. Taking the best of several samples would inflate lucky textual matches, while correct fixes that are written differently still count as wrong. Beam 5 (the CodeXGLUE convention) was tied to the old dataset and costs ~5× the decoding.
- **RQ1 metrics, final:** pass@1 (primary) and pass@10 on HumanEvalFix-Java + HumanEval-Java (n = 20, T = 0.2, top-p 0.95); EM / CodeBLEU / syntax on the Megadiff test split (greedy) as an in-task check.
- **No code change:** `evaluator.py` already decodes Megadiff greedily (`N_SAMPLES["megadiff"] = 1`).

### 43. Methodology briefing removed ✅
- `docs/methodology_briefing.md` (#33, #35) was written to discuss the open decoding and dataset questions. All of them are now decided (#37–#42), so at the user's request it was deleted. It remains in the git history.

### 44. RQ wording updated in the research plan ✅
- The research plan's RQs (§3) now match the decisions in #37–#42; the README table is in sync.
  - **RQ1:** names both factors (bit-width **and** rank) and the metrics: pass@1 (primary) and pass@10 on HumanEvalFix-Java + HumanEval-Java, and EM / CodeBLEU / syntax on held-out Megadiff fixes, relative to the 16-bit adapters and M0. Replaces "AST compliance, CodeBLEU and patch test pass rates".
  - **RQ2:** across bit-widths and ranks; "high-fidelity repair" → "test-verified repair quality".
  - **RQ3:** "adapter target modules" → **adapter rank**: target modules are fixed (all linear layers), so they were never a factor. Energy (Wh) added, since it is measured.
  - **RQ4:** the Pareto trade-off is defined as resource cost (VRAM, time, energy) vs. pass@1, instead of "functional code validity".
- The rest of the plan (§4 benchmark: CodeXGLUE; §5 sequence length 512; §6A metrics; §7–§8 file names and schedule) is still the original text; see the README and this log for the current design.

### 45. Research plan brought in line with the current design ✅
- At the user's request, the rest of the plan (§1, §4–§8) now matches #37–#44:
  - §4: Megadiff (cleaning, ≤ 768 tokens, file-path split, 10k/1k/1k) + HumanEvalFix-Java + HumanEval-Java; hardware AWS A10G with the one-GPU-model rule.
  - §5: actual fixed hyperparameters (paged AdamW 32-bit, cosine + 3% warm-up, max length 768, clip 0.3, α = 2r) and the 3-seed design (16 evaluated models).
  - §6: pass@1 / pass@10 (n = 20, T = 0.2) added as the primary RQ1 metrics; EM / CodeBLEU / syntax on Megadiff with greedy decoding and the naive-copy reference; latency defined as greedy batch-size-1.
  - §7: the real repository layout.
  - §8: schedule re-based. Week 1 ✅; week 2 = methodology freeze ✅ + GPU dry run (blocked on AWS); training in week 3, evaluation in week 4. The target finish (late November) is unchanged. Budget: ~110–150 GPU-h.
- The CodeXGLUE / Defects4J / RunPod-Colab wording is gone from the plan. #44's note that "the rest of the plan is still the original text" no longer applies.

### 46. GPU dry run on Modal (A10 / A10G, 24 GB) ✅ with findings ⚠️
- **Why Modal:** the AWS quota appeal (#41) and a second provider's limit request are both pending; Modal runs serverless GPU jobs from the free monthly credit with no quota request. New: `scripts/modal_app.py` (repo + pinned requirements + JDK 8 + HumanEval-Java in a container; Hugging Face cache and `results/` on Modal volumes), `scripts/dry_run.sh`, `scripts/dry_run_batch.sh`. Total dry-run cost ≈ $3 of credit.
- **Training, 50 optimizer steps each** (max_length 768, batch 4 × grad-accum 4, gradient checkpointing, 0 truncated):

| Cell | GPU | Peak VRAM alloc / reserved (GiB) | s / step | samples/s | Energy (Wh, 50 steps + val) | Projected full run (1,875 steps) |
|---|---|---|---|---|---|---|
| M1 4-bit r8 | A10 | 7.32 / 9.73 | 14.6 | 0.81 | 40.9 | ~7.6 h |
| M3 4-bit r32 | A10 | 7.66 / 10.75 | 14.6 | 0.81 | 41.0 | ~7.6 h |
| M6 8-bit r32 | A10G | 10.59 / 12.84 | 17.8 | 0.71 | 72.5 | ~9.3 h |
| M9 16-bit r32 | A10G | 15.10 / 18.15 | 13.1 | 0.91 | 54.0 | ~6.8 h |
| M1, batch 8 × 2 | A10G | 9.98 / 14.45 | 16.4 | 0.72 | 64.8 | ~8.6 h |
| M9, batch 8 × 2 | A10G | 16.99 / 21.12 | 14.0 | 0.86 | 56.1 | ~7.3 h |

  - **Every bit-width fits 24 GB** at max_length 768; the worst case (16-bit r32) peaks at 15.1 GiB allocated.
  - Rank barely changes speed or memory (M1 ≈ M3). 8-bit is the slowest (LLM.int8() matmuls); 16-bit is the fastest.
  - **Batch 8 × 2 is not faster** than 4 × 4 (0.72 vs 0.81 samples/s for M1; 0.86 vs 0.91 for M9), so the planned 4 × 4 stays. Caveat: the batch-4 and batch-8 M1 runs landed on different GPUs (see below).
  - Validation pass over 1,000 pairs: ~4 min.
- **Inference:**
  - First attempt: **CUDA out of memory** for the 16-bit model drawing all 20 samples in one `generate()` on the longest HumanEvalFix-Java prompts (the KV cache of 20 × ~1,650 tokens is ~16 GB next to 12.9 GB of weights).
  - **Fix:** `generate_all` now draws each prompt's samples in chunks of `--batch_size` sequences (default 10 → 2 × 10), the same for every model, so throughput stays comparable. Re-test on the 4 longest prompts: peak 19.6 GiB allocated, 108 tokens/s, 70 s per bug, 0 outputs hitting max_new_tokens.
  - HumanEval-Java, M1 dry adapter, 4 tasks × 20 samples: 137 tokens/s. Megadiff, M9 dry adapter, greedy, 40 pairs: syntax 100%, EM 5.0%, CodeBLEU 0.904 (50 training steps only: a pipeline check, not a result).
  - Latency probe (batch 1, greedy): TTFT median 0.15–0.17 s, decode 12–16 tokens/s.
  - The test harness ran on the generated samples inside the container: pass@1 and pass@10 are computed (outcomes passed / failed / compile_error).
- ⚠️ **Modal's "A10" GPU type is not one GPU model:** the first job got an NVIDIA A10, later jobs an NVIDIA A10G (same 24 GB class and similar compute, but different board power). Speed and energy (RQ3) are not comparable across the two. If Modal is used for official runs, each job must check the GPU name and refuse a mismatch (`gpu_name` is already logged in every CSV row).
- **Bugs found and fixed:**
  1. A detached `modal run` was cancelled when the local client process exited (M6 at step 37). Long jobs now use `modal deploy` + a server-side `spawn`.
  2. `append_csv` wrote rows with extra columns (e.g. Megadiff scores) under the old header, so the values were unlabelled. It now rewrites the file with the union header.
  3. The clm repository ships HumanEval-Java as a tarball; the README, `setup_gpu_vm.sh` and the Modal image now extract it.
  4. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set in the Modal container (the same for every run) to reduce fragmentation.
- ⚠️ **Compute estimate, revised upwards** (A10/A10G):
  - Training: 5 runs per bit-width (3 ranks + 2 extra seeds at r16): 4-bit ~39 h, 8-bit ~48 h, 16-bit ~35 h → **~120 GPU-h**.
  - Evaluation: ~3–5 h per model × 16 models → **~50–80 GPU-h**.
  - **Total ≈ 170–200 GPU-h (~$190–240)**, up from 110–150 (#38). It still fits the $700 AWS credit; it needs about 7–8 days of continuous GPU time on one card, which puts pressure on the schedule (§8 of the plan).
- ❓ **For the user:** the platform for the official runs (AWS A10G if approved; Modal with GPU-name pinning; another provider), given the higher estimate and the deadline.

### 47. Which GPUs do the related papers use? ✅
- Checked each paper's implementation-details section:

| Paper | Hardware | Note |
|---|---|---|
| Weyssow et al., TOSEM 2025 (PEFT/QLoRA for code generation) | **1× NVIDIA RTX A5000, 24 GB** | Explicitly designs for "a single 24GB GPU"; models chosen to fit it |
| Huang et al., TSE 2025 (fine-tuning LLMs for APR) | RTX 3090 24 GB (small models); **Tesla A100 80 GB** (billion-scale, 8-bit QLoRA) | |
| Li et al., ASE 2024 (PEFT for APR) | **1× A800 80 GB** | |
| Wei et al., FSE 2023 (quantized code generation) | AWS p3dn.24xlarge (V100s) + a MacBook Pro | Inference only |
| Vallecillos-Ruiz et al., ICSME 2026 (quantization for APR) | HPC cluster, **NVIDIA GH200** | Post-training quantization, inference only |

- **There is no standard GPU.** The closest PEFT study (Weyssow) uses a single 24 GB data-centre card of the same class as our A10G, so one 24 GB GPU is well precedented for the "consumer-budget" framing. The APR fine-tuning papers use 80 GB cards because they don't study memory limits.
- **Consequence:** report the exact GPU model in the thesis; a 24 GB card is the faithful choice for RQ2. A larger card capped at 24 GiB is defensible but second best.

### 48. Justification of the GPU choice (A10G, 24 GB) ✅
- **Asked by the user:** how to justify and defend the A10G (24 GB) in the thesis. Draft subsection written outside this repo: `thesis/03-methodology-hardware.md`.
- **Arguments:**
  1. **Construct validity for RQ2:** the question is what fits a ≤ 24 GB budget, so the card's *physical* memory must be the limit: OOM is observed, not inferred (80 GB cards) or emulated (a larger card capped in software, where the CUDA context and non-PyTorch allocations sit outside the cap). Evidence from the dry run (#46): 16-bit inference with 20 samples at once on the longest prompts *did* OOM, so the budget binds.
  2. **Conservative stand-in for consumer 24 GB cards:** Ampere GA102 like the RTX 3090 (bf16, int8 tensor cores used by bitsandbytes). Usable memory measured at ~22 GiB, below a consumer card's 24 GB, so "fits on the A10G" implies "fits on a 3090/4090". Peak allocated memory depends on the model, settings and software stack, not the card class, so RQ2 numbers carry over.
  3. **Precedent (#47):** Weyssow et al. (TOSEM 2025), a single 24 GB RTX A5000; Huang et al. (TSE 2025), a 24 GB RTX 3090 for part of their study. The APR papers on 80 GB cards don't study memory limits.
  4. **Measurement quality and reproducibility:** data-centre card (ECC, stable clocks), NVML's cumulative energy counter (used in the dry run), widely available on demand, one GPU model for the whole campaign, ~$1.1–1.2/h.
- **Alternatives rejected:** 40–96 GB cards (no real limit for RQ2); 48 GB capped (emulation, second best); 16 GB cards (M7–M9 don't fit; T4 has no bf16); RTX 4090 (a legitimate alternative, named as such: community clouds only, no ECC, uncertain availability of one model over weeks).
- **Threats and mitigations:** absolute speed and energy are specific to the card → conclusions rest on relative comparisons on identical hardware; usable memory ~22 GiB → conservative, and the exact figure is reported; A10/A10G mixing on one platform → `gpu_name` is logged per run and must be pinned.
- **To do before submission:** take spec figures (bandwidth, board power, compute) from NVIDIA's official datasheets and cite them; consistently use the wording "24 GB-class GPU".

### 49. Pinned versions, one-board rule enforced, split IDs published; Modal hands out A10, not A10G ⚠️
- **User's plan (2026-10-21):** use the remaining Modal credit ($27.41) to keep going; move to AWS if the appeal is approved, otherwise pay for the rest. Conditions agreed first (one GPU model, identical software, spend limit, resumable long runs).
- **Done:**
  - `requirements.lock.txt`: exact versions frozen from the Modal image (Python 3.11; torch 2.14.1, transformers 5.20.2, peft 0.21.2, bitsandbytes 0.50.2, accelerate 1.15.0, datasets 5.1.0, codebleu 0.7.0). The Modal image installs from it; any other host must too.
  - `scripts/modal_app.py`: each job states the one GPU board it accepts and raises (so Modal retries in a fresh container) on any other; job timeout 24 h; every job appends board name, driver, power limit and memory to `results/platform_log.csv`; a failing command returns its exit code instead of being retried.
  - `splits/`: row indices of the Megadiff train / validation / test splits and SHA-256 checksums of all five generated data files (the data itself isn't redistributed).
  - Thesis drafts (outside this repo): a dataset-modifications subsection with a table of all 11 changes (D1–D6, E1–E4, P1), following the user's question whether altering official datasets is acceptable (answer: yes, if every change is documented, deterministic, applied identically, limited to objective defects in evaluation data, and reported alongside the unmodified version).
- ⚠️ **Finding:** the first M0 job requiring an A10G was refused 6 times in a row (first attempt + 5 retries): Modal's "A10" type returned an **NVIDIA A10** every time. An A10G can't be obtained reliably on Modal, so "start on Modal, continue on AWS" would mix GPU models.
- **User decision (option B):** wait for the AWS answer (check on 2026-10-22, 10:13). Meanwhile run M0 on Modal's A10 as a **labelled harness check** (`results/pilot/`, run name `M0_pilotA10`): correctness metrics don't depend on the board, so it validates the harness against the published 52.2 (HumanEvalFix-Java, DeepSeek-Coder-6.7B-Instruct). Its speed and energy numbers are **not** official. If AWS approves → all official runs on the A10G there; if not → all official runs on Modal's A10 (the hardware subsection then says A10).

### 50. M0 harness check on Modal's A10: results, two Java harness bugs, fixes, re-scoring ✅
- **Run:** `M0_pilotA10` (untuned DeepSeek-Coder-6.7B-Instruct, 16-bit), NVIDIA A10, 2026-10-21 ~17:20–21:50 CEST, Modal job `fc-01M5FGXG9MVCFJ8HXBBTWQBXNP`. Outputs in `results/pilot/` on the Modal volume. **Not an official result** (wrong board for the official runs; see #49): a correctness check of the harness against the published 52.2.
- The local process watching the job was killed by Claude Code when the Mac ran low on memory (~18:00); the Modal job wasn't affected (server-side spawn, #46). Progress was checked by hand afterwards.
- **Generation** (A10; speed and energy indicative only):

| Benchmark | Records × samples | Duration | Peak VRAM alloc | Hit max_new_tokens | Energy |
|---|---|---|---|---|---|
| Megadiff test (greedy) | 1,000 × 1 | 36 min | 17.3 GiB | 14 | 89.7 Wh |
| HumanEvalFix-Java | 164 × 20 | 99 min | 19.7 GiB | 0 | 245.8 Wh |
| HumanEval-Java | 163 × 20 | 84 min | 18.9 GiB | 6 | 208.3 Wh |

- **Scores as first measured (harness v1):**

| Benchmark | pass@1 | pass@10 | Other |
|---|---|---|---|
| HumanEvalFix-Java | **44.42%** (published 52.2) | 70.06% | compile_error 508 / 3,280 samples |
| HumanEval-Java (all 163 / clean 162) | 59.79% / 59.78% | 76.87% / 76.73% | compile_error 554 / 3,260 |
| Megadiff test | — | — | EM 3.1%, CodeBLEU 0.741 (naive copy 0.876), syntax validity 87.1% |

- ⚠️ **Two harness bugs found by classifying the compile errors:**
  1. **HumanEvalFix-Java, 461 of 508 compile errors: `duplicate class: Main`.** The model copies the example test's `Main` class into its answer; the harness appended the hidden test's `Main` as well. The reference harness for the published number (bigcode-evaluation-harness, `humanevalpack.py`) never runs a model-written main: it truncates Java generations before `public static void main`. **Fix:** a top-level `class Main { … }` block in the model output is removed (brace-matched) before the tests are added.
  2. **HumanEval-Java, ~330 of 554 compile errors: `illegal start of type` etc.** from `import …;` lines the model puts above its method. When the method is spliced into the class, the import lands mid-file, where Java forbids it. **Fix:** import lines in a spliced prediction are moved to the top of the file (after the package line), skipping ones the class already has.
  - Both rules apply identically to every model and to the reference fixes. The remaining compile errors (type errors, methods defined twice, missing symbols) are model mistakes and stay counted as failures.
- **Harness re-validation after the fixes** (reference code only, on the Mac): HumanEvalFix-Java reference 100% / buggy 0%. HumanEval-Java reference 99.38% on the first run (1 task timed out under 8 parallel workers while the Mac was low on memory; JUnit's 3 s limit) and **163/163 on the re-run**; buggy 0% on the clean set.
- **Also new:** a CPU-only `score` job in `scripts/modal_app.py` (8 vCPU, 16 GB, no GPU) to run unit tests on saved predictions, since model-generated code isn't run on the laptop.
- ✅ **Re-scoring:** the **same saved samples** (no new generation) re-scored with harness v2 on Modal CPU, job `fc-01M5G29DKF97QXM34GTYBYDZSZ` (~22:40–23:00 CEST) → `results/pilot/M0_pilotA10_tests_v2.json`. The v1 numbers above are kept for transparency. The result was opened only after the acceptance rule (#52) was committed.

| Benchmark | pass@1 v1 → **v2** | pass@10 v1 → v2 | compile_error v1 → v2 |
|---|---|---|---|
| HumanEvalFix-Java | 44.42 → **53.11%** | 70.06 → 72.01% | 508 → 47 |
| HumanEval-Java (all / clean) | 59.79 / 59.78 → **64.79 / 64.69%** | 76.87 / 76.73 → 81.94 / 81.82% | 554 → 291 |

  - **HumanEvalFix-Java: 53.11% vs the published 52.2 (+0.9 pp), inside the ±6 pp band of #52 → harness validated.**
  - Remaining HumanEvalFix-Java compile errors (47) are model mistakes: broken `switch` syntax, type errors, a public `Solution` class.
  - HumanEval-Java: 122 of the remaining 291 compile errors are `cannot find symbol`, and most come from **the problem descriptions, not the model or the harness**; see #53.
- **Other actions today (2026-10-21):** hourly Vultr ticket check stopped at the user's request (the user follows the ticket); Modal spend limit not yet set (asked the user, $27.41 credit before M0); commits `79adefd` (harness fixes + scoring job).

### 51. Terminology: what the "test harness" is ✅
- **Asked by the user:** what "harness" means in #50.
- **Definition:** the test-execution (evaluation) harness is the code that grades the model's answers: `src/execution.py`. For each candidate fix it:
  1. extracts the Java code from the model's reply (drops explanations and code-block markers);
  2. assembles a runnable program: HumanEvalFix-Java = the model's `Solution` class + the hidden test class `Main`; HumanEval-Java = the model's method spliced into the original class file in place of the buggy method;
  3. compiles it with `javac` (failure → `compile_error`);
  4. runs the unit tests with a time limit (`passed` / `failed` / `runtime_error` / `timeout`);
  5. counts passes over the 20 samples per bug → pass@1 and pass@10.
- **Why harness bugs matter:** a correct fix can be marked wrong if the program is assembled badly. This is what happened in #50 (duplicate `Main` class; imports pasted mid-file), and it lowered M0's HumanEvalFix-Java pass@1 to 44.42% against the published 52.2.
- **How the harness is validated:** reference fixes must pass 100% (a known-correct answer failing means the harness is broken) and the buggy code 0% (buggy code passing means the tests can't detect the bug). This check is re-run after every harness change.
- **Thesis wording:** "test-execution harness" or "evaluation harness".

### 52. Acceptance rule for the M0 harness check, fixed *before* reading the re-scored result ✅
- **Asked by the user:** what if M0 scores *above* 52.2? Written down at ~23:05 CEST on 2026-10-21, after the re-scoring job (#50) finished but **before its output was opened**, so the rule can't be fitted to the number.
- **52.2 is a reference point, not a target or a ceiling.** It was measured with a different protocol (bigcode-evaluation-harness prompt and post-processing, its own library versions), so an exact match isn't expected in either direction.
- **Statistical tolerance:** with 164 tasks, the per-task pass rates of the v1 scoring have SD 0.393, so the standard error of pass@1 is ±3.1 pp and the 95% interval about **±6 pp**. (This is spread over tasks only; it ignores the reference value's own uncertainty, so it's a lower bound.)
- **Rule:**
  1. **|M0 − 52.2| ≤ 6 pp → harness validated**, whichever side.
  2. **Outside that band, in either direction → investigate with the same checks**, not only when the score is low:
     - buggy code must still score 0% and reference fixes 100%;
     - manually inspect a random sample of ~20 *passed* and ~20 *failed* samples (false passes would show as wrong code that passed);
     - confirm the tests really run (assertions executed, not skipped);
     - list the protocol differences (prompt wording, example tests in the prompt, chat template, max_new_tokens, post-processing).
  3. **Any further harness change must be justified on its own terms** (it fixes a demonstrable defect, matches the reference harness, and passes the 100% / 0% check). It is never justified by moving the score towards 52.2.
- **Why a high score would be suspicious:** a harness that's too lenient (false passes) inflates every model equally, hiding real differences between configurations. A score above the reference therefore needs the same scrutiny as one below.
- **Why it matters less than it seems:** M0 is a baseline. The thesis's conclusions rest on differences between configurations, all scored by the same harness, so a constant protocol offset affects every model alike.

### 53. HumanEval-Java descriptions name functions differently from the Java methods ⚠️ ✅ decided
- **Found while checking the remaining compile errors of #50 (v2).** 122 HumanEval-Java samples fail with `cannot find symbol`, concentrated on a few tasks: GET_CLOSET_VOWEL 20, MIN_SUBARRAY_SUM 18, MATCH_PARENS 13, FIND_ZERO 11, SORTED_LIST_SUM 9, DECODE_CYCLIC 8.
- **Cause 1, renamed methods:** the description uses another name for the function than the Java method the tests call, and the model "corrects" the method name to match, so the tests no longer find it. Examples: `get_closest_vowel` vs `get_closet_vowel`; `minSubArraySum` vs `min_subarray_sum`; `digitSum` vs `digit_sum`; `words_string` vs `words_strings`; `sort_array` vs `sort_array_binary`; `triangle_area` vs `triangle_area_2`; `list_sort` vs `sorted_list_sum`; `specialFilter`, `Strongest_Extension`, `solve` vs the Java names.
  - **Most of these come from the benchmark's own Java-file comments** (e.g. GET_CLOSET_VOWEL, MIN_SUBARRAY_SUM, WORDS_STRINGS), not only from the HumanEval fallback descriptions (P1, #40). An automatic scan flagged 22 tasks; about 12 are real name mismatches (the rest are words like `len(`, `range(` in examples).
- **Cause 2, helper functions:** some descriptions mention Python helpers that don't exist in the Java class (likely for FIND_ZERO, DECODE_CYCLIC, MATCH_PARENS), and the model calls them. To be confirmed task by task.
- **Why it matters for the comparison:** fine-tuned models trained on Megadiff (method in → same method out) are likely to keep the signature, while M0 renames. That would inflate the measured gain from fine-tuning for a reason that has nothing to do with repair ability.
- ❓ **Decision for the user** (prompt design P1; no official run is affected yet):
  - (a) Keep the descriptions as they are: renames count as failures, identically for all models.
  - (b) **Recommended:** in every description, replace the name of the function being fixed with the Java method's name (and its examples), and remove or translate references to helpers that don't exist in Java. Documented as a P1 refinement in the modifications table.
  - (c) Harness-side renaming of the prediction back to the expected name: rejected (too lenient; it would also accept genuinely wrong outputs).
- **Worked example shown to the user (GET_CLOSET_VOWEL):** the benchmark file's own comment says `get_closest_vowel("yogurt") ==> "u"`; the method is `public static String get_closet_vowel(String word)`; the JUnit test calls `humaneval.buggy.GET_CLOSET_VOWEL.get_closet_vowel("yogurt")`. M0's sample 0 answered "The bug … is in the method name" and renamed the method, leaving the real bug (the loop bound `i >= 0` with `charAt(i - 1)`) unfixed, so that sample would fail even without the rename.
- **Arguments for keeping the descriptions unchanged (option a):** it's the benchmark's own text (for most of these tasks); no intervention by us; identical for every model; renaming a public method breaks its callers, so it's a genuine repair mistake; the instruction asks for the *corrected method*, not a renamed one.
- **Arguments against:** in these tasks the benchmark's text itself is inconsistent, which pushes models towards renaming; and the effect may differ between M0 and fine-tuned models (signature copying), which could bias the gain.
- **Proposed before deciding:** measure the size of the effect with a diagnostic-only re-score of the saved M0 samples in which renamed methods are renamed back (not a harness rule, never used for reported results). If few renamed samples would pass anyway, option (a) costs almost nothing.
- ✅ **Diagnostic run (user approved, 2026-10-21 ~23:30 CEST):** `analysis/diagnostics/rename_diagnostic.py` on Modal CPU, job `fc-01M5G6H16QJYAE05BV6RT85SAX` → `results/pilot/M0_pilotA10_rename_diagnostic.json`. Diagnostic only; never part of scoring.
  - Of 3,260 M0 samples, **48 renamed the method** (same name spelled differently: `get_closest_vowel` 20, `minSubArraySum` 18, `sortedListSum`/`sortedList` 6, `words_string` 4). **27 returned a different method altogether** (MATCH_PARENS: `match_parens` instead of the buggy helper `check`, 13; FIND_ZERO: the helper `poly` instead of `find_zero`, 11; SORTED_LIST_SUM: `list_sort`, 3). Renaming those back would be meaningless, so they weren't re-run.
  - Renamed back, **13 of the 48 pass**: MIN_SUBARRAY_SUM 8/18, SORTED_LIST_SUM 5/6, GET_CLOSET_VOWEL 0/20, WORDS_STRINGS 0/4. The other 35 fail anyway (20 runtime errors, 14 wrong answers, 1 compile error), i.e. the model renamed *instead of* fixing the bug.
  - **Effect on the score:** pass@1 64.79% → 65.18% (**+0.39 pp**); pass@10 81.94% → 82.55% (+0.61 pp), if every rename were forgiven.
  - **Interpretation:** even in the worst case, where a fine-tuned model never renames and M0 always does, the descriptions shift the comparison by at most ~0.4 pp of pass@1, far below the ±6 pp sampling interval of a 163-task benchmark. The "different method" cases are a model error regardless of the descriptions.
  - **Recommendation:** option (a), keep the benchmark's descriptions unchanged; report this diagnostic in the threats-to-validity chapter.
- ✅ **User decision (2026-10-22): option (a): keep the HumanEval-Java descriptions unchanged.** No change to the data or prompts. Renamed methods and "different method returned" count as failures for every model. The thesis reports the diagnostic (48 renames in 4 tasks; forgiving them would change M0's pass@1 by +0.39 pp) as a threat to validity.


### 54. Why a widely used benchmark can contain defects ✅
- **Asked by the user:** how can a dataset used by many published papers have mistakes?
- **Defects in popular benchmarks are well documented:** EvalPlus (Liu et al., NeurIPS 2023) showed that HumanEval's tests are often too weak, so wrong solutions pass; Defects4J keeps an official list of deprecated bugs; Northcutt et al. (NeurIPS 2021) found label errors in the test sets of ten widely used datasets (incl. ImageNet). In this project: CodeXGLUE's broken reference syntax (#9), HumanEvalFix's defective tasks (#22). Wide use means convenient and comparable, not audited. **[TODO: verify these citations before using them in the thesis.]**
- **Why prior work didn't hit the name mismatch (#53):** HumanEval-Java was made by translating Python HumanEval to Java. Class comments were copied from the Python docstrings (`get_closest_vowel`), the Java methods were written by hand (`get_closet_vowel`, a typo), and the tests call the Java names. Jiang et al. and Li et al. prompted with the buggy method only, without the comment (#40), so the inconsistency never reached their models. It affects us because we add the description to the prompt. It does **not** invalidate their results.
- **Defects that did affect everyone:** `ISCUBE` (buggy file identical to the fix: a free pass for any model returning the code unchanged, inflating all scores equally); `GET_ROW` (swapped package lines; effect depends on the build setup).
- **For the thesis:** report the defects found (Table 3.d) as rigour; optionally report them upstream (GitHub issue on lin-tan/clm, only with the user's approval since it's a public post).

### 55. Professor's requirement: "use a dataset published in a journal" ⚠️ ❓
- **Raised by the user (2026-10-21):** their professor asks for datasets that have been published in a journal. Checked the venue of each dataset:

| Dataset (role) | Venue of the dataset paper | Use in journal-published research |
|---|---|---|
| Megadiff (training) | **arXiv technical report** (Monperrus et al., 2021, arXiv 2108.04631), not peer-reviewed | **RepairLLaMA** (Silva, Fang, Monperrus), **IEEE TSE 2025**, DOI 10.1109/TSE.2025.3581062: fine-tunes on Megadiff, single-function pairs, deduplicated, total length < 1,024 tokens (30k–50k pairs) |
| HumanEval-Java (test) | **ICSE 2023** (Jiang et al., DOI 10.1109/ICSE48619.2023.00125), peer-reviewed conference | The same **RepairLLaMA TSE 2025** evaluates on HumanEval-Java (**162** single-function bugs, the same clean set as ours, #38) |
| HumanEvalFix-Java (test) | **ICLR 2024** (OctoPack), peer-reviewed conference | No journal use found in this check |
| CodeXGLUE refinement (dropped, #39) | NeurIPS 2021 Datasets & Benchmarks; built from **Tufano et al., ACM TOSEM 2019** (journal) | — |

- **Two readings of the requirement:** (strict) the dataset itself must come from a journal paper, which only CodeXGLUE/Tufano meets; (practical) the dataset must be established, peer-reviewed and used in journal research, which our design meets via the RepairLLaMA TSE 2025 precedent (Megadiff training + HumanEval-Java evaluation, same preprocessing). In SE, ICSE is a CORE A* venue.
- **Suggested to the user:** ask the professor which reading applies, presenting the table and the TSE precedent; offered to draft a factual email for the user to send. Fallbacks if strict: (a) keep Megadiff + HumanEval-Java citing TSE 2025, HumanEvalFix-Java as secondary; (b) return to Tufano's journal dataset (reopens #32–#36). No change until the professor answers.
- #53 decided: descriptions unchanged (option a).

### 56. Email to the professor drafted (dataset requirement) ✅ draft
- 2026-10-22: drafted at the user's request; the user sends it. Saved outside the repo (`thesis/emails/2026-10-22_professor_dataset_question.md`).
- Content: why CodeXGLUE was dropped (abstracted code, no tests, naive copy 0.887 CodeBLEU, Java-only vs six languages); the proposed datasets with their venues; the RepairLLaMA IEEE TSE 2025 precedent; the question whether "published in a journal" means (a) introduced in a journal paper or (b) peer-reviewed/established and used in journal research.
- To check before sending: the RepairLLaMA DOI on IEEE Xplore.

### 57. Candidate dataset: Code4Bench (journal-published) ❓
- **Raised by the user (2026-10-22)**, after emailing the professor about #55 (the user will report the reply).
- **Facts checked:** Code4Bench (Majd et al., *Journal of Computer Languages*, vol. 53, pp. 38–52, 2019 **[TODO: verify year and DOI on ScienceDirect]**); Zenodo 10.5281/zenodo.2582968, CC BY 4.0, 636 MB database dump. Codeforces submissions: ~3.4 M programs, 28 languages, **~205k Java** (Java 6/7/8). Tables include `testcases` (input / expected output per problem, with an `isValid` flag for incomplete tests) and `Realfaultslocations` (faulty submission → accepted submission, with localised faults).
- **Strengths:** journal-published (meets the strict reading of #55); executable tests (pass@k possible); real human bugs; open licence; pairs and tests in one dataset.
- **Risks:** (1) **contamination**: Codeforces solutions are widely published online, so DeepSeek-Coder likely saw many in pre-training; (2) competitive-programming stdin/stdout programs, not methods in software projects (Defects4C calls such bugs "simplified"); (3) a wrong→accepted pair may be a rewrite, not a small fix; (4) problems with multiple valid outputs (special checkers) and truncated tests break exact output comparison; (5) no use in LLM APR research found, so no published reference number; (6) ~2–3 days of loader + harness work.
- **Assessment:** don't switch blindly. If the professor insists on the strict reading, the most useful role is an **additional journal-published, test-based Java benchmark** next to HumanEval-Java. Using it for training would turn the study into competitive programming.
- **Proposed:** a CPU-only feasibility check like #38 (Java pair count and diff sizes, test completeness, special-checker share, problem dates vs DeepSeek-Coder's training cut-off), ~half a day. Awaiting the user's go-ahead.

### 58. Code4Bench feasibility check ✅
- **User approved** the check proposed in #57 (2026-10-22).
- **Where:** on a Modal CPU container, not the laptop (only ~9.6 GB free disk; memory pressure earlier). `scripts/modal_app.py`: the CPU `score` job gets `unar` and a new volume `thesis-raw` for downloaded third-party archives. (A 200 GB scratch-disk request was rejected by Modal, whose minimum is 512 GiB; the default disk is used.)
- **Download:** `code4bench.rar` (636 MB, Zenodo record 2582968), verified against the published MD5 `3ae77dfabec6e7a97ca7608c1aa41c04`, extracted on the volume.
- **To measure:** Java faulty→accepted pairs and their diff sizes; test-case completeness (`isValid`); problems needing special checkers (multiple valid outputs); problem dates vs DeepSeek-Coder's training cut-off (contamination).
- ✅ **Download verified:** MD5 `3ae77dfabec6e7a97ca7608c1aa41c04` matches Zenodo. Extracted: 6.4 GB of MySQL dump files (`source` 5.9 GB, `realfaultslocations` 775 MB, `testcases` 72 MB, `problems` 16 MB, plus users/locations/languages/verdicts).
- **Schema findings:**
  - `testcases.inputdata` / `expectedresult` are `varchar(600)`: long Codeforces tests are stored truncated; `isValid` is `notValidated` / `fail` / `pass`.
  - `realfaultslocations`: ~9.1 M faulty→accepted pairs (all languages; C/C++ also in a separate table), with change/insert/delete counts and line locations.
  - `problems`: 2,990 problems with contest number and the HTML statement; `source`: submission, code, author, verdict, language, `sent` timestamp, duplicate flag.
  - 41 languages (Java 8, Java 7, Java 6, Java 8 ZIP among them); verdict 2 = "Wrong answer on test".
- 🔄 **Analysis running** (`analysis/feasibility/code4bench_feasibility.py`). First attempt (job `fc-01M5G9XQ8SV5TMJGW86ZR2QNYD`) failed at once, "file not found": it ran on a warm container from the previous deployment, before the new script was deployed. Re-started as job `fc-01M5G9Z0HJMKFN6YV7772NZ19C` (~00:45 CEST) after confirming the file is in the container.
- ✅ **Results** (`results/code4bench_stats.json`; Java code also stored in `java.sqlite` on the `thesis-raw` volume for later use):
  - **Problems:** 2,990; **610 (20%)** have statements with multiple-answer or error-tolerance wording (regex heuristic), so they need a special checker rather than exact output comparison.
  - **Test cases:** 175,373 in total: pass 91,826 / fail 80,546 / notValidated 3,001. **81,151 (46%) are truncated** (600-character cap). Only **623 problems** have *all* their tests validated and untruncated.
  - **Java submissions:** 205,113 (Java 8 154,087; Java 7 27,931; Java 6 22,988; Java 8 ZIP 107), submitted **2010–2017** (2017: 97,333; 2016: 51,636).
  - **Java fault pairs:** 106,690 of 9,123,245 overall; all pair a user's own faulty and accepted submissions to the same problem; 105,132 unique. Faulty verdicts: wrong answer 71,156, time limit 15,162, runtime error 13,046, compilation error 5,139.
  - ⚠️ **Change size: median 28 changed lines** (p75 68, p95 284). Only 22,568 (21%) change ≤ 6 lines (Megadiff: median 2, 81% ≤ 6). Most pairs are rewrites, not small fixes.
  - **Strict candidate set** (same author and problem, faulty verdict "wrong answer", ≤ 6 changed lines, no multiple-answer/tolerance wording, all tests validated and untruncated): **7,052 pairs over 460 problems** (median 8 pairs per problem; contest ids 1–839).
- **Assessment:**
  - **As training data: not suitable.** Pairs are mostly rewrites; restricting to small fixes leaves 7k pairs over 460 problems, and the test sets would have to come from the same problems.
  - **As an additional, journal-published, test-based evaluation set: feasible.** E.g. one wrong-answer bug per problem → up to ~460 Java bugs with complete stored tests (comparable to HumanEvalFix-Java + HumanEval-Java combined).
  - ⚠️ **Contamination: high risk.** All submissions date from 2010–2017, years before DeepSeek-Coder's training data was collected, and Codeforces solutions are widely mirrored on GitHub. Results would need a contamination probe and a clear caveat.
  - ⚠️ **Weaker tests:** only the tests shown on Codeforces are stored (the full hidden test sets aren't), so a fix that passes them can still be wrong.
  - Not yet measured: token length of whole programs (with the problem statement, prompts may be long), and the effort of a stdin/stdout harness (~1–2 days).
- ❓ **Decision pending** (user, possibly after the professor's reply): add Code4Bench as a third evaluation benchmark, or not.
 It streams the dump without a database server; parsers unit-tested on sample rows first. Candidate rule: same author and problem, faulty verdict "Wrong answer on test", ≤ 6 changed lines, statement without multiple-answer/tolerance wording, all tests validated and untruncated.

### 59. Could the experiments run on the user's Mac? No ✅
- **Asked by the user** (2026-10-22): how long would everything take on the local Mac instead of a cloud GPU?
- **Machine:** Apple M1, 8 GB unified memory, 8 CPU cores, 8-core GPU.
- **Answer: not slow but impossible**, for three reasons:
  1. The 16-bit model's weights alone are 13.4 GB, more than the Mac's 8 GB of memory: M0 and M7–M9 can't even be loaded.
  2. NF4 QLoRA and LLM.int8() (M1–M6) come from `bitsandbytes`, which needs CUDA (NVIDIA); Apple Silicon can't run them.
  3. RQ2/RQ3 measure peak VRAM, speed and NVML energy on a 24 GB NVIDIA GPU; a Mac has unified memory and no CUDA memory or NVML energy counters, so its numbers wouldn't answer the research questions.
- Running a GGUF 4-bit model through llama.cpp would be a different quantization method (not the one studied), inference only.
- **The Mac's role:** data preparation, harness checks on reference code, analysis, writing. A rented NVIDIA GPU is required for training and evaluation.

### 60. LinkedIn posts updated: posts 5 and 6 drafted ✅
- 2026-10-22, at the user's request. Posts 1–4 re-checked against the log: still accurate, no changes needed.
- **Post 5, "My model scored 44%. The bug was in my grader."** (#50–#53): M0 on HumanEvalFix-Java 44.4% → 53.1% vs the published 52.2 after fixing two grader bugs (461 duplicate `Main` classes; ~330 misplaced imports); the acceptance rule committed before re-scoring; the 100% / 0% self-check. Labelled as a pilot harness check, not a thesis result.
- **Post 6, "The dry run"** (#38, #46): peak memory at rank 32 of 7.7 / 10.6 / 15.1 GB (4/8/16-bit); ~7.6 / 9.3 / 6.8 h per full training run; the out-of-memory error with 20 samples at once and the 2 × 10 fix; the cancelled job; batch 8 × 2 not faster; estimate 110–150 → 170–200 GPU-hours (~40% more); dry run ≈ $3.
- Two errors caught in my own drafts before saving: post 6 first said "~100 GPU-hours planned" and "2×" (the log says 110–150 and ~40%), and its memory chart used 4-bit's rank-8 value (7.3) under a "rank 32" label (correct: 7.66). Both fixed.
- GIFs generated with the same brand theme (`_tools/make_gifs.py`, `post5()` / `post6()`); posts live outside this repo (`linkedin-posts/`).

### 61. Supervisor approves the dataset design ✅
- **2026-10-22:** the supervisor replied to the email of #56 that IEEE TSE is a very good journal in this domain and, since the RepairLLaMA TSE 2025 study uses this setup, to go ahead. The user confirmed: "we are good with Megadiff".
- **Decided:** training on **Megadiff** (filtered, #39); evaluation on **HumanEval-Java** and **HumanEvalFix-Java** (#37–#40, #53). The journal requirement (#55) is satisfied under the "used in journal-published research" reading, with RepairLLaMA (IEEE TSE 2025) as the precedent to cite.
- **Code4Bench (#57–#58): not pursued.** It's no longer needed for the journal requirement, and its contamination risk and mostly rewrite-sized pairs argued against it anyway. The feasibility results stay in the log; the downloaded archive, the 6.4 GB extracted dump and `java.sqlite` were **deleted** from the `thesis-raw` Modal volume on 2026-10-22 (the user ran `modal volume rm thesis-raw code4bench -r`). The summary files (`code4bench_stats.json`, feasibility log, schema, inspection listing) are kept on `thesis-results`; the script can rebuild everything from Zenodo.
- **For the thesis:** cite RepairLLaMA (Silva, Fang, Monperrus, IEEE TSE 2025, DOI 10.1109/TSE.2025.3581062 **[TODO: verify on IEEE Xplore]**) as the precedent for both datasets.

### 62. Platform: leaning to RunPod RTX 4090, final after the AWS check ❓
- **Context (2026-10-22):** the university provides no compute funding (the user asked). Options ranked by cost to the user: AWS A10G $0 (appeal pending); Vultr A40 capped at 24 GiB ~$0–20 from its credit (limit ticket pending); **RunPod RTX 4090 ~$80–100** (estimated ~90–110 h at ~$0.90/h, assuming ~2× A10 speed; unverified); Modal A10 ~$170–190.
- **User's leaning: RunPod RTX 4090 (24 GB)**, decided after tomorrow's AWS check (2026-10-23, 10:13). If AWS approves, all official runs go on the A10G instead.
- **Update (2026-10-22): the Vultr option is closed.** The provider declined the monthly-limit increase because the account is new, and will only review again after 30 days, which is when its credit expires. Remaining: AWS A10G (pending) → RunPod RTX 4090 (leaning) → Modal A10.
- **Consequences if RunPod is chosen:**
  - All official runs on one card model (RTX 4090); the first ~30 min on the card is a short dry run to confirm speed, memory and whether NVML's energy counter works on a GeForce card (the profiler falls back to power sampling otherwise).
  - The hardware subsection (#48) is rewritten around a **consumer** 24 GB card, which fits RQ2's "developer workstation" framing directly; threats: no ECC memory, community-cloud availability of one card model for about a week.
  - The user creates the RunPod account and adds payment; the pod is set up with `scripts/setup_gpu_vm.sh` and `requirements.lock.txt`; long jobs run inside `tmux` so a closed terminal can't stop them.

### 63. Using the remaining Modal credit while the platform is open: checkpoint/resume, Phase 0 (Li et al.), end-to-end check ✅
- **User (2026-10-22):** use the Modal credit (~$22) in the meantime; approved three card-independent tasks. Speed, memory and energy from these runs are **not official**.
- **#1 Checkpoint and resume (`src/trainer.py`) ✅ (CPU-tested):**
  - Full runs save a checkpoint every `--save_steps` (default 200) optimizer steps; `save_total_limit=1`. On restart, the latest *complete* checkpoint (one with `trainer_state.json`) is resumed: adapter, optimizer, scheduler, RNG and data position. `--no_resume` ignores checkpoints.
  - A resumed run is flagged (`resumed_from` column): its timing and energy cover only the resumed part, so it isn't used for official RQ3 values.
  - **Bug found by the test:** killing the run while checkpoint-4 was being written left an incomplete folder, and the first version tried to resume from it ("Can't find a valid checkpoint"). Fixed by requiring `trainer_state.json` (written last). Re-test, both cases: killed mid-save → resumed from checkpoint-2; killed right after a complete save → resumed from checkpoint-4; both finished all 16 steps with `resumed_from` recorded.
- **#2 Phase 0: reproduce Li et al. (ASE 2024) on HumanEval-Java** (open decision 4, scope (a) of #28): validates our HumanEval-Java harness against a published number, as #50 did for HumanEvalFix-Java.
  - **Their protocol** (read from `zjulgc/llmpeft4apr`): DeepSeek-Coder-6.7B-**Base**, fp16, their LoRA adapter (HF `survoltli/llmpeft4apr`, `deepseek_coder_6.7b/LoRA`); prompt template "@@ Instruction … @@ Response" with "Write a solution to the following coding problem: …" and buggy lines marked `// buggy lines start/end` (their `benchmarks/humaneval.json`, 163 tasks); **beam search, 10 beams, 10 returned**, `max_new_tokens` = prompt length + 256, prompt truncated at 1,024 tokens; each output cut at its last `}`. Validation: the patch replaces the task's "function range" lines in the buggy file, then the JUnit tests run (Maven, 10 s). **pass@k = a plausible patch among the top k beams**, over all 163 tasks (ISCUBE included).
  - **Published target (their released result file):** **pass@1 = 70/163 = 42.94%**, **pass@10 = 109/163 = 66.87%**.
  - **Our reproduction:** their generation protocol exactly (prompt, fp16, beams, truncation, post-processing); scoring with **our** harness (same splice semantics; JUnitCore with JDK 8 instead of Maven; our import hoisting, #50), on Modal's A10.
  - **Acceptance rule, fixed before running:** both pass@1 and pass@10 within **±6 pp** of the published values → our HumanEval-Java harness is validated. Beam search is deterministic in principle, but fp16 numerics and library versions (theirs: torch 2.0.1, transformers 4.35.2, peft 0.6.2; ours: #49 lock file) can change beams, so exact equality isn't expected. Outside the band, in either direction → investigate (same checks as #52); no change to fit the number.
  - **Scoring-path check (reference fixes as fake outputs, their function ranges, Modal CPU):** 160/163 pass; the 3 that fail (DECODE_CYCLIC, ISCUBE, SORT_ARRAY_BINARY) are exactly the tasks whose "function range" in their `humaneval.json` differs from the benchmark's own `humaneval-java-sf.json` (e.g. DECODE_CYCLIC lines 8–26 vs 6–31), so our reference method doesn't fit their range. Model outputs are spliced into *their* ranges, as in their scoring. (A first attempt to run this check on the Mac was cut off by a 15-minute time limit: 1,630 Java runs are too slow locally.)
  - ✅ Generation done (Modal job `fc-01M5HV02DZJEEFYPA6YZ6228EX`; landed on an A10 before the "any" option existed): 163 tasks × 10 beams, no empty outputs. **Our top beam is identical to their released top beam in 146 of 163 tasks**, so the generation protocol is reproduced faithfully (7 tasks have all 10 beams identical; fp16 and library versions shift lower-ranked beams).
  - **Result vs the pre-registered rule:** pass@1 **79/163 = 48.47%** vs 42.94% (**+5.5 pp, inside ±6**); pass@10 **121/163 = 74.23%** vs 66.87% (**+7.4 pp, outside, too high**). By #52's rule, too high gets the same investigation as too low.
  - **Investigation, using their released per-task, per-beam validation results:**
    - Tasks we pass at pass@10 and they don't: 13. In **10 of them all 10 of their candidates were "uncompilable"** (DECODE_SHIFT, EVEN_ODD_PALINDROME, GET_ROW, INTERSECTION, IS_MULTIPLY_PRIME, LARGEST_PRIME_FACTOR, MAKE_PALINDROME, MATCH_PARENS, SKJKASDKD, SORT_ARRAY_BINARY); 3 were "wrong" ×10 (CAR_RACE_COLLISION, CHOOSE_NUM, X_OR_Y). They pass one task we don't: ISCUBE (buggy file equals the fix).
    - **Their own released patches, scored by our grader** (job on Modal CPU): pass@1 75/163 (46.0%), pass@10 118/163 (72.4%). On the 10 "all uncompilable" tasks our grader compiles their patches and passes **some but not all** (e.g. GET_ROW 5 passed / 3 failed / 2 compile errors; LARGEST_PRIME_FACTOR 8/2; SKJKASDKD 7/3), and on the 3 "wrong" tasks it fails their patches too. So the difference sits in **their build of those tasks** (every candidate failing to compile points to a setup defect, e.g. GET_ROW's swapped package lines, #38), not in our grader being lenient: our grader still rejects wrong patches on the same tasks, and the buggy programs still score 0% (#50).
    - **On the tasks both graders could compile** (149 tasks: excluding the 13 tasks where all 10 of their candidates were uncompilable, plus ISCUBE): pass@1 69 vs 73 (**+2.7 pp**), pass@10 108 vs 111 (**+2.0 pp**), both well inside ±6.
  - **Conclusion:** the overall pass@10 criterion was missed (+7.4 pp), and that is recorded as such. The investigation attributes the excess to a demonstrable defect in the reference measurement (13 tasks that could not compile at all in their setup), not to our harness; on comparable tasks our results agree within 3 pp. No change to our harness (rule 3 of #52). **Our HumanEval-Java harness is considered validated**, with this caveat reported. Phase 0 scope (a) of #28 is done; retraining their configuration (scope (b)) is not planned.
  - Our numbers come from our harness (JUnitCore, 3 s per test, import hoisting) versus their Maven run with a 10 s limit per task, a further source of small differences.
  - **Modal wrapper bugs found on the way:** (1) a job couldn't see a file uploaded with `modal volume put` because warm containers don't refresh a volume; jobs now call `results.reload()` at start; (2) after a redeploy, calls can still land on a warm container running the previous code version (as in #58), so a new script or fix may need a retry.
- **#3 End-to-end check** (`scripts/e2e_check.sh`): 4-bit r=8 on 256 training pairs × 2 epochs with checkpoints every 5 steps; killed once a complete checkpoint exists, then resumed on the GPU (4-bit + paged optimizer); adapter saved; generation on all three benchmarks (6 tasks each) with that adapter; Megadiff scoring and unit-test scoring. First attempt (job `fc-01M5HV6GJR2K5X4PCNVV9N12FR`) never started: it required an "NVIDIA A10" and Modal handed out an **A10G six times in a row** (the reverse of #49). For pilot and diagnostic jobs the board doesn't matter, so `run()` now accepts `MODAL_REQUIRE_GPU=any`; official runs must still name one board. Re-started as job `fc-01M5HVW0EDTZM2JAY49ZMFPG7J` (NVIDIA A10).
  - ✅ **Passed every stage** (13:20–13:35 UTC, ~15 min):
    1. Trained 4-bit r=8 on 256 pairs; killed once `checkpoint-5` was complete.
    2. Resumed on the GPU from `checkpoint-5` (4-bit model + paged AdamW state restored) and finished: **32 global steps** (= 256 / 16 × 2 epochs, so no steps lost or repeated), validation loss per epoch [0.0697, 0.0679], adapter saved, `resumed_from = checkpoint-5` recorded. Its timing (1.23 samples/s) covers only the resumed part, as designed, so it isn't comparable with the dry run's 0.81.
    3. Generated with the saved adapter on all three benchmarks (6 tasks each): no outputs hit max_new_tokens; Megadiff scored inline.
    4. Unit tests ran on all 240 samples: HumanEvalFix-Java pass@1 80.8% / pass@10 83.3%, HumanEval-Java 55.8% / 66.7% (6 easy tasks after a tiny training run: a pipeline check, not a result).
  - **The official pipeline now works end to end**, including recovery from an interrupted training run.


### 64. Phase 0 closed; RepairLLaMA check deferred ✅
- **User decision (2026-10-22):** close Phase 0 with the Li et al. reproduction (#63); do an inference-only RepairLLaMA check later, once the official training runs are under way.
- **Rationale:** Phase 0's purpose is met: both harnesses agree with published numbers (HumanEvalFix-Java 53.1 vs 52.2, #50; HumanEval-Java within 3 pp of Li et al. on comparable tasks, #63), and a released adapter was run faithfully (146/163 identical top beams). Further reproductions would compete with ~7–8 days of official GPU time.
- **Not reproduced, with reasons for the thesis:**
  - **Huang et al. (IEEE TSE 2025):** would need retraining a different model family (InCoder/CodeGen, 8-bit QLoRA, ~10–20 GPU-h plus 1–2 days of setup) and adds no new check of our pipeline. Related work.
  - **Wei et al. (FSE 2023):** no released artifact, so only a re-implementation would be possible; inference-only quantization for code generation. Related work.
- **Venue check (asked by the user):** Li et al. ("Exploring Parameter-Efficient Fine-Tuning of Large Language Model on Automated Program Repair", Guochang Li, Chen Zhi, Jialiang Chen, Junxiao Han, Shuiguang Deng) is a **conference** paper, IEEE/ACM ASE 2024 (research track, Sacramento); arXiv 2406.05639 lists no journal reference, and no TOSEM/TSE extension was found (to be confirmed on DBLP/ACM DL before submission). This doesn't affect the supervisor's rule, which concerns datasets: Li et al. is used only to validate the harness (Phase 0), and their APR-INSTRUCTION data isn't used.
- **Deferred: RepairLLaMA (IEEE TSE 2025)** inference check: released LoRA adapters on Hugging Face (`ASSERT-KTH/RepairLLaMA-*`, CodeLlama-7B trained on Megadiff) and processed datasets (`ASSERT-KTH/repairllama-datasets`). It gives a same-data, same-benchmark anchor for the discussion chapter. ~1–2 GPU-h plus ~half a day to match their input representation; run on leftover Modal credit in parallel with the official runs, never blocking them.

### 65. Conference vs journal, and what publishing the thesis requires ✅ (guidance)
- **Asked by the user (2026-10-22).**
- **Difference:** conference papers are short (~10 pages at ICSE/FSE/ASE), have fixed yearly deadlines and one review round; journal papers are long, open for submission at any time and go through several revision rounds. In SE, top conferences (CORE A*) are primary venues, as strong as top journals. A *journal extension* of a conference paper needs substantial new content (often quoted as ≥ ~30%) and must reference the conference version.
- **Checklist for publishing this study:**
  1. One-sentence novelty claim (bit-width × rank for APR with measured memory/speed/energy, #29).
  2. Rigour: validated harnesses (#50, #63) and pre-registered acceptance rules (#52, #63) ✅; significance tests and effect sizes over seeds and bugs ⏳; threats to validity ⏳.
  3. Replication package: public code ✅; Zenodo DOI at submission ⏳; dataset redistribution rules respected (Megadiff row IDs only) ✅.
  4. **Double-blind venues:** the public GitHub repo and LinkedIn posts name the author; use an anonymised artifact link during review and check the venue's policy on publicising work under review (may affect the timing of results posts).
  5. GISMA's rules on publishing thesis content, and the venue's prior-publication policy; agree authorship (supervisor) early.
  6. **AI-use disclosure** required by ACM/IEEE policies (this project uses Claude extensively).
  7. Citation verification (open item; several [TODO: verify] marks in this log).
- **Suggested route:** thesis first (due 2026-11-25), then a ~10-page paper; leaning towards a journal (EMSE or JSS) that rewards a thorough multi-configuration study, or a workshop first for early feedback. Exact deadlines and policies to be checked on the venues' websites (not quoted here).

### 66. Reference list consolidated ✅ (draft; verification pending)
- **Asked by the user (2026-10-22):** which papers to cite. Draft list written outside the repo (`thesis/references.md`), grouped as: (A) datasets, benchmarks and reference numbers (Megadiff, RepairLLaMA TSE 2025, HumanEval-Java ICSE 2023, OctoPack, Codex/HumanEval for pass@k, StarCoder2 report for the 52.2, Li et al. ASE 2024); (B) methods, model and tools (LoRA, QLoRA, LLM.int8(), DeepSeek-Coder, CodeBLEU, software with versions); (C) closest related work from #29 (Vallecillos-Ruiz ICSME 2026, Huang TSE 2025, Weyssow TOSEM 2025, Wei FSE 2023, Macháček ICSME 2025, PAFT, FLAMES, Afrin review); (D) methodological sources (Tufano TOSEM 2019, CodeXGLUE, EvalPlus, Northcutt et al., Arcuri & Briand ICSE 2011 for statistics); (E) not cited as method (Code4Bench, APR-INSTRUCTION, pricing pages).
- Each entry is marked ✅ (venue/identifier checked in this project, with the log entry) or ⚠️ (from memory or a secondary source, to verify on DBLP/ACM DL/IEEE Xplore). arXiv versions are to be replaced by published versions where they exist.
- Note: the "This thesis" row of #29's positioning table still describes the old design (CodeXGLUE + HumanEvalFix in 6 languages); the current design is Megadiff + HumanEvalFix-Java + HumanEval-Java (#37–#61). The table is historical; the thesis version uses the current design.

### 67. References verified; a closer related work found (Lee et al., IST 2026) ⚠️
- **Verification (2026-10-22, user request):** Crossref (DOIs), arXiv API (ids and venue notes), proceedings pages and ScienceDirect; DBLP and Semantic Scholar rate-limited automated lookups. All entries of `thesis/references.md` now confirmed except QLoRA's NeurIPS 2023 proceedings page (secondary source only).
  - DOIs confirmed: RepairLLaMA 10.1109/TSE.2025.3581062; Jiang et al. 10.1109/ICSE48619.2023.00125; **Li et al. ASE 2024 10.1145/3691620.3695066**; Huang et al. 10.1109/TSE.2025.3532759 (extends ASE 2023, 10.1109/ASE56229.2023.00181); Weyssow et al. 10.1145/3714461; Macháček et al. 10.1109/ICSME64153.2025.00042; FLAMES 10.1145/3744916.3773240; Tufano et al. 10.1145/3340544; Arcuri & Briand ICSE 2011 10.1145/1985793.1985795 (journal version: STVR, 10.1002/stvr.1486).
  - Venues confirmed: OctoPack ICLR 2024 (spotlight), LoRA ICLR 2022, LLM.int8() NeurIPS 2022, EvalPlus NeurIPS 2023, CodeXGLUE and Northcutt et al. NeurIPS 2021 Datasets & Benchmarks, Vallecillos-Ruiz et al. accepted at ICSME 2026. Preprints only: Megadiff, Codex/HumanEval, StarCoder2, DeepSeek-Coder, CodeBLEU, PAFT, the Afrin et al. review.
  - **Correction:** Wei et al.'s published title is "Towards Greener Yet Powerful Code Generation via Quantization: An Empirical Study" (ESEC/FSE 2023, DOI 10.1145/3611643.3616302); the arXiv title was used before.
- ⚠️ **New closest related work found while checking:** **Lee, Lee, Ji, Song, Im. "Automated Program Repair using Quantized Language Models and Parameter-Efficient Fine-Tuning." Information and Software Technology 197 (2026) 108181, DOI 10.1016/j.infsof.2026.108181** (journal). From its abstract and introduction: QLoRA (4-bit + LoRA) vs full fine-tuning for APR on CodeGen, InCoder, CodeLlama, StarCoder2 and Qwen2.5-Coder; Defects4J, QuixBugs, HumanEval-Java; plausible patches, inference latency and memory; 24 GB budget on an RTX 4090 (CodeLlama-34B on an A6000). Findings: QLoRA uses 51–71% less memory and yields 5–27% more plausible patches than full fine-tuning; under 24 GB, larger QLoRA models fix more bugs.
  - **What it doesn't do (from the available text):** no controlled bit-width axis (4-bit vs 8-bit vs 16-bit with the same LoRA; it compares QLoRA against *full fine-tuning*, so quantization and PEFT effects are confounded); LoRA rank not varied (its threats section says LoRA hyperparameters weren't searched); no energy; no seeds/variance analysis reported in the abstract.
  - **Consequence for our novelty claim (#29):** still valid but must be stated more precisely: *the first study to isolate the effect of training-time quantization bit-width (4/8/16-bit) under an identical LoRA set-up, crossed with LoRA rank, for program repair, measuring correctness together with training and inference memory, time and energy.* Lee et al. is cited as the closest work and as support for the 24 GB consumer-GPU framing (it also uses an RTX 4090).
  - Also found: **Kusama et al., ESEM 2025** (arXiv 2508.16499): int8 inference with small models on QuixBugs, no fine-tuning.
  - **To do:** read Lee et al.'s full text (needs institutional access) before finalising the positioning; re-run the novelty search before submission.
  - **Preprint check (2026-10-22, user asked why there's no preprint):** none found on arXiv (title and author searches) or via web search (ResearchGate, SSRN). Preprints are optional; this one appears to have been published journal-first. The same group did post a related paper on arXiv (Ji, Lee, Lee, Im, Han, "Impact of Large Language Models of Code on Fault Localization", arXiv 2408.09657). Ways to get the full text: GISMA library / interlibrary loan, or ask the authors (Elsevier allows authors to share their manuscript privately).

### 68. Links added to the reference list ✅
- 2026-10-22, user request: every entry in `thesis/references.md` now has links: the DOI (citable version), arXiv (free full text), and for datasets, models and artifacts their Hugging Face / GitHub / Zenodo pages.
- **Link check (53 links):** 41 return OK directly. The 12 DOI links to ACM, IEEE and Wiley return 403/202 to automated requests (publisher bot-blocking); those DOIs were confirmed via Crossref in #67 and open normally in a browser.
- Still missing (listed in the file): NeurIPS proceedings links for QLoRA and LLM.int8(), the ESEM 2025 DOI for Kusama et al., the ICSME 2026 DOI for Vallecillos-Ruiz et al. (not yet published).

### 69. Reference list prepared as a Word document for the supervisor ✅
- 2026-10-22, user request: `thesis/References_for_confirmation.docx` (outside this repo), A4 landscape, for the user to send to the supervisor.
- **Contents:** thesis title and design in brief; 27 references in four tables (A datasets/benchmarks/reference values, B methods and model, C closest related work with Lee et al. IST 2026 highlighted, D methodological sources), each with its role in the thesis and clickable DOI/arXiv/dataset links; a note on Lee et al. with the proposed contribution statement (#67); four questions for the supervisor (completeness; citing arXiv preprints where no peer-reviewed version exists; Lee et al. as closest work and the contribution statement; journal vs ICSE version of Arcuri & Briand).
- Internal markers (log numbers, verification codes) left out. Name and matriculation number are placeholders for the user to fill in.
- Checks: passes the Office XML schema validation; first page previewed.
- **Update (user request):** question 5 added (Lee et al. has no preprint and the full text isn't accessible: can the university provide access, or should the author be asked for a copy?), and "No preprint available" added to Lee et al.'s row. Rebuilt; validation passes again.

## 2026-10-23

### 70. Supervisor: cite only Q1/Q2 journals or CORE A*/A/B conferences ⚠️ ❓
- **Supervisor's reply** to the reference list (#69): prefer references published in good journals and conferences; most current entries are not peer-reviewed and should be replaced. Two columns to add: *Journal/conference* and *Quartile / CORE ranking*. Accept only **Q1/Q2 journals** or **CORE A\*, A or B conferences**.
- **Rankings checked from primary sources (2026-10-23):**
  - CORE portal, edition **ICORE2026**: ICSE A\*, FSE (was ESEC/FSE) A\*, ASE A\*, NeurIPS A\*, ICLR A\*, ICML A\*, ACL A\*, ICSME A, ESEM A.
  - SCImago **SJR 2025** (Scopus data as of March 2026), Software category: IEEE TSE Q1, ACM TOSEM Q1, Information and Software Technology Q1, STVR Q2.
- **Entries that are not peer-reviewed** (arXiv `journal_ref` empty for all; StarCoder2's PDF still says "under review at TMLR"): Megadiff, Chen et al. (Codex/HumanEval), StarCoder2, DeepSeek-Coder, CodeBLEU (Ren et al.), PAFT, Afrin et al. review.
- **Replacement candidates found and verified:**
  - **HumanEvalFix-Java reference value:** **WaveCoder** (Yu et al., ACL 2024, CORE A\*, DOI 10.18653/v1/2024.acl-long.280), Table 4, reports pass@1 for **Deepseek-instruct-6.7B: Java 57.3** (avg 50.5; bigcode-evaluation-harness). Its decoding for that row isn't marked (the table marks greedy in blue and n = 200 in red; this row is black, i.e. not specified). Our M0 (53.11, #50) is **−4.2 pp** from 57.3, inside the ±6 pp band. ⚠️ The acceptance rule (#52) was fixed against 52.2 (StarCoder2) *before* the re-scoring; that record stays as it is. WaveCoder would be an additional, peer-reviewed reference point, not a re-run of the rule.
  - **pass@k:** introduced by Kulal et al., *SPoC*, NeurIPS 2019 (A\*). The unbiased estimator itself comes from Chen et al. (preprint).
  - **CodeBLEU:** used and described as the benchmark metric in CodeXGLUE (NeurIPS 2021 Datasets & Benchmarks track); Ren et al. is a preprint only.
  - **Review papers:** Zhang et al., *A Systematic Literature Review on Large Language Models for Automated Program Repair*, ACM TOSEM 2026 (DOI 10.1145/3799693, Q1); Hou et al., *Large Language Models for Software Engineering: A Systematic Literature Review*, ACM TOSEM 2024 (DOI 10.1145/3695988, Q1). Either can replace the Afrin et al. preprint.
  - Kusama et al. ESEM 2025 DOI found: 10.1109/ESEM64174.2025.00047.
  - NeurIPS proceedings links: QLoRA (2023); LLM.int8() appears in the NeurIPS 2022 proceedings under the title **"GPT3.int8(): 8-bit Matrix Multiplication for Transformers at Scale"**, so the citation must use that title.
- **No peer-reviewed replacement exists** for the base model (DeepSeek-Coder report) or the training data (Megadiff, already approved by the supervisor via RepairLLaMA TSE 2025, #61).
- ❓ **For the user to decide** before the revised document is built: (1) WaveCoder as the cited reference value, and what happens to the StarCoder2 52.2; (2) whether to ask the supervisor for a small, justified exception list (model, dataset, pass@k estimator) or replace/drop them; (3) drop PAFT and the Afrin review, add Zhang et al. TOSEM 2026; (4) CodeBLEU cited via CodeXGLUE. → decided in #71.

### 71. Decisions on the references; revised list built for the supervisor ✅ (supervisor ⏳)
- **User decision (2026-10-23), accepting the recommendations of #70:**
  1. **WaveCoder (ACL 2024)** is cited as the reference value for M0 on HumanEvalFix-Java (57.3). The StarCoder2 report stays only as a documented exception, because the acceptance rule of #52 was fixed against its 52.2 before the re-scoring. The rule's outcome is unchanged (53.11, validated); the thesis reports both values (M0 is +0.9 pp from 52.2 and −4.2 pp from 57.3).
  2. **Ask the supervisor for four exceptions**, each cited only for a stated role: DeepSeek-Coder report (the model), Megadiff (training data), Chen et al. (unbiased pass@k estimator), StarCoder2 (the pre-registered reference value).
  3. **Dropped:** PAFT, the Afrin et al. review. **Added:** Zhang et al., ACM TOSEM 2026 (LLM-based APR review); Kulal et al., NeurIPS 2019 (origin of pass@k).
  4. **CodeBLEU** is cited via CodeXGLUE (NeurIPS 2021 D&B); Ren et al. is dropped.
  - Also: Arcuri & Briand cited with the ICSE 2011 version (A\*) instead of STVR (Q2); LLM.int8() cited with its NeurIPS proceedings title "GPT3.int8()".
- **Result:** 27 references. Sections A–D (23): 14 CORE A\* conferences, 3 CORE A, 6 Q1 journals (TSE ×2, TOSEM ×3, IST); Section E: 4 requested exceptions. No Q2 or B entries remain.
- **Document** (outside this repo): `thesis/References_for_confirmation_v2.docx`, with the supervisor's six columns (#, Reference, Role in Thesis, Journal/Conference, Quartile/CORE ranking, Links), a "what changed" list, a note on the reference value, and four questions (list complete; accept the exceptions; Lee et al. as closest work + contribution statement; access to Lee et al.'s full text). Passes the Office XML validation; first page previewed. `thesis/references.md` rewritten to match.
- ⏳ The user sends it to the supervisor (fill in the matriculation number first).

### 72. AWS still hasn't answered; platform decision due ❓
- **2026-10-23 check:** GPU quota still 0; the support case shows no AWS reply since the appeal of 2026-10-20 (~66 h). AWS gives no timeline.
- **Why it can't wait much longer:** the official campaign needs ~170–200 GPU-h (#46), about 7–8 days of continuous GPU time on one card, and the thesis is due 2026-11-25. Each day of waiting comes out of analysis and writing time.
- **Options (#62):** (a) RunPod RTX 4090 now (user's leaning; ~$0.90/h; total roughly $90–180 depending on how much faster the 4090 is than the A10, which the 30-minute card check will measure); (b) wait a few more days for AWS ($0 from credit, but no timeline); (c) Modal A10 (~$170–190; Modal's "A10" type also hands out A10Gs, so every job must pin the board, #49/#63).
- **One-GPU rule:** whichever platform starts the official runs keeps all of them; a later AWS approval would not be used for official runs.
- ❓ Awaiting the user's decision.

### 73. Remaining Modal credit used for two pilots before RunPod 🔄
- **User decision (2026-10-23):** use all remaining Modal credit before moving to RunPod; run **(A)** a full-length pilot of one cell, then **(B)** the RepairLLaMA inference check (#64). The assistant set a **Modal spend limit of $0** in the dashboard at the user's request (workloads stop when the credit runs out instead of charging the card; storage still accrues). Credit left before the pilots: **$20.62** (October's $30 monthly credit; used so far $9.38, $0 charged).
- **Why (A):** it tests the main open risk of #34 (does Megadiff fine-tuning help or hurt the test-based benchmarks relative to M0, or collapse to a floor?) before ~$90–180 of paid GPU time; it shows validation loss after each of the 3 epochs (overfitting); and it is the first full-length (~8 h) run with checkpoints. **Pilot only:** a different GPU model from the official runs, so none of its numbers are thesis results; correctness metrics are board-independent, so they are informative.
- **(A) set-up:** `scripts/pilot_cell.sh M2` (new): M2 = 4-bit NF4, r = 16, seed 42, the full official recipe (3 epochs, 1,875 optimizer steps), then generation on Megadiff (greedy, scored inline), HumanEvalFix-Java and HumanEval-Java (20 samples, T = 0.2); every step skips if its output exists, so a retried container resumes. Outputs in `results/pilot/` (Modal volume). Unit tests afterwards in the CPU `score` job. Data checksums verified against `splits/README.md` before the start.
- 🔄 Started 2026-10-23 ~12:10 CEST, Modal job `fc-01M5M3FV0YTJVNFAVDP7123ZDT` (`MODAL_REQUIRE_GPU=any`). Training speed: ~15.7 s per step → ~8.2 h of training (dry run on an A10: 14.6 s/step for M1). Estimated cost of (A): ~$10 training + ~$5 evaluation; (B) uses what remains.
- **(B) set-up, RepairLLaMA check** (`analysis/phase0/repairllama_reproduce.py`, new). Found while preparing it: RepairLLaMA's repository also releases a **LoRA adapter on deepseek-coder-6.7b-base** trained on Megadiff (IR4 × OR2: buggy function with the buggy lines commented out and a fill-in-the-middle hole; output = the fixed chunk; LoRA r = 8, α = 16, q/v projections, 2 epochs), together with its **HumanEval-Java generations and test results**. That is a closer anchor than their CodeLlama adapter (same model family, same training data as ours), so it is the one checked.
  - **Their protocol** (their framework `elle-elle-aime`, `deepseek_fim.py`): prompts exactly as in their released file, adapter merged into the base model, beam search, 10 returned, max_length 4,096, early stopping; the function is rebuilt by filling the hole. num_beams = 10 is inferred (10 returned sequences need ≥ 10 beams; the value is passed at run time). **Deviation:** their code loads the default dtype (fp32, ~27 GB, doesn't fit 24 GB); we use bf16.
  - **Published target (their released file, their harness):** plausible patch in the top beam **91/163 = 55.83%**, in the top 10 **134/163 = 82.21%**.
  - **Acceptance rule, fixed before running** (same as #63): both within **±6 pp** → our HumanEval-Java harness agrees with a second independent study; outside, in either direction → investigate with the #52 checks; no change to fit the number.
  - **Order:** (1) CPU only: their ground-truth fixed functions through our harness (scoring-path check) and their released generations scored by our harness; (2) GPU, after (A): our re-generation (~1–2 GPU-h), compared with theirs (identical top beams; pass@1/@10).
  - ✅ **Step (1) done** (Modal CPU job `fc-01M5MA1KMGRJWDDY7JTX4W0ANR`, ~13:00 CEST, a few cents):
    - **Scoring-path check:** their ground-truth fixed functions pass our harness in **162/163** tasks. The exception is ISCUBE: RepairLLaMA uses ASSERT-KTH's corrected fork of HumanEval-Java, where ISCUBE has a real bug (missing `Math.abs`) and the method is spelled `iscude`; in the lin-tan/clm version we use, the "buggy" file equals the fix (#38) and the method is `iscube`, so their function doesn't compile against our tests. ISCUBE is already excluded from our clean set (E3), so this changes nothing.
    - **Their 1,630 released patches scored by our harness:** pass@1 **91/163**, pass@10 **134/163**, **identical to their own harness at the task level** (both 91 / 134). At the patch level, ours passes 626 patches and theirs 622 (4 more passes with ours, none of them changing a task's outcome).
    - → Our HumanEval-Java grader reproduces a second, independent study's published numbers exactly, with no adjustment. Step (2), our own re-generation, follows after (A).
  - 🔄 **(A) progress, 2026-10-23 16:50 CEST:** the first container (an **A10G**, started 12:04) was lost after ~1 h 14 min at step 282 (a Modal infrastructure event; our job didn't fail). Modal restarted it at 13:19 on an **A10**, and the trainer **resumed from `checkpoint-200`** as designed: the first real-world test of the resume path on a long run. Cost of the interruption: ~80 steps recomputed (~20 min). At 16:50: step 1,038/1,875, ~15 s/step → training ends ~20:20, then generation. The pilot's two parts ran on different boards (A10G, then A10), which is acceptable for a pilot (correctness only) but is exactly what official runs must never do (`gpu_name` and `platform_log.csv` record it). Modal usage so far this month: $15.19 of the $30 credit.
  - ⚠️ **Lesson for the official runs:** a container can be lost mid-run without warning. Resume from checkpoints works, but a resumed run's timing and energy cover only the resumed part (`resumed_from`, #63), so an official run that gets interrupted needs its RQ3 timing either re-measured or reported per segment. The same can happen on RunPod (host maintenance, community-cloud hosts).

### 74. Posting about the research before submitting it ✅ (guidance)
- **Asked by the user (2026-10-23):** is it OK to post about the research (LinkedIn, public repo) when it may later go to a conference or journal?
- **Answer:** generally yes. Social-media posts and a public code repository are not "prior publication"; major SE venues (ACM, IEEE, Springer, Elsevier) also allow arXiv preprints. The constraints are about **double-blind review**, not about posting itself (extends #65, point 4):
  1. **Before submission:** posting process, lessons and even results is fine. An arXiv preprint before submitting also timestamps the work.
  2. **While under double-blind review** (ICSE, FSE, ASE and several journals use it): don't actively promote the paper (no new posts that clearly identify the submitted paper); submit with an anonymised artifact link (e.g. anonymous.4open.science) instead of the named GitHub repo; don't cite the public repo or LinkedIn posts in the paper as yours. Exact rules differ per venue and year: read the call for papers before submitting.
  3. **Results posts:** agree with the supervisor first (likely co-author); label pilot numbers as pilots (posts 5–6 already do).
  4. Never post private details (supervisor's name or emails, account or case IDs, costs of other projects), consistent with the public-log rule.
  5. GISMA's rules on publishing thesis content apply as well (to check).
  - ✅ **(A) training + generation finished** (2026-10-24 00:10 CEST; exit 0; Modal usage this month now $23.75 of $30, (A) cost ~$14.4). Pilot numbers, not thesis results (different GPU; resumed run):
    - **Training:** 1,875 steps, 24,562 s excluding validation (the timing covers only the resumed part, `resumed_from = checkpoint-200`); peak VRAM 7.61 GiB allocated; final train loss 0.057.
    - ⚠️ **Validation loss rises every epoch: 0.0835 → 0.0872 → 0.1045.** The adapter overfits after epoch 1, so the plan's 3-epoch adapter may be worse than the epoch-1 one. ❓ To discuss before the official runs (no epoch change proposed): e.g. keep 3 epochs but also save and evaluate the lowest-validation-loss checkpoint, with the selection rule fixed in advance.
    - **Megadiff test (greedy, n = 1,000):** EM **8.8%** (M0 pilot 3.1%), CodeBLEU **0.860** (M0 0.741; naive copy 0.876), syntax validity **99.5%** (M0 87.1%; ceiling 99.8%).
    - **Generation:** HumanEvalFix-Java 0 outputs hit max_new_tokens; ⚠️ **HumanEval-Java 94 of 3,260** samples hit the 512-token limit (M0: 6), so the adapter sometimes doesn't stop; effect on pass@k to be checked when scored.
    - 🔄 Unit tests: CPU `score` job `fc-01M5NEB8AKMRNDD4BHKEZXT263`; its first container was **preempted** by Modal (KeyboardInterrupt in the log; "Container terminated due to preemption"); Modal restarts it with the same input.

### 75. Commit history rewritten: AI co-author trailers removed ✅
- **User decision (2026-10-23/24):** commits must not carry an AI co-author trailer, because it suggests the assistant did all the work. From now on commit messages carry no attribution lines (also set in the local Claude Code settings). AI assistance is disclosed in the thesis and any paper, as ACM/IEEE policies require (#65), not in commit metadata.
- **Done (2026-10-24 ~00:50 CEST), with the user's explicit approval:**
  - Full backup first: a git bundle of the old history (verified complete), kept outside the repo.
  - Commit messages rewritten with `git filter-branch --msg-filter`, removing only the trailer line. Checks before pushing: **0 trailers left; 91 commits kept; file contents byte-identical** to the previous tip (`git diff` empty); author fields unchanged.
  - Pushed with `--force-with-lease` (only if GitHub still had the expected tip). GitHub API afterwards: 0 commits with a co-author trailer.
- **Consequence:** every commit ID changed. Old→new mapping kept outside the repo; the one ID cited in this log (#50, harness fixes) was updated to the new `79adefd`. IDs quoted in earlier chat messages no longer exist on GitHub.
  - ✅ **(A) unit tests scored** (CPU job `fc-01M5NEB8…`, restarted once after a Modal preemption; exit 0). Pilot, one run, 4-bit r16, not a thesis result:

| Benchmark | M0 pilot pass@1 / pass@10 | **M2 pilot pass@1 / pass@10** | compile errors (of 3,2xx samples) M0 → M2 |
|---|---|---|---|
| HumanEvalFix-Java (164) | 53.11 / 72.01 | **57.47 / 63.10** | 47 → 4 |
| HumanEval-Java (163; clean 162) | 64.79 / 81.94 | **55.34 / 63.73** (clean 55.06 / 63.51) | 291 → 287 |

    - ⚠️ **Sample diversity collapsed.** Distinct outputs among the 20 samples per bug (T = 0.2): HumanEvalFix-Java M0 12.1 → **M2 1.6** (109/164 bugs: all 20 identical); HumanEval-Java M0 17.7 → **M2 2.1** (75/163 all identical). So for the fine-tuned model pass@10 ≈ pass@1, and the pass@10 drop mostly reflects this, not a loss of repair ability. Fine-tuning sharpens the output distribution (consistent with the very low, rising validation loss); at T = 0.2 the samples are nearly greedy.
    - **HumanEval-Java pass@1 −9.4 pp:** more wrong-logic answers (`failed` 815 → 1,079); compile errors unchanged. M2 copies the problem-description comment into its answer in **3,147/3,260** samples (M0: 0): the training format is "return the corrected method" and the description is part of the input (format caveat of #40). Mostly harmless (a comment above the method), but 27 samples end inside the comment (compile error). 94 samples hit the 512-token limit, in 5 tasks.
    - **HumanEvalFix-Java pass@1 +4.4 pp**, and the adapter fixed the output format (compile errors 47 → 4).
    - Per task (≥ 50 pp change in pass rate): HumanEval-Java 35 tasks worse / 15 better; HumanEvalFix-Java 18 worse / 24 better.
    - ❓ **For discussion before the official runs (nothing decided):** (1) checkpoint selection (validation loss rises after epoch 1); (2) whether pass@10 at T = 0.2 still measures anything for fine-tuned models, e.g. adding a higher-temperature sampling run for pass@10 (Chen et al. found T ≈ 0.2 best for pass@1 and T ≈ 0.8 for large k), or keeping T = 0.2 and reporting the collapse as a finding; (3) the description comment in HumanEval-Java prompts vs the training format.
  - ⚠️ **(B) step 2, first attempt invalid** (GPU job `fc-01M5NF3M…`; scoring job `fc-01M5NFBY…`): our regenerated patches scored pass@1 = pass@10 = 1/163 with 1,558/1,630 compile errors and **0** top beams identical to theirs. Inspection: the fills were empty or degenerate (e.g. `\x08` control characters). Not a result; a set-up error.
    - **Cause found: the BOS token.** In our pinned `transformers` 5.20.2 the DeepSeek-Coder tokenizer **no longer adds BOS** to plain text (its `tokenizer_config.json` says `add_bos_token: true`; older versions, as used by RepairLLaMA, honoured it). The reproduction script tokenized the FIM prompt as plain text, so the model saw no BOS.
    - ✅ **Our own pipeline is not affected:** training and evaluation prompts are rendered with the chat template, which inserts the BOS itself; checked: every prompt starts with exactly one BOS (id 32013).
    - The Li et al. reproduction (#63) also tokenized plain text without BOS, yet matched their top beam in 146/163 tasks, so that check stands; the missing BOS is noted as an unintended deviation there.
    - **Fix:** the script now prepends BOS explicitly and asserts exactly one. Re-run (generation + scoring in one job) into `results/phase0_repairllama_bos/`: job `fc-01M5NFZ3FYME3HQR61T6XSSKYS`. The acceptance rule is unchanged.
  - ✅ **(B) step 2, re-run with BOS: reproduced exactly** (job `fc-01M5NFZ3FYME3HQR61T6XSSKYS`, A10, bf16): our regenerated patches, scored by our harness: pass@1 **91/163 (55.83%)**, pass@10 **134/163 (82.21%)**, identical to their published 91 / 134 (difference 0.0 pp; rule ±6 pp → **passed**). Our top beam equals theirs in **154/163** tasks, all 10 beams in 53 (bf16 vs their fp32 and library versions shift some lower beams). Per task, the top-beam outcome differs in 4 tasks and the pass@10 outcome in 2, and these cancel out in the totals.
    - **Phase 0 status:** our HumanEval-Java harness now reproduces two independent studies: Li et al. ASE 2024 (within 3 pp on comparable tasks, #63) and RepairLLaMA IEEE TSE 2025 (exact). RepairLLaMA's adapter is the same model family (DeepSeek-Coder-6.7B) trained on the same data source (Megadiff), so its 55.8% pass@1 (beam search, FIM representation, base model) is a published reference point for the discussion chapter. It isn't directly comparable to our numbers: different prompt (FIM with the buggy lines marked vs our instruction prompt with a description), Base vs Instruct, beam vs sampling, LoRA on q/v only.
    - Modal usage this month: $24.79 of the $30 credit (~$5.2 left). (A) ≈ $14.4; (B) ≈ $1.4 including the invalid first attempt.

### 76. Discussion: why the M2 pilot overfits after epoch 1; which checkpoint to evaluate ❓
- **Training curve of the M2 pilot** (from `trainer_state.json`): mean train loss per epoch **0.084 → 0.063 → 0.035**; validation loss after each epoch **0.0835 → 0.0872 → 0.1045**. After epoch 1 train and validation loss are equal (healthy); from then on train loss halves while validation loss rises, the signature of memorisation.
- **Why (explanation given to the user):**
  1. **Most of each answer is a copy.** In the training targets a median **91%** of lines are unchanged from the buggy input (first 2,000 pairs). Those tokens are learned almost at once; the loss is driven by the few edited tokens, so a small change in the average (0.08 → 0.10) hides a large change on the edits.
  2. **The edits of unseen bugs are hard to predict**; after epoch 1 the adapter can reduce training loss mainly by memorising the specific edits of the 10,000 training pairs it sees a 2nd and 3rd time.
  3. **Enough capacity to memorise:** ~40M trainable LoRA parameters (r = 16, all linear layers) vs 10,000 examples.
  4. **Label noise:** about 1 in 4 Megadiff changes aren't bug fixes (#38); they can't be learned from the input, only memorised.
  5. **Little regularisation:** LR 2e-4 (QLoRA default; peak around the end of epoch 1, cosine decay after), weight decay 0, LoRA dropout 0.05. The hyperparameters are fixed by design (plan §5), not tuned for Megadiff.
  6. **Over-confidence:** memorisation pushes probabilities to extremes; wrong-but-confident predictions on validation pairs are penalised heavily, so validation loss can rise even if the top answer doesn't get worse. Consistent with the collapse to 1–2 distinct samples (#73).
- **Hypothesis for RQ1 (not tested):** memorisation may differ by rank (more capacity) and bit-width (quantisation noise as a regulariser), so the overfitting is part of what the matrix measures, not only a nuisance.
- **User asked: "so is the dataset the problem?"** Assistant's answer: only partly. The copy-heavy targets and the ~25% non-fix changes are properties of Megadiff, but small edits are inherent to every APR dataset (CodeXGLUE was the same, #9c), and RepairLLaMA trained on Megadiff successfully (55.8% pass@1 on HumanEval-Java, reproduced in #73). The overfitting comes from the **recipe relative to the data**: 10,000 pairs (our subsample of the 20,106 that fit 768 tokens) × 3 epochs × LR 2e-4 × an all-linear r = 16 adapter (~40M parameters). RepairLLaMA's DeepSeek adapter used **64,643** training pairs (~6.5× ours; their dataset card, consistent with 8,082 steps × batch 16 / 2 epochs in their released trainer state), 2 epochs and r = 8 on q/v only (~4.2M parameters: 32 layers × 2 projections × 2 × 4,096 × 8). The pilot also showed real gains (Megadiff EM 3.1% → 8.8%; HumanEvalFix-Java pass@1 +4.4 pp), so the data does teach repair. No dataset change recommended (supervisor-approved, #61). Options that act on the cause without cutting the plan: checkpoint selection (B), or a larger training set (all 20,106 pairs would mean ~2× training time and a re-split, a design change for the user to weigh).
- ❓ Checkpoint-selection decision (options A final / B best validation loss / C every epoch; assistant recommends B + epoch-3 check on M2/M5/M8, optionally an epoch-1 vs epoch-3 test on Modal's November credit) still open.

### 77. Discussion: final checkpoint + more training data (user's preference) ❓
- **User's view (2026-10-24):** adding more training data sounds good; choosing a checkpoint per model by validation loss (B) looks inconsistent; evaluating every epoch (C) is too expensive.
- **Assistant's assessment (before any decision):**
  - **On B:** the rule would be identical for every model, but the user's concern is valid in substance: models evaluated after different amounts of training mix the bit-width/rank effect with a training-length effect, and RQ3's training cost becomes ambiguous. **A (final checkpoint) is defensible** if stated in advance, with the rising validation loss reported as a threat to validity.
  - **On more data:** the cleanest version keeps the validation and test splits unchanged (so the pilot and all Megadiff test numbers stay comparable) and adds every remaining pair whose file path isn't in validation or test: roughly **18,000** training pairs instead of 10,000 (exact count from the loader). No change to the token cap or prompts.
  - **Costs and risks:** ~1.8× training tokens → training ~120 → **~215 GPU-h**, total campaign **~250–280 GPU-h** (A10-speed estimate); money and schedule (deadline 2026-11-25) need checking against the RunPod speed test. **Not guaranteed to stop overfitting:** RepairLLaMA used 64,643 pairs with a ~10× smaller adapter; with ~18k pairs and 3 epochs the curve may only bend later.
  - Changes needed: `data_loader.py` split rule, new `splits/` indices and checksums, the plan (§4, §8), thesis table D6; inform the supervisor (same dataset, larger training subset).
  - **Proposed check before RunPod:** one pilot of M2 with the larger training set on Modal's November credit (~$23: ~14 h training + evaluation) to see whether validation loss still rises and how pass@k compares with the 10k pilot.
- **Follow-up from the user:** should a different or additional dataset be introduced, since overfitting may remain even with ~18k pairs, and can the research continue if "the model itself is faulty"?
- **Assistant's answer:**
  1. **Overfitting in validation loss doesn't make the model faulty or the results worthless.** The study's outcomes are measured directly on held-out, test-based benchmarks. The overfit M2 pilot still beat the untuned model on HumanEvalFix-Java (pass@1 57.5 vs 53.1) and on Megadiff EM (8.8% vs 3.1%), and lost on HumanEval-Java (55.3 vs 64.8). Both directions are legitimate findings; Macháček et al. (ICSME 2025) also report fine-tuning that lowers repair scores.
  2. **The research questions are comparative.** RQ1–RQ4 ask how bit-width and rank change correctness and cost under one fixed, reported recipe. That comparison stays valid whether or not the recipe overfits, as long as every configuration is trained identically and the overfitting is measured and reported (how much each configuration overfits may itself differ by rank and bit-width).
  3. **A different dataset is not recommended:** every APR dataset is copy-heavy (small edits), a switch would restart data work and need the supervisor's approval again, and nothing suggests another dataset would overfit less. Combining datasets would add heterogeneity (different code styles and edit types) and new contamination checks.
  4. **The standard remedies act on the recipe:** more data (the ~18k option), fewer epochs or a lower learning rate. Fewer epochs would change the plan's fixed 3 epochs, which the user chose to keep (#3); it is listed for completeness and is the user's call.
  5. **Recommendation unchanged:** final checkpoint (A) + ~18k training pairs, verified first by one M2 pilot on Modal's November credit; that pilot shows empirically whether more data reduces the overfitting and changes pass@k, before any RunPod money is spent.
- ✅ **User decision (2026-10-24): "comfortable with what we have discussed".**
  1. **Evaluate the final (epoch-3) checkpoint** of every model, identical rule for all; the per-epoch validation loss is reported and the overfitting is a threat to validity (and a measured property).
  2. **Training set = every Megadiff pair whose file path is not in the validation or test split** (~18k instead of 10k); validation and test unchanged; token cap 768, prompts, recipe (3 epochs, LR 2e-4, etc.) unchanged.
  3. **Before RunPod:** one M2 pilot with the larger training set on Modal's November credit (Starter plan: $30/month), compared with the 10k pilot (validation curve, Megadiff EM/CodeBLEU, pass@k).
  - Still open (#73): pass@10 at T = 0.2 given the collapse in sample diversity; the description comment in HumanEval-Java prompts.
- ✅ Implementation: `data_loader.py` fills test, then validation, then gives training every remaining path (`--train_size 0`, the default; `--train_size 10000` reproduces the #39 split). Rebuilt locally (2026-10-24):
  - **Training set: 18,106 pairs** (mean 484 tokens, p95 739, max 768; 0 truncated); validation 1,000 and test 1,000 **byte-identical** to the published checksums (as are both HumanEval files); all 10,000 pairs of the old training set are contained in the new one; **0 file paths** shared between training and validation/test. All 18,780 paths of the pool are now used.
  - `splits/`: new `megadiff_train_rows.txt` (18,106 indices) and checksum; the old indices kept as `megadiff_train_rows_10k.txt` (the 10k pilot's data). README, research plan (§4, compute budget ~250–280 GPU-h) and the thesis dataset subsection (D6) updated.
  - Local housekeeping: `data/clm/humaneval-java` was a symlink into the scratch folder wiped on 2026-10-22; it now points to the backed-up copy (identical: `humaneval_java.jsonl` checksum unchanged).

## 2026-10-27

### 78. Lee et al. (IST 2026) read in full; should it be reproduced? ✅ (reading) ❓ (reproduction)
- **Done:** the full text of Lee, Lee, Ji, Song, Im, *Automated Program Repair using Quantized Language Models and Parameter-Efficient Fine-Tuning*, IST 197 (2026) 108181, was obtained and read (13 pages). This closes the to-do of #67.
- **What the full text confirms from #67:** QLoRA is compared only with **full fine-tuning**; the base is **4-bit NF4 only** (no 8-bit or 16-bit LoRA arm); LoRA rank is **fixed at r = 64, α = 16**, deliberately not searched (their §5.1); **no energy** measurement. Headline numbers: 51–71% less memory and 5–27% more plausible patches than full fine-tuning (CodeGen 6B, InCoder 6B); under 24 GB, a QLoRA CodeGen 16B gives 35% more plausible patches than a fully fine-tuned 6B, at 2.90× the inference time. → The novelty statement of #67 stands unchanged: no prior study isolates bit-width under an identical LoRA set-up, crossed with rank.
- **Their set-up (for the comparison table):** training on the Recoder dataset (129,300 pairs, single-block Java fixes), one epoch, Adam 32-bit, dropout 0.1; models CodeGen 6B/16B, InCoder 6B, CodeLlama 7B/13B/34B, StarCoder2 7B, Qwen2.5-Coder 7B; RTX 4090 24 GB (CodeLlama 34B on an RTX A6000 48 GB); benchmarks Defects4J v1.2/v2.0 single-hunk (130 / 108), QuixBugs (40), HumanEval-Java (164); **10 patches per bug** (beam search), plausible if any passes all tests; each model trained 5 times, mean of the middle three. Best HumanEval-Java result: Qwen2.5-Coder 7B, 114/164; CodeLlama 7B 82/164. **DeepSeek-Coder is not among their models.**
- ⚠️ **Findings that bear on our design:**
  1. **Unmerged adapters are the only option for a 4-bit base:** merging the 16-bit LoRA weights into the 4-bit CodeGen 6B dropped HumanEval-Java from 77/164 to 2/164 (their §5.5). This supports `evaluator.py` serving every adapter unmerged (#26), and means RQ3's inference timings must be reported for that serving mode.
  2. **Inference speed of QLoRA vs full fine-tuning depends on the architecture:** 1.51× slower for CodeGen 6B (joint QKV projection), 4.21× faster for InCoder 6B (separate Q/K/V). A hypothesis for RQ3, not a prediction for DeepSeek-Coder.
  3. **Embedding layers stay 16-bit under QLoRA:** Qwen2.5-Coder's 151,646-token vocabulary costs 38% more peak memory than CodeLlama 7B. DeepSeek-Coder's vocabulary is ~32k, so this should matter little for RQ2, but it explains part of the gap between theoretical and measured 4-bit memory.
  4. Manual check on QuixBugs: plausible ≈ correct (largest gap: CodeLlama 13B, 4 of 22 overfitting). They also report CodeBLEU, and note it under-rates correct but structurally different patches (StarCoder2), consistent with our use of CodeBLEU as secondary only.
- **Replication package:** `github.com/knu-plml/apr-using-qlora` (no licence file; ~160 KB). Checked 2026-10-27: it contains training/inference/validation code and run commands, but **no trained adapters and no generated patches** (models are loaded from local paths); a run log mentions DeepSeek-Coder-V2-Lite, which is not in the paper.
- **Question (user): should we reproduce this paper?** **Assistant's assessment (no decision yet):**
  - **A full reproduction is not recommended.** With no released adapters, it means retraining: one QLoRA run of CodeLlama 7B on 129,300 pairs is ~2.4× our per-run training volume (129,300 vs 18,106 × 3 = 54,318 sample passes; ~30–35 GPU-h at the A10 speed of the pilot, before evaluation), on a different model, dataset and prompt format; their protocol trains each model 5 times; and the Defects4J half needs the full Defects4J setup. It would compete with the ~250–280 GPU-h of official runs before the 2026-11-25 deadline, and a match would validate *their* pipeline in our hands, not our study's design.
  - **What it would add that Phase 0 hasn't:** a check of a **4-bit QLoRA adapter served unmerged** against a published number. Phase 0 covered bf16/merged adapters (Li et al. #63, RepairLLaMA #73). Our own 4-bit path is exercised by the M2 pilot (#73), but not against an external anchor.
  - **Cheapest way to get that:** ask the authors for one trained adapter (CodeLlama 7B or Qwen2.5-Coder 7B) and run an inference-only check on HumanEval-Java with their prompt format and 10 beams, target 82/164 or 114/164 (~1–2 GPU-h). If they don't share one, cite the paper as related work, as for Huang et al. and Wei et al. (#64).
  - Decision pending with the user.
- **2026-10-27: adapter request sent** by the user to the corresponding authors (first author in Cc), asking for one trained QLoRA adapter (CodeLlama 7B or Qwen2.5-Coder 7B), the HumanEval-Java patches and validation results, and the exact generation settings (`--num_beams 10` together with `--do_sample`: beam search or beam sampling?). Waiting for a reply. ⏳

### 79. Megadiff pair counts under larger token caps (1,024 as in RepairLLaMA) 📋 backlog
- **Context:** the user asked why the study doesn't train on the full Megadiff (~663k changes, arXiv 2108.04631). Assistant's answer: most of those changes span several methods or non-method code, so they don't fit the buggy-method → fixed-method task; the HF single-function subset (72,393) is the part that does (RepairLLaMA uses it too); and training time scales with pairs (663k would be ~36× the 18k set). The binding limit inside the subset is the 768-token cap.
- **Count (user request):** `analysis/feasibility/megadiff_token_caps.py` (CPU, local), same cleaning as `src/data_loader.py` (trivial 2,101, duplicates 5,458, benchmark overlap 84 → 64,750 clean pairs), same length definition (chat-formatted prompt + target + EOS, DeepSeek tokenizer). The 768 row reproduces the current pool exactly (20,106 pairs, 18,780 paths).

| Cap | Pairs | File paths | Training pairs (2k held out) | Total tokens | Mean | Median |
|---|---|---|---|---|---|---|
| 768 (current) | 20,106 | 18,780 | 18,106 | 9.74M | 485 | 490 |
| **1,024** | **27,707** | 25,601 | **25,707** | 16.53M | 596 | 592 |
| 1,536 | 38,770 | 35,188 | 36,770 | 30.47M | 786 | 747 |
| 2,048 | 45,701 | 40,832 | 43,701 | 42.75M | 935 | 857 |

- **What 1,024 would cost (rough, A10-speed scaling, not measured):** ~1.75× the training tokens of the 18k set → training ~215 → **~375 GPU-h**, campaign **~410–440 GPU-h**; higher peak memory per step (longest sequence 768 → 1,024, untested on 24 GB for the 16-bit arm); a re-split, so validation/test and their checksums change.
- ⚠️ **Not comparable to RepairLLaMA's 64,643 pairs:** they also filtered at < 1,024 tokens yet kept ~2.3× more pairs than this count. Their length is probably measured differently (e.g. per function rather than prompt + target together, or another tokenizer); not verified.
- **User decision:** log as **backlog** for later; no change to the dataset now. Revisit after the 18k M2 pilot (#77) shows whether more data reduces the overfitting.

## 2026-11-01

### 80. Modal monthly credit reset; AWS quota to be raised through an AWS student programme ⏳
- **Modal:** the Starter plan's monthly credit ($30) is available again from 2026-11-01. The $0 spend limit (#73) is still in place, so jobs stop when the credit runs out and nothing is charged.
- **No other GPU source for now:** the AWS quota is still 0 (request open since 2026-10-20, no reply), Vultr is closed (#72), and RunPod stays in the backlog.
- **AWS:** the user has been accepted into an AWS student programme and will ask about the GPU quota during onboarding. Useful details to give AWS: G and VT on-demand instances, 8 vCPUs, eu-central-1 (one g5.2xlarge), the existing quota request and appeal of 2026-10-20, about 250–280 GPU-h for the study (#77), and that the budget alert and an MFA-protected IAM user are already in place (#16, #17).
- **What the credit covers:** the 18k-pair M2 pilot decided in #77 (estimated ~$23: ~14 h of training plus evaluation). It is a pilot on Modal hardware, so no official numbers come from it.
- ✅ User approved the pilot launch (see #81).

## 2026-11-02

### 81. 18k-pair M2 pilot started on Modal ✅ (results: #90)
- **User decision (2026-11-01): "yes, start the 18k M2 pilot"** (as planned in #77 and #80).
- **Pre-flight:** all six local data files match the SHA-256 values in `splits/README.md` (training set 18,106 pairs). Recipe unchanged from the 10k pilot (#73): M2 = 4-bit NF4, r = 16, seed 42, 3 epochs, effective batch 16 → **3,396 optimizer steps** (10k pilot: 1,875), checkpoints every 200 steps, validation loss after each epoch. Evaluation on Megadiff (greedy), HumanEvalFix-Java and HumanEval-Java (n = 20, T = 0.2), the same as the 10k pilot so the two runs can be compared.
- **Fix found before the launch:** `scripts/pilot_cell.sh` always named its run `<cell>_pilotA10`, the folder the 10k pilot already used, so the script would have found that adapter, skipped training and re-used the old outputs. The script now takes an optional tag (`bash scripts/pilot_cell.sh M2 pilotA10_18k`); the default keeps the old name.
- **First launch (stopped):** Modal app redeployed (so the container has the new 18k data), job `fc-01M6CNNERGA319R58RZV50M0EC` spawned 2026-11-02 00:03 CET, `MODAL_REQUIRE_GPU=any` (pilot only, A10 or A10G). Outputs go to `results/pilot/runs/M2_pilotA10_18k/` and `results/pilot/predictions/M2_pilotA10_18k_*`.
- ⚠️ **Bug found in the first launch: the trainer loaded the old 10k training set from a stale cache.** The progress bar showed **1,875** steps (the 10k count) instead of ~3,396. The job was cancelled at 00:04, about a minute into training (no checkpoint written; the partial log was deleted).
  - **Cause:** the container had the correct file (18,106 rows, checksum matches `splits/README.md`), but `load_dataset("json", ...)` in `src/trainer.py` caches by **file path + modification time**, and Modal copies local files with the modification time set to **1970-01-01**. Same path and same mtime as the 10k file meant the cache entry on the shared Hugging Face cache volume (built 2026-10-21 13:38 CEST, during the first dry run) was reused without reading the new file.
  - **Earlier runs are not affected:** the two cached datasets were downloaded and compared with the current files. They are **byte-for-byte identical** to `megadiff_train_10k.jsonl` (10,000 rows) and `megadiff_validation.jsonl` (1,000 rows), which are exactly the data the dry runs and the 10k pilot (#73) were meant to use. The data loader didn't change the Megadiff training or validation files between the cache's creation and the 10k pilot. Evaluation never used this cache (`src/evaluator.py` reads the JSONL directly).
  - **Fix (`src/trainer.py`):** `load_split` now reads the JSONL into memory and builds the dataset with `Dataset.from_list`. In-memory datasets read and write no cache files, so the tokenized copy can't go stale either. Each run now prints and records the SHA-256 of its training and validation files (`train_data_sha256`, `val_data_sha256` in `run_config.json` and the training CSV), so the data behind every run can be checked against `splits/README.md`. Local CPU test with the pinned versions: 18,106 training rows (0 truncated) and 1,000 validation rows; both checksums match.
  - **Why it matters beyond the pilot:** without the fix, any later change to a data file would again be silently ignored on Modal (and on any host that copies files without their timestamps). Every run's recorded checksum now makes this checkable.
- **Relaunch:** app redeployed with the fix, job `fc-01M6CP42N1FBAZ268H7W47ZPEY` spawned 2026-11-02 00:11 CET. 🔄 Confirmed in the job log: `train: 18106 rows` with the published checksum, and **3,396 optimizer steps** at ~15 s per step (10k pilot: 15.7 s), so training should end around **14:30 CET**, with generation finishing around **17:00 CET** on 2026-11-02.
- 🔄 **Progress 2026-11-02 08:58 CET:** step 2,159/3,396 (epoch 1.9), ~14.7 s per step, no container restart (same A10 since 00:11); `checkpoint-2000` saved. **Validation loss after epoch 1: 0.0831** (10k pilot: 0.0835). Training loss in epoch 2 so far ~0.05–0.07. Epoch-2 validation loss due ~09:30 CET; training ends ~14:00 CET, generation ~16:30 CET.
- 🔄 **Progress 2026-11-02 11:12 CET:** step 2,693/3,396 (epoch 2.4), no restart. **Validation loss after epoch 2: 0.0864** (epoch 1: 0.0831, a rise of 0.0034 or 4.1%). The 10k pilot rose by almost the same amount at this point (0.0835 → 0.0872, +0.0037 or 4.4%). Mean training loss per epoch: 0.081 → 0.061 (10k pilot: 0.084 → 0.063). **So far the larger training set has not reduced the overfitting:** train and validation loss separate after epoch 1 just as in the 10k pilot. Epoch 3 (the jump to 0.1045 in the 10k pilot) and the pass@k results decide the comparison; nothing is concluded yet. Training ends ~14:05 CET.
- ✅ **Training finished 2026-11-02 ~14:05 CET:** 3,396/3,396 steps in 13 h 53 min (14.7 s per step), one A10, no restart. **Validation loss per epoch: 0.0831 → 0.0864 → 0.1045**; the 10k pilot had 0.0835 → 0.0872 → 0.1045, the same epoch-3 value to four decimals. Mean training loss over the run 0.0588 (10k: 0.0568). **So the larger training set did not change the overfitting curve:** nearly doubling the data left validation loss almost unchanged at every epoch. Whether it changes repair performance is what the benchmarks will show.
- 🔄 **Evaluation 14:43 CET:** Megadiff test generation done (1,000/1,000 prompts, greedy), scoring inline; HumanEvalFix-Java and HumanEval-Java (20 samples each) follow, then unit tests in the CPU `score` job.
- **Expected:** at ~15–16 s per step, training takes **~14–15 h**, plus ~2–3 h of generation; cost about $20–23 of the $30 credit. The $0 spend limit means the job stops if the credit runs out; it would resume from its last checkpoint once credit is available again.
- **Afterwards:** unit tests in the CPU `score` job, then a comparison with the 10k pilot (validation-loss curve, Megadiff EM/CodeBLEU, pass@1/pass@10).

### 82. Discussion: what to do if the 18k pilot looks like the 10k pilot ❓
- **User's question (2026-11-02):** if the 18k results end up the same as the 10k pilot, what should we do?
- **First, what "the same" means:** validation loss rises again in epoch 3 and pass@1 on HumanEvalFix-Java and HumanEval-Java is within a few points of the 10k pilot. If so, more data didn't fix the overfitting, and the remedy has to come from the recipe instead.
- ⚠️ **Constraint on how the choice is made:** HumanEvalFix-Java and HumanEval-Java are the study's test benchmarks. Changing the recipe because of the pilots' pass@k on them would be tuning on the test set. Any change has to be justified by the **Megadiff validation loss**, which is what a validation split is for. The pilots' pass@k can be reported, but it can't drive the decision.
- **Options (assistant's assessment):**
  - **A. Keep the recipe (3 epochs, final checkpoint, 18k).** Already decided (#77) and fully defensible: the research questions compare configurations trained identically, and the overfitting is reported as a measured threat to validity. Costs: all nine models are evaluated in an overfit state, which makes the results less general; and the campaign stays at ~250–280 GPU-h, about 11 days of continuous GPU time, with 23 days left and no GPU platform yet.
  - **B. Train every model for 1 epoch on 18k (assistant's recommendation).** In both pilots validation loss is lowest after epoch 1, so the epoch count is chosen on validation data with one rule for all nine models (keeping the user's objection to per-model checkpoint selection, #77). Training cost drops to about a third: campaign roughly **~120–150 GPU-h** (A10-speed estimate, not measured). Costs: it changes the plan's fixed 3 epochs (part of #3), so it is a documented deviation and the supervisor should be told. The evidence comes from one cell (M2), though one rule for all cells is still a fair comparison. And a 1-epoch run decays the learning rate over 1 epoch (cosine), so it is not identical to the epoch-1 point of a 3-epoch run; its validation loss is expected to be similar or lower, but that isn't measured.
  - **C. Middle ground: 2 epochs** (RepairLLaMA's choice). Partly reduces overfitting, ~195–225 GPU-h. Weaker justification: our validation loss already rises at epoch 2.
  - **D. Lower learning rate or more LoRA dropout.** Also recipe changes, but chosen without any validation evidence, so they would need another pilot. Not recommended given the time left.
  - **Not options:** changing rank (a study factor), a different dataset (#77), or per-model checkpoint selection (#77).
- **Possible check for B:** a 1-epoch 18k M2 pilot (~4.6 h training + ~2.5 h generation, roughly $8). It may not fit in what is left of November's credit after this pilot (~$7–10), and if the credit runs out, the $0 spend limit stops the job.
- ❓ **Nothing decided here;** resolved in #83 (3 epochs kept).

### 83. Decision: keep 3 epochs; save each model's adapter at every epoch ✅
- **User's concern (2026-11-02):** with only 1 epoch the study would look incomplete; reviewers could ask why only 1 epoch and why more epochs weren't tried to see whether the model improves.
- **Assistant's assessment:** either choice draws a reviewer question (1 epoch: "why not more?"; 3 epochs: "why evaluate models that had already started to overfit?"), and either is answered with evidence: the pilots' per-epoch validation curves. Option B (#82) would be well supported by those curves, but **3 epochs has an advantage that #82 underplayed:** all nine configurations record validation loss after every epoch, so the thesis can show *how overfitting differs by bit-width and rank* (a finding in its own right), not just for M2. Risk flagged: 3 epochs on 18k is ~250–280 GPU-h, about 11 days of continuous GPU time, with 23 days to the deadline and no GPU platform yet, so the platform decision is urgent.
- ✅ **User decision (2026-11-02): "yes".**
  1. **Keep 3 epochs** on the 18k training set, final (epoch-3) checkpoint as the primary result, as in #77. Option B (1 epoch) is not pursued.
  2. **Save each model's LoRA adapter at the end of every epoch** (`adapter-epoch1/2/3/`), next to the final `adapter/`. Storage only, no extra GPU time. If compute and time allow, the epoch-1 adapters can later be evaluated as a secondary analysis ("would less training have been better?"); nothing is committed to that yet.
  - The overfitting is reported per configuration (validation loss per epoch for all nine models) and as a threat to validity.
- ✅ **Implementation (`src/trainer.py`):** a `TrainerCallback` (`EpochAdapterSaver`) saves the adapter and tokenizer to `adapter-epoch<N>/` at the end of every epoch. Full-length runs only; dry runs with `--max_steps` stop mid-epoch, so they skip it. Adapter weights only, no optimizer state.
  - **CPU test** (tiny Llama test model, 16-bit, r = 4, 32 training rows, 8 validation rows, 2 epochs, 4 steps): `adapter-epoch1` saved at step 2 and `adapter-epoch2` at step 4; `adapter-epoch2` is tensor-for-tensor identical to the final `adapter/`, and `adapter-epoch1` differs from it, as expected. The run record contains both data checksums (#81). The validation loss of the random test model barely moves in 4 steps; that test only checks the mechanics, not training quality.
  - The save happens inside the timed training section; it takes seconds per epoch and is the same for every run, so RQ3 comparisons are unaffected.
  - **Not deployed to Modal yet:** the running 18k pilot (#81) keeps the image it started with; redeploy after it finishes, before any official run.

### 84. Discussion: will all nine models overfit, and is it acceptable to study overfit models? ❓
- **User's questions (2026-11-02):** what are the chances the other eight models also overfit, and is it a good idea to work with overfit models at all?
- **Will the others overfit? Very likely, all or nearly all (assistant's assessment; not a measured probability).**
  - The two pilots show the curve is set by the recipe and the data, not by the amount of data: doubling the training set left validation loss unchanged at every epoch (0.1045 at epoch 3 in both). The recipe (3 epochs, LR 2e-4, cosine) and the copy-heavy data (median 91% of target lines copied from the input, #76) are identical for all nine models.
  - What varies is rank (8/16/32) and bit-width (4/8/16). Higher rank gives the adapter more capacity, so it may overfit sooner or more strongly; 4-bit quantization noise might act as a mild regularizer. Both are plausible, neither is established, and neither is likely to remove a rise this consistent. **How much each configuration overfits is unknown and is a result the study will measure** (validation loss per epoch for all nine, #83).
- **Is it acceptable to study overfit models? Yes, with conditions (assistant's assessment):**
  1. **The rising loss is at least partly overconfidence, not lost repair ability.** Validation loss is cross-entropy: once a model becomes very confident, each wrong token costs much more, so the loss can rise while the share of correct outputs holds or improves. Guo et al. (ICML 2017, "On Calibration of Modern Neural Networks") describe this (negative log-likelihood overfitting while classification error keeps falling). Our pilots fit that picture: sample diversity collapsed (1–2 distinct outputs out of 20, #73), and the 10k M2 still beat the untuned model on HumanEvalFix-Java (+4.4 pp pass@1) and on Megadiff EM (8.8% vs 3.1%). It also lost 9.4 pp on HumanEval-Java, so the effect is mixed, not harmless.
  2. **The research questions are comparative and test-based** (#77): they ask how bit-width and rank change repair rates and cost under one fixed, pre-specified recipe. That stays valid for overfit models, as long as the overfitting is measured and reported for each configuration.
  3. **Real limitations to report:** (a) pass@10 means little when the 20 samples are nearly identical (open question Q2, #73); (b) the results describe this training regime (3 epochs), not the best each configuration could reach; (c) reviewers may raise exactly this point, so the thesis must address it head-on.
- **What would make the study robust (option for the user, not decided):** evaluate the saved `adapter-epoch1` of each of the nine models (#83) as a **secondary analysis**: same benchmarks, results reported next to the primary epoch-3 numbers. If the bit-width/rank conclusions are the same at epoch 1 and epoch 3, overfitting doesn't drive them; if they differ, that is a finding in itself. Cost: one extra evaluation pass per model (estimate after today's pilot timings); it doesn't change the primary design.
- **Pending evidence today:** the 18k pilot's benchmark scores (versus the 10k pilot) show whether the identical loss curve also means identical repair rates.
- ❓ Nothing decided; the epoch-1 secondary analysis is the user's call.

### 85. Discussion: the user wants models that don't overfit; how, while keeping 3 epochs ❓
- **User's position (2026-11-02):** "we have to make models dont overfit." Earlier concern still applies (#83): fewer than 3 epochs would look incomplete to reviewers.
- **What "not overfit" can mean in practice:** the evaluated model is the one at (or near) the lowest validation loss. With 3 full passes over copy-heavy data at a useful learning rate, no setting can guarantee that validation loss never rises during training; what can be guaranteed is that **the model we evaluate isn't the overfit one**.
- **Rule for the choice (as in #82):** decided on the Megadiff validation loss only, never on HumanEvalFix-Java/HumanEval-Java scores (those are the test benchmarks).
- **Options (assistant's assessment):**
  - **E. Early stopping on validation loss, maximum 3 epochs, patience 1 (recommended).** Every model is scheduled for 3 epochs (same cosine schedule as now); after each epoch its validation loss is checked; if it is worse than the best so far, training stops; the evaluated adapter is the epoch with the lowest validation loss (already saved by #83). One rule for all nine models. Answers the reviewer question directly: each model was trained past its best point and the curve shows it got worse (both pilots: best at epoch 1, worse at epoch 2). If a configuration keeps improving, it trains the full 3 epochs. Expected cost if most models stop after epoch 2: training ~215 → ~145 GPU-h, campaign roughly **~180–210 GPU-h** instead of ~250–280 (A10-speed estimate).
    - **Against E, the user's earlier objection (#77):** models evaluated after different amounts of training mix the bit-width/rank effect with a training-length effect. Answer: the rule is identical and pre-specified; the selected epoch and the epoch at which each model stopped are reported per configuration (themselves a result: how fast each configuration overfits); RQ3 reports the training cost actually spent. In the pilots every M2 run peaked at epoch 1, so if all nine do the same there is no mismatch at all.
    - Changes needed: an early-stopping callback in `src/trainer.py` (CPU-tested before use), the plan's §5 (3 epochs → "up to 3 epochs, early stopping on validation loss, patience 1"), the thesis methods text; tell the supervisor.
  - **F. Lower learning rate (e.g. 2e-4 → 5e-5), still 3 epochs.** Slows learning so the minimum may move later. But it is a guess with no validation evidence; it would need a new pilot (~14 h, ~$20) that the remaining credit can't pay for, and it may still overfit by epoch 3.
  - **G. More regularization (LoRA dropout 0.05 → 0.1, weight decay).** Same problem as F: unverified, needs a pilot, likely only a small effect.
  - **H. Train only on the edited part (diff/fill-in-the-middle output, as in RepairLLaMA).** Attacks the copy-heavy cause directly, but changes the task format, prompts and evaluation pipeline with 23 days left. Not recommended now.
- **Relation to earlier decisions:** E keeps "3 epochs" as the schedule and the maximum, keeps the per-epoch adapters (#83), and replaces "final checkpoint" (#77) with "best-validation checkpoint". This reverses part of #77, so it needs the user's explicit confirmation.
- ❓ Awaiting the user's choice.

### 86. Discussion: train only on the changed lines? ❓
- **User's question (2026-11-02):** why train on data that doesn't change anything? Discuss training only on changed lines.
- **Measurement** (`analysis/feasibility/megadiff_edit_share.py`, new, CPU, 18,106 training pairs; line diff between buggy input and fixed target, DeepSeek tokenizer): only **14.5%** (median) of the target tokens the loss is computed on sit on changed lines (p10 4.9%, p90 45.6%; pooled 18.1%). The median pair changes **1** line of the target. **431 pairs (2.4%) are pure deletions:** their target has no changed line at all.
- **Why the copied tokens are in the loss today:** the task is "buggy method in, whole fixed method out", and the standard causal-LM loss covers every target token. The copied tokens are not useless: they teach the output format (return a complete, compilable method and stop). The 10k pilot shows that effect: HumanEvalFix-Java compile errors fell from 47 to 4 after fine-tuning (#73). But ~85% of the training signal is "copy this line", which the base model can already do.
- **Three ways to "train only on the changes" (assistant's assessment):**
  - **(i) Loss masking or down-weighting, same format.** Input and output stay exactly as now (whole method); only the labels change: tokens on unchanged lines are masked (weight 0) or down-weighted (e.g. 0.1). **Prompts, generation, benchmarks, evaluation, the M0 baseline and both reproductions are unchanged;** only `tokenize_for_training` changes (line diff → per-token weights). The only one of the three that fits the time left.
  - **(ii) Output only the fixed lines at a marked location** (RepairLLaMA's best representation: the buggy lines are marked or replaced by a fill-in-the-middle hole; the model outputs only the fixed chunk). Requires knowing **where the bug is**: RepairLLaMA assumes perfect fault localization. That changes the task (and makes it easier), so the M0 baseline, the prompts, the evaluator (rebuilding the method from the chunk), both benchmarks and the comparison with Li et al. (#63) would all have to be redone. Not feasible in 23 days.
  - **(iii) Output a diff** (unified diff or search/replace blocks). No location needed, but models often produce diffs that don't apply; new harness and failure modes. Not feasible now.
- ⚠️ **Masking is not an overfitting fix by itself.** The overfitting is the memorisation of the *edits* of the training examples (#76): train loss falls while validation loss on the edits rises. Masking removes the easy copy tokens but leaves the gradient on the edit tokens; with the loss averaged over fewer tokens, each edit token gets *more* weight, which could make memorisation faster, not slower. What masking can plausibly change is *what* is learned: less pressure to copy confidently, perhaps less sample-diversity collapse, and a validation loss that measures the edits directly. All unverified.
- **Further risks of (i):** fully masking drops the format learning (compile errors could return); the 431 pure deletions would train only on EOS; down-weighting adds a weight chosen without evidence. Any change needs a pilot before the official runs, and the remaining Modal credit (~$9 after today's pilot) can't pay for a 3-epoch run (~$20).
- **Assistant's recommendation:** keep the full-method loss for the official runs; fix overfitting with early stopping (E, #85). Report the 14.5% figure in the thesis (it explains why validation loss is a blunt signal here) and name edit-focused training (masking, RepairLLaMA-style outputs) as future work. Reconsider (i) only if GPU budget for one more pilot appears before the official runs.
- ❓ Nothing decided.

### 87. Outreach about the overfitting: drafts for the RepairLLaMA authors and two forums ⏳ (Hugging Face forum posted, replies in #94)
- **User's request (2026-11-02):** ask on a forum and reach out to someone who had a similar issue.
- **Search first (web, 2026-11-02):** no thread found with the same situation (code repair, copy-heavy targets, validation loss rising after epoch 1 regardless of data size). General sources describe the same pattern in LoRA fine-tuning: validation loss rising while accuracy barely drops, tracked to overconfidence (LoRA-ensembles paper, arXiv 2402.12264), with early stopping and fewer epochs as the usual remedies. The RepairLLaMA repository shows no issue about validation loss; the paper motivates LoRA by the overfitting risk of full fine-tuning on limited APR data.
- **Who is closest:** the RepairLLaMA authors (same dataset, LoRA, Java APR; we reproduced their released results exactly, #73).
- **Drafts written** (the user posts them; one Markdown file per platform with a link to the post form, title pre-filled, and a README to track post links and replies): (A) a GitHub issue on the RepairLLaMA repository (how they chose epochs and checkpoints, whether their chunk-only output was meant to avoid copy-dominated loss, whether rising validation loss went with worse repair rates); (B) a Hugging Face Forums post (overconfidence vs real loss of ability; early stopping vs fixed epochs in a comparative study; experience with masking unchanged lines); (C) a short Reddit r/LocalLLaMA version. Pilot numbers only, labelled as such, no private details (#74). The drafts are kept outside this repository.
- ⏳ Waiting for the user to post them. Decisions #85 and #86 remain open, and answers may inform them, but the official runs don't depend on a reply.

### 88. Decision: consult an expert before choosing how to handle the overfitting ✅ (resolved by the literature, #91)
- **User decision (2026-11-02):** discuss the overfitting with an expert before moving on. The open question is broader than early stopping (#85) or masking (#86): **use the overfit models as they are, change the dataset, or change something else** (recipe, training objective).
- **What this puts on hold:** the training recipe for the official runs, so the official campaign doesn't start until this is settled. #85 (early stopping) and #86 (edit-only training) stay open as options to put to the expert, together with A (keep the overfit 3-epoch models and report the overfitting, #83/#84) and a dataset change (#77 advised against it, reasons there).
- **Who:** the supervisor is the natural expert to ask first; outreach (#87: RepairLLaMA authors, Hugging Face Forums, Reddit) may add outside views.
- ⚠️ **Schedule risk (flagged, no change proposed):** the deadline is 2026-11-25; the campaign needs about 180–280 GPU-h depending on the option (7–12 days on one GPU), and there is still no GPU platform (#80). Every day of waiting comes out of the margin for running, analysis and writing.
- **Not affected:** the 18k pilot's evaluation continues (#81); its benchmark scores are input for the expert discussion. The trainer fixes (#81 data cache, #83 per-epoch adapters) are needed whichever option is chosen.
- ⏳ Waiting for the expert discussion.

### 89. How the cited fine-tuning papers handle overfitting, epochs and checkpoint selection ✅ (literature check)
- **User's question (2026-11-02):** did our cited papers face this overfitting, and if not, what do they do? Input for the expert discussion (#88).
- **Method:** local PDFs (Li et al., Huang et al.: full text searched) and arXiv HTML versions (RepairLLaMA, Macháček et al., Jiang et al., Weyssow et al., QLoRA: passages extracted with a web tool). ⚠️ Passages from the web tool are summaries with quotes; verify them against the PDFs before quoting them in the thesis. Lee et al. from our earlier full reading (#78).

| Paper (ref #) | Training | Overfitting / validation | How the model is chosen |
|---|---|---|---|
| Macháček et al., ICSME 2025 (#16) | LoRA r = 8 / IA3; 1 epoch in RQ1, 3 epochs in RQ2–RQ3 | ⚠️ corrected 2026-11-02 (PDF check): "validation loss stagnates at high values or even increases at epoch 3" (p. 7) is about **full** fine-tuning; for LoRA/IA3 the losses improve "mainly up to the first epoch, where CodeBLEU and validation set loss stagnate" (p. 8), so it plateaus rather than rises; PEFT "reducing overfitting" (p. 8); the abstract's "different data distributions and overfitting" is about full fine-tuning | **Trained 3 epochs, then used the epoch-1 models** for LoRA and IA3 ("we chose the first epoch of each model") |
| Weyssow et al., TOSEM 2025 (#14) | LoRA/IA3/QLoRA, LR 3e-4, up to 5 epochs, evaluated every 0.2 epoch | QLoRA discussed as mitigating overfitting | **Checkpoint with the lowest evaluation loss** used for inference |
| Jiang et al., ICSE 2023 (#2) | Full fine-tuning, LR 1e-5, 1 epoch | Validation set (14,366) used "to tune the hyper-parameters (e.g., number of training epochs)"; models "converge fast on the validation dataset" | **1 epoch, chosen on validation data.** Output: only the patched lines |
| Huang et al., TSE 2025 (#13) | Small models: full fine-tuning, 30 epochs; 6B+ models: 8-bit QLoRA, **1 epoch** ("based on the experience of previous work", i.e. Jiang et al.) | Explicit **checkpoint-selection study**: best-perplexity vs best-BLEU vs last checkpoint on the validation set; best metric depends on the scenario (perplexity generalises better when test data differ from training data); ensemble of checkpoints recommended | Validation-based selection (small models); 1 epoch (large models). Best representation: **fault location in the input, only the fix as output** ("fix code without surrounding tokens") |
| Li et al., ASE 2024 (#6) | LoRA r = 32, α = 16, LR 1e-4, 5 epochs | Full fine-tuning overfit ("overfitting issues with only 5 epochs"; reducing to 3 not enough). For LoRA, **8 epochs fixed fewer bugs than 5** (p. 8); with (IA)³ (not LoRA), a larger instruction set gave little gain (halving the data cost only 3.67% of fixes, Finding 8, p. 10; correction 2026-11-02, see below) | 5 epochs, apparently chosen from **benchmark results** (their Table 6), not a validation split |
| RepairLLaMA, TSE 2025 (#1) | LoRA r = 8, q/v; LR 5e-4, cosine; **2 epochs** | Overfitting named only for full fine-tuning ("limited fine-tuning data"); no validation loss, checkpoint selection or early stopping mentioned | Fixed 2 epochs. Output: **only the fixed chunk** (OR2), shorter than the whole function; requires the bug location in the input |
| Lee et al., IST 2026 (#11) | QLoRA r = 64, dropout 0.1; Recoder data (129,300 pairs); **1 epoch**; 5 runs per model | Not recorded in our reading (#78) | Fixed 1 epoch |
| QLoRA, NeurIPS 2023 (#8) | Instruction tuning; trains on response tokens only where possible | Uses a validation split for "hyperparameter tuning and early stopping" (Super-Natural Instructions experiments) | Validation-based where a split exists |

- Wei et al. (#15), Vallecillos-Ruiz et al. (#12) and Kusama et al. (#17) study quantized models at inference time without fine-tuning, so the question doesn't arise; OctoPack, WaveCoder and FLAMES were not checked.
- **Findings:**
  1. **We are not the only ones: Macháček et al. saw a similar pattern** (with LoRA the validation loss stagnates after epoch 1; it rises by epoch 3 only with full fine-tuning; corrected after the PDF check below) and Li et al. saw LoRA get worse with more epochs. Li et al. also found that more training data helped little (measured with (IA)³, not LoRA), consistent with our 10k vs 18k pilots (#81).
  2. **No cited paper knowingly evaluates an overfit model.** They avoid it in one of two ways: **one epoch** (Jiang et al., chosen on validation data; Huang et al. and Lee et al. for large models), or **train longer and select a checkpoint on validation data** (Weyssow et al.: lowest evaluation loss; Macháček et al.: 3 epochs, epoch 1 used; Huang et al.: validation-based selection study). The validation-based selection is exactly option E (#85), with Q1 and CORE A/A* precedents.
  3. **Only Li et al. tuned the epoch count on benchmark results.** That is the weaker practice our design avoids (#82).
  4. **"Train only on the changes" (#86) is standard in APR, but always with the bug location given:** Jiang et al. (patched lines), RepairLLaMA (OR2 chunk), Huang et al. (CR3: fault location in the input, fix without surrounding code is best). None of them masks the copied lines while keeping whole-function output; our format (no fault localization, whole method out) is the setting where copy-heavy targets arise.
  5. **For the reviewer concern (#83):** "trained for 3 epochs, evaluated the epoch with the lowest validation loss" is the protocol of Macháček et al. and Weyssow et al., so it reads as standard practice, not as an incomplete study.
- No decision; input for the expert discussion (#88).
- **Correction (2026-11-02, checked against the local PDF):** Li et al.'s data-size result (Finding 8, Table 9, p. 10) is for (IA)³, not LoRA. Their LoRA finding is the epoch one (p. 8: more epochs "results in a decrease in the fixing capability for LoRA"). Page numbers for Li et al. and Huang et al. are PDF page numbers of our local copies.
- **ResearchRabbit citation search (2026-11-02):** keyword search returned mostly papers we already cite. Citing papers checked: Macháček et al. (13 citing papers, none on fine-tuning recipes or overfitting) and Li et al. (33 citing papers). Leads to read, none yet confirmed to discuss epochs or overfitting: Wang et al. 2026, *Pattern Synergistic Repair: Multi-expert LoRA fusion for automated program repair* (IST, Q1; no abstract indexed, DOI not yet found); Afrin, Haque, Mastropaolo, *A Systematic Literature Review of Parameter-Efficient Fine-Tuning for Large Code Models* (ResearchRabbit lists it as ACM TOSEM 2025, but no TOSEM DOI found, arXiv:2504.21569; earlier removed as a preprint, see references.md); Yang & Lo, *Hotfixing LLMs for Code: How Far Can PEFT Go?* (arXiv:2408.05727, no peer-reviewed venue found, so it doesn't meet the citation rule). Weyssow et al. and Huang et al. citing papers not yet checked.
- **Reading guide given to the user (2026-11-02), where each passage is** (full references in `thesis/references.md`; page numbers checked only for Li and Huang, in our local PDFs; for the others, search for the phrase and confirm it in the PDF):
  - Macháček et al. (#16): abstract ("different data distributions and overfitting"); RQ2/RQ3 setup and results ("stagnates", "increases at epoch 3", "we chose the first epoch of each model").
  - Li et al. (#6): p. 7 (full fine-tuning overfits at 5 epochs, 3 not enough); p. 8 (more epochs lowers LoRA's fixes; "5 epochs may be sufficient"); p. 10 (Finding 8, data size, (IA)³).
  - Weyssow et al. (#14): experimental setup ("lowest evaluation loss"; up to 5 epochs, evaluated every 0.2 epoch).
  - Huang et al. (#13): p. 2 (contributions: fault location + fix without surrounding tokens; checkpoint metrics); p. 5 (PPL/BLEU/Last selection); p. 8 (one epoch for 6B+ models); p. 10 (Finding 4, ensemble).
  - Jiang et al. (#2): fine-tuning setup ("number of training epochs", "converge fast").
  - Lee et al. (#11): training settings (QLoRA, 1 epoch, 5 runs); not rechecked.
  - RepairLLaMA (#1): training details (r = 8, LR 5e-4, 2 epochs) and code-representation section (OR2).
  - QLoRA (#8): "early stopping" (Super-Natural Instructions) and the appendix on training on the response only.
- **Suggested ResearchRabbit workflow for the user:** a collection with the 8 core papers above, then Similar and Cited By on the whole collection, sorted by most recent. Browser automation can only read the results list page by page, not the citation graph.
- **Research tools tried (2026-11-02, user: "yes use all"):**
  - **OpenAlex API** (free, no login): collected every paper citing Weyssow, Huang, Macháček, Li, RepairLLaMA and Lee (Jiang left out: several hundred citations, older). 151 unique citing papers, ranked by keywords in title and abstract: `thesis/literature/2026-11-02_openalex_citing_papers.md` (script next to it). OpenAlex's counts are lower than ResearchRabbit's (Macháček 6 vs 13, Li 14 vs 33), so the list is not complete.
  - **Semantic Scholar API:** the keyless tier returned HTTP 429 (rate limited) for both the citation lists and the passage search. It needs a free API key, which the user would request (form at semanticscholar.org/product/api). ⏳ The user requested a key on 2026-11-02; the request was received and is in a backlog, with no date given. Once the key arrives: passage search for epochs, checkpoint selection and validation loss in APR/PEFT papers, plus the full citation lists (OpenAlex's are incomplete).
  - **scite.ai:** citation statements need a paid plan or trial ($12/month); the free page lists 5 papers citing Macháček, none about training overfitting. (Dropped later at the user's request.)
  - **Elicit:** the user is not logged in. **Zotero:** not installed. Both are left for the user to decide.
- **New leads from OpenAlex (abstracts read; full texts not yet):**
  - **Afrin, Haque, Mastropaolo, PEFT SLR: published in ACM TOSEM 2026, https://doi.org/10.1145/3796522.** It now meets the citation rule; it was removed earlier as a preprint (references.md).
  - **A comparative analysis of the role of Large Language Models and Low-Rank Adaptation in Automated Program Repair**, IST 2026 (Q1), https://doi.org/10.1016/j.infsof.2026.108238. LoRA on single-function Java bugs, evaluated on HumanEval-Java and Defects4J: close to our setup, so its training settings are worth checking. Its "overfitting" means patches that overfit weak test suites, not training overfitting.
  - **Wang et al., Pattern Synergistic Repair: Multi-expert LoRA fusion for APR**, IST 2026, https://doi.org/10.1016/j.infsof.2026.108344 (no abstract indexed).
  - **An Empirical Study of Parameter-Efficient Fine-Tuning in Code Change Learning and Beyond**, IEEE TSE 2025, https://doi.org/10.1109/tse.2025.3637335 (LoRA vs full fine-tuning on code-change tasks; catastrophic forgetting).
  - No abstract among the 151 says that validation loss rose or that epochs were chosen on validation data. That would only show in full texts, which is what the Semantic Scholar passage search would cover.
- **More tools (2026-11-02, later; user: ignore scite.ai, Consensus API key provided, Elicit logged in):**
  - **scite.ai:** dropped, at the user's request.
  - **Consensus API** (`GET https://api.consensus.app/v1/search`, `x-api-key` header, 20 results per question): 8 questions (overfitting with LoRA for APR, number of epochs, validation loss rising after epoch 1, checkpoint selection, early stopping with PEFT, loss on edited tokens only, epochs vs output diversity, bit-width with LoRA). Results: `thesis/literature/2026-11-02_consensus_results.md`; script `consensus_search.py` reads the key from the `CONSENSUS_API_KEY` environment variable (the key is not stored in any file).
  - **Peer-reviewed leads from Consensus (abstracts only, not yet read):**
    - MORepair: *Teaching LLMs to Repair Code via Multi-Objective Fine-Tuning*, ACM TOSEM, https://doi.org/10.1145/3735129 (LLM fine-tuning for repair).
    - *Experimental Evaluation of Parameter-Efficient Fine-Tuning for Software Engineering Tasks*, ACM TOSEM 2025, https://doi.org/10.1145/3722107.
    - *Repeatability of Fine-Tuning Large Language Models Illustrated Using QLoRA*, IEEE Access 2024, https://doi.org/10.1109/access.2024.3470850 (QLoRA results not repeatable across runs; relevant to our 3 seeds, #27).
    - *Early Detection and Reduction of Memorization for Domain Adaptation and Instruction Tuning*, TACL 2025, https://doi.org/10.1162/tacl.a.49 (memorisation appears early in fine-tuning; relevant to early stopping, #85).
    - FGit: *Fault-Guided Fine-Tuning for Code Generation*, ASE 2025, https://doi.org/10.1109/ase63991.2025.00114 (weights error-sensitive code segments in the loss; relevant to edit-focused training, #86).
    - *LoRA Learns Less and Forgets Less*, TMLR 2024 (LoRA vs full fine-tuning on code; TMLR isn't CORE- or SJR-ranked, so check it against the citation rule).
  - **Elicit** ("Find papers", free plan; the 7-day Pro trial offer, which would charge after the trial, was declined): returned 3 papers (Yang & Lo *Hotfixing*, Haider et al. QLoRA code review, Macháček et al.). **⚠️ Elicit misattributed evidence:** its row for Yang & Lo repeated Macháček's findings (3 epochs, stagnation after epoch 1, first-epoch adapters used). The Yang & Lo arXiv full text says something else: CodeGen-350M trained for 5 epochs and CodeGen-2B for 3; LoRA, IA3, prefix tuning and QLoRA (8- and 4-bit); an 8:1:1 split, with no statement of how validation data is used, no mention of overfitting and no checkpoint-selection rule. Lesson: Elicit's extracted cells must be checked against the paper before use. Haider et al. (arXiv): QLoRA, mostly 2 epochs; no checkpoint rule reported.
  - **Zotero:** the user asked whether to install the Mac app or the Connector. Recommended: the Zotero 7 Mac app first (library, PDFs, BibTeX via Better BibTeX), then the Connector browser extension for saving papers in one click. Installed by the user on 2026-11-02 (Zotero 10.0.7, Connector added to Chrome). At the time of checking the app wasn't running (no reply on localhost:23119) and had no data folder yet. Then: Zotero switched to English, local API enabled, collections "Thesis - PEFT APR" and subcollection "Leads (#89)" created by the user.
  - **Imported 2026-11-02 via the Zotero Connector** (`POST localhost:23119/connector/import`, RIS fetched from doi.org by DOI; the local API is read-only and was used to check the result): **27 references** from `thesis/references.md` into "Thesis - PEFT APR" (SPoC and EvalPlus via their arXiv DOIs, venue set to NeurIPS), and **10 papers** into "Leads (#89)": the 9 leads above plus the Vallecillos-Ruiz et al. paper (arXiv:2606.27205). Library total: 37 items, no duplicates (the library was empty before). RIS files: `thesis/literature/2026-11-02_thesis_references.ris` and `2026-11-02_leads_89.ris`.
  - **Fixes to make by hand in Zotero:**
    - Vallecillos-Ruiz et al. in the main collection is the Zenodo replication package (the DOI in references.md); the paper itself is in Leads, so move it.
    - LoRA, QLoRA, LLM.int8(), CodeXGLUE and OctoPack came in as arXiv journal articles; set Item Type to Conference Paper with the venue from references.md.
    - Northcutt et al. came in as a Report; it should be NeurIPS 2021 D&B.
    - MORepair's title is duplicated in the subtitle.
  - Better BibTeX installed by the user (2026-11-02).
  - **Elicit dropped** (user, 2026-11-02): too expensive, and the Zotero connection needs a paid plan.
  - **PDFs (Zotero "Find Full Text", 2026-11-02):** 30 of 37 items got a PDF. Missing: Lee et al. (IST, closed), Huang et al. (TSE, closed; our local copy is in `_session_backup_2026-10-22/scratchpad/papers/huang.pdf`), the Zenodo replication package (code, no PDF expected); among the leads, Wang et al. Pattern Synergistic Repair (IST, closed), the TSE 2025 code-change PEFT study (closed), the TACL 2025 memorisation paper (open access at MIT Press) and the IST 2026 LoRA comparison (open access per OpenAlex; SSRN preprint 10.2139/ssrn.5896253). Closed ones: through the university library.
  - **Update (2026-11-02, late):** all PDFs attached and duplicates merged by the user (37 items, no duplicates). Only Wang & Shen (IST) and Liu et al. (TSE) are missing; the user has asked the supervisor for them ⏳.
  - **PDFs downloaded but not yet attached in Zotero (2026-11-02 evening):** Lee et al. and the SSRN preprint of the IST 2026 LoRA comparison are in Downloads; Zotero still showed no PDF for them, so they need to be dragged onto the items.
- **Semantic Scholar API key approved (2026-11-02).** Used per command only (not stored in any file); 1 request/s.
  - **Passage search** (`/graph/v1/snippet/search`, 8 queries x 20 passages): `thesis/literature/2026-11-02_s2_passages.md`. Most hits were general LoRA papers outside code. Relevant ones:
    - **RepairLLaMA** (RQ2 results): "Possibly, the fully fine-tuned models suffer from overfitting" (full fine-tuning only; consistent with #89).
    - **Li et al.**: "we have shown epoch affects the fixing capability of larger scale LLMs" (CodeLlama-13B, p-tuning/prefix-tuning).
    - ***LoRA Learns Less and Forgets Less*** (TMLR 2024), Appendix F "Solution Generation Diversity": pass@k as k grows, for Llama-2-7B trained 4 epochs on Magicoder. **Directly relevant to our sample-diversity collapse (#73, #84).**
    - **T5APR** (checkpoint ensemble for APR): an APR precedent for combining checkpoints (cf. Huang et al., Finding 4); venue not yet checked.
    - No passage found that reports validation loss rising after epoch 1 with LoRA on APR besides Macháček et al.
  - **Citing papers** (Weyssow 115, Huang 31, Macháček 8, Li 22, RepairLLaMA 132, Lee 0): 281 unique, 170 not in the OpenAlex list. New peer-reviewed leads: **MergeRepair** (merging task-specific LoRA adapters for APR) is now in *Empirical Software Engineering* 2026 (Q1), https://doi.org/10.1007/s10664-026-10943-y; *Exploring the Capabilities of LLMs for Code-Change-Related Tasks*, ACM TOSEM, https://doi.org/10.1145/3709358; *A Comprehensive Evaluation of PEFT on Code Smell Detection*, ACM TOSEM, https://doi.org/10.1145/3806390. Scripts: `thesis/literature/s2_passage_search.py`, `s2_citing_papers.py` (key read from `S2_API_KEY`).

- **Quote check against the PDFs in Zotero (2026-11-02).** Page numbers are PDF pages of the Zotero copies; text extracted with pypdf.
  - **Macháček et al.: one correction (see the table).** The "even increases at epoch 3" quote is about full fine-tuning (p. 7). With LoRA/IA3 the validation loss stagnates after epoch 1 (p. 8); it does not rise. Still confirmed: 3 epochs, then "we chose the first epoch of each model fine-tuned using LoRA and IA3" (pp. 8–9); "When using PEFT, models perform similarly for training and validation datasets, thus reducing overfitting" (p. 8). Consequence: our pilots (validation loss **rising** after epoch 1 with LoRA) show a stronger effect than theirs (flat); their protocol (train 3, use epoch 1) is still the precedent for option E. Also corrected in what the user was told on 2026-11-02 (I had attributed the "increases" quote to LoRA).
  - **Weyssow et al., confirmed (p. 11):** learning rate 3e-4 for LoRA, IA3 and QLoRA; "a maximum of five epochs", evaluated every 0.2 × len(train_set) steps; "We selected the checkpoint with the lowest evaluation loss for inference". **New and relevant to our bit-width question (p. 18):** they attribute a QLoRA improvement to "the regularization effect of reducing weight precision to 4 bits, which helps stabilize fine-tuning and mitigates overfitting", so 4-bit cells (M1–M3) may overfit less than 16-bit cells.
  - **Jiang et al., confirmed (p. 6):** 129,300 training / 14,366 validation "to tune the hyper-parameters (e.g., number of training epochs)"; learning rate 1e−5; "only finetuned for one epoch over the APR dataset, as they converge fast on the validation dataset"; fixed seed.
  - **Huang et al., confirmed:** p. 2 (fault locations + "fix code without surrounding tokens"; checkpoint-selection metrics; ensemble); p. 8 ("we fine-tune only one epoch based on the experience of previous work [13]", 8-bit QLoRA for billion-level models); p. 10 (Finding 4).
  - **Li et al., confirmed:** p. 7 ("overfitting issues with only 5 epochs", full fine-tuning); p. 8 (8 epochs "results in a decrease in the fixing capability for LoRA"); p. 10 (Finding 8, (IA)³, Table 9).
  - **RepairLLaMA, confirmed:** p. 6 (learning rate 5e-4 with cosine decay, 2 epochs, batch 16 per GPU, LoRA r = 8, α = 16, dropout 0.05, q_proj/v_proj); p. 5 (LoRA "acts as a regularizer … helping prevent overfitting"); p. 10 ("Possibly, the fully fine-tuned models suffer from overfitting due to the limited fine-tuning data").
  - **Lee et al., confirmed (first PDF check, not only #78):** p. 4 (Recoder/CLM data: 129,300 fine-tuning, 14,366 evaluation, the same split as Jiang et al.); p. 6 (r = 64, α = 16, dropout 0.1; "fine-tuned for one epoch"); pp. 5/10 (each model trained five times, average of the middle three).
  - **QLoRA, confirmed:** p. 8 ("we finetune only on the response"); p. 22 (validation split "to perform more rigorous hyperparameter tuning and early stopping", Super-Natural Instructions); p. 24 (Table 10: training on the target only scores higher on MMLU than training on source and target).
- **The two paywalled leads, read 2026-11-02 (PDFs obtained by the user; added to Zotero as new items, to be merged):**
  - **Wang & Shen, *Pattern Synergistic Repair*, IST 2027 (Q1), https://doi.org/10.1016/j.infsof.2026.108344: the closest precedent so far.** APR with LoRA, and **DeepSeek-Coder is one of the backbones**. p. 7: QLoRA for models > 1B ("DeepSeek-Coder, CodeGemma, and StarCoder2 use 8-bit quantization, while CodeLlama uses 4-bit"); LoRA r = 16, α = 32, dropout 0.05, q_proj/v_proj; AdamW, linear schedule, learning rate 5 × 10⁻⁵, batch 8; **"Each model is trained for five epochs, except CodeLlama, which is trained for one epoch due to hardware and computational constraints. Model checkpoints are selected according to the lowest validation perplexity."** Training data: Recoder corpus sample, 94,147 training / 7,178 validation (p. 6). Their RepairLLaMA reproduction uses 1 epoch and INT4 instead of 2 epochs (p. 7). "Overfitting" elsewhere in the paper means patch overfitting (p. 11).
  - **Liu et al., *PEFT in Code Change Learning and Beyond*, IEEE TSE 2026 (Q1), https://doi.org/10.1109/TSE.2025.3637335.** Code-change tasks (JIT defect prediction, commit message generation), not APR. p. 7: "we set the maximum training epoch to 10, and adopt early stopping with a patience of 5" (validation-based); 3 seeds in one RQ (p. 5); full fine-tuning "overfits to the training samples" in the cross-lingual setting, while LoRA/adapters preserve general knowledge (p. 11).
  - **Effect on the #89 picture:** validation-based checkpoint selection now has four precedents (Weyssow, Macháček, Huang, Wang & Shen), one of them in APR with DeepSeek-Coder and QLoRA; early stopping on validation data has a TSE precedent (Liu et al.). Option E (#85) is the norm, not an exception.


### 90. 18k pilot scored; fix for an unclosed code fence in the output ✅
- **Scoring (2026-11-02):** unit tests for the 18k M2 pilot (#81) in Modal's CPU `score` job (generated code doesn't run locally), with the same command as the 10k pilot.
- **First result looked broken:** HumanEvalFix-Java pass@1 12.6%, with 2,620 of 3,280 samples failing to compile; 2,564 of these were `illegal character: '`'`.
- **Cause:** in 2,564 samples (78%) the 18k model opens a Markdown fence (```` ```java ````) and then stops right after the code without closing it. `extract_code` only removed **closed** fences, so the backticks reached the compiler. The 10k model and M0 never opened a fence on HumanEvalFix. On HumanEval-Java and Megadiff the 18k model didn't do this either.
- **Fix (commit 2434c64):** `extract_code` in `src/execution.py` and `src/metrics_se.py` also accepts a fence that is opened but never closed (the code runs to the end of the output). Checked offline on every pilot prediction file (string processing only): **only the 2,564 18k HumanEvalFix samples change**; all M0 and 10k outputs, the 18k HumanEval-Java outputs and all Megadiff outputs are byte-for-byte unchanged, so their earlier scores stand. Modal app redeployed (this also ships the per-epoch adapter saving from #83). The strict scores are kept as `results/pilot/M2_pilotA10_18k_strict_tests*.json` on the volume.
- ⚠️ **Methodology note (open to the user's veto):** this scores "opened but never closed" as code rather than as a formatting failure. Reason: the code inside is complete (it ends with the class's closing brace), and the study measures repair ability, not Markdown formatting. Both numbers are kept. The same rule applies to every later run.
- **Results (pass@1 / pass@10 from n = 20 at T = 0.2; Megadiff greedy):**

| Model | HumanEvalFix-Java | HumanEval-Java | Megadiff EM / CodeBLEU |
|---|---|---|---|
| M0 (no fine-tuning) | 53.1 / 72.0 | 64.8 / 81.9 | 3.1% / 0.741 |
| M2, 10k pairs | 57.5 / 63.1 | 55.3 / 63.7 | 8.8% / 0.860 |
| M2, 18k pairs (fence fix) | **50.0 / 56.6** | **58.2 / 65.7** | 9.2% / 0.859 |
| M2, 18k pairs (strict) | 12.6 / 22.6 | 58.2 / 65.7 | — |

- **Reading (one run each, no seeds yet, so these are indications only):**
  1. **More data didn't help in a consistent direction.** HumanEvalFix fell 7.5 points (57.5 → 50.0); HumanEval-Java rose 2.9 (55.3 → 58.2); Megadiff barely moved (EM 8.8 → 9.2). This fits the identical validation curves (#81) and Li et al.'s data-size finding (#89).
  2. **Both pilots are still below M0** on HumanEval-Java and on pass@10 for both benchmarks. Combined with the rising validation loss, this is consistent with the epoch-3 adapters being over-trained (#84, #88).
  3. **Sample diversity is still collapsed:** distinct outputs per task out of 20 average 1.48 (18k) vs 1.58 (10k) on HumanEvalFix and 1.83 vs 2.10 on HumanEval-Java; about two thirds of HumanEvalFix tasks have only one distinct output.
  4. **Fenced outputs passed less often** (47.8% vs 57.8% for plain outputs), but this is confounded by task (56 of 164 tasks mix both), so it's no evidence that the fence itself matters.
- **Input for the expert discussion (#88).** No decision taken.


### 91. Decision: train 3 epochs, evaluate the epoch with the lowest validation loss ✅
- **User (2026-11-02):** "so then no need to ask for expert, we will follow paper's standards." The literature (#89) replaces the expert consultation planned in #88.
- **Details chosen by the user (2026-11-02):**
  - **Epochs:** train all 3 epochs; no early stopping. The primary model is the epoch with the lowest validation loss; epoch 3 is reported as well. This is Macháček et al.'s protocol, and it keeps the epoch-3 evidence for the reviewer question (#83).
  - **Candidates:** validation loss at the end of each epoch (3 candidates per cell), as Macháček et al. do. Not every 0.2 epoch (Weyssow et al.).
- **Precedents (#89, checked against the PDFs):** Weyssow et al. (TOSEM 2025, lowest evaluation loss), Wang & Shen (IST 2027, APR with DeepSeek-Coder and QLoRA, lowest validation perplexity), Macháček et al. (ICSME 2025, 3 epochs then epoch 1), Huang et al. (TSE 2025, validation-based selection); early stopping on validation: Liu et al. (TSE 2026).
- **Rules:**
  - The choice uses only the Megadiff validation split (1,000 pairs); the test benchmarks never enter it (#82).
  - Each cell (and each seed run) picks its own best epoch; the chosen epoch is reported per cell.
  - Ties: lowest epoch (`min` on the dict keeps the first).
- **Code (2026-11-02):**
  - `src/trainer.py` writes `results/runs/<run>/best_epoch.json` (best epoch, criterion, validation loss per epoch) and a `best_epoch` column in the training log.
  - `scripts/evaluate_all.sh` evaluates `adapter-epoch<best>` as `<run>` (primary). If the best epoch isn't the last, it also evaluates the final adapter as `<run>_final` (secondary).
  - Tested on fake runs in a bash 5.2 container with a stub `python`: best epoch 1 → primary epoch 1 plus `_final`; best epoch 3 → evaluated once; runs without an adapter or `best_epoch.json` are skipped.
- **Cost:** evaluation roughly doubles for each cell whose best epoch isn't 3 (in both pilots it was epoch 1); training cost is unchanged.
- **Superseded:** "final checkpoint primary" (#77, #83). Open decisions 18, 19 and 21 are closed; #88 is resolved without an expert. The outreach drafts (#87) are no longer needed for the decision; posting them is optional.
- **Expectation from the pilots:** M2 would select epoch 1 (validation loss 0.0831 vs 0.0864 and 0.1045). Pilot adapters weren't saved per epoch (the trainer change came later), so the epoch-1 M2 numbers will come from the official run.
- **Still open:** Q2 (pass@10 temperature), Q3 (HumanEval-Java description format), and the unclosed-fence scoring rule (#90, open to the user's veto). → Q2/Q3 decided in #93.

### 92. Discussion: Q2 (pass@10 temperature) and Q3 (HumanEval-Java descriptions) ✅ decided in #93
- **Q2 evidence:**
  - Chen et al. (Codex paper, PDF p. 5): the best sampling temperature depends on k: T* = 0.2 for pass@1 and T* = 0.8 for pass@100 (679M model), "because the resulting set of samples has higher diversity".
  - Chen et al. §4.5 (p. 8, Fig. 9): the **fine-tuned** Codex-S "prefers slightly higher temperatures for all k > 1", which "possibly reflects the fact that Codex-S captures a narrower distribution than Codex". Our pilots show the same, more strongly. Distinct outputs out of 20 at T = 0.2 (#73, #90):
    - HumanEvalFix-Java: M0 12.1, fine-tuned 1.5–1.6.
    - HumanEval-Java: M0 17.7, fine-tuned 1.8–2.1.
  - At T = 0.2 the fine-tuned models' pass@10 is therefore close to their pass@1. A pass@10 comparison at one low temperature favours the model with the broader distribution (M0).
  - Pilot sampling time on an A10, per model: HumanEvalFix-Java 1.1–1.7 h, HumanEval-Java 1.4–1.7 h.
- **Q3 evidence (10k pilot M2 vs M0, HumanEval-Java, 3,260 samples each; offline analysis of the saved outputs):**
  - **Token-limit artefact:** M2 copies the description comment into 3,147 answers (M0: 5). On tasks with long descriptions, the copy uses up the 512-token budget, which was sized from the longest *method* (383 tokens, #39). Result: 121 incomplete outputs, all compile errors (M0: 1). Nearly all samples are affected in 6 tasks: MIN_PATH, MOVE_ONE_BALL and VALID_DATE 20/20, BY_LENGTH 19/20, CORRECT_BRACKETING 16/20, NUMERICAL_LETTER_GRADE 15/20. The limit penalises only the models that copy the comment, i.e. the fine-tuned ones.
  - **Drop by description source** (mean per-task change in pass rate, M2 − M0):
    - Descriptions from the Java file (90 tasks): −15.1 pp; 24 tasks ≥ 50 pp worse, 7 tasks better.
    - Descriptions from HumanEval (73 tasks): −2.5 pp; 11 tasks worse, 8 better.
    - The two task sets differ in more than the description, so this is a hint, not a measured format effect.
  - **Buggy method returned unchanged** (comments ignored): M2 236 samples in 20 tasks, 4 of them in all 20 samples; M0 49 samples. This is consistent with the copy-heavy training data (#76), not with the prompt.
- ❓ Assistant's recommendations, nothing decided:
  - **Q2:** keep n = 20 at T = 0.2 for pass@1, unchanged and comparable with the StarCoder2/OctoPack protocol. Add a second n = 20 run at T = 0.8, pre-specified (Chen et al.), used only for pass@10. Report pass@10 at T = 0.2 and the distinct-output count as descriptive diversity measures.
  - **Q3:** keep the descriptions (#40 stands), and fix the token limit so the copied comment can't truncate answers. Optional before the official runs: a no-description HumanEval-Java diagnostic for M0 and the pilot adapter, to measure the format effect.

### 93. Decisions: pass@10 from a second run at T = 0.8; HumanEval-Java keeps its descriptions with a larger token budget; description diagnostic started ✅
- **User decisions (2026-11-02), on the recommendations in #92:**
  1. **pass@10 from a separate run at T = 0.8** ✅
     - pass@1 (primary) stays at n = 20, T = 0.2, unchanged and comparable with the StarCoder2/OctoPack protocol.
     - pass@10 (secondary) comes from a second n = 20 at T = 0.8 on HumanEvalFix-Java and HumanEval-Java, top-p 0.95, same seed. The temperature is pre-specified from Chen et al., not tuned on the test set.
     - Applies to every primary result: M0, M1–M9 at the best-validation epoch, and the seed runs. The `_final` adapters (#91) run at T = 0.2 only.
     - pass@10 at T = 0.2 and the number of distinct outputs per task are still reported, as descriptive measures of sample diversity.
     - Caveat for the thesis: Chen et al. give T* = 0.8 for pass@100; for k = 10 the optimum lies between 0.2 and 0.8 (their Fig. 5) and no exact value is stated.
  2. **HumanEval-Java keeps its descriptions** (#40, #53 stand), with a **larger generation budget**: `max_new_tokens` 512 → **1,024**.
     - Same rule as #39 (longest reference + margin), applied to what a fine-tuned model actually returns: description + fixed method. The longest is **676 tokens** (MIN_PATH), counted with the DeepSeek tokenizer.
     - ⚠️ **Changed from the 1,280 proposed in #92.** The proposal was based on the "max 1,122 tokens" prompt figure in #40, which is wrong. Re-measured with the DeepSeek tokenizer and chat template, prompts average **347** tokens and the longest is **774**. The #40 figures (mean 475, max 1,122) don't reproduce; the cause is unknown, possibly a different tokenizer.
     - Memory check for a 16-bit model (10 samples per `generate()` call, #46): the worst case is (774 + 1,024) tokens × 10 sequences × 0.5 MiB KV cache per token ≈ 8.8 GiB. That is about the HumanEvalFix case measured in #46 (19.6 GiB peak), so it fits 24 GB. At 1,280 it would be ≈ 10 GiB, close to the usable limit.
     - Effect on M0: almost none (6 of 3,260 pilot samples hit 512).
     - ✅ **User confirmed 1,024 (2026-11-02), replacing the 1,280 proposed in #92.**
  3. **Description diagnostic approved** (diagnostic only, never a reported result).
- **Code:**
  - `src/evaluator.py`: `MAX_NEW_TOKENS["humaneval_java"] = 1024`.
  - `--no_description` (HumanEval-Java only) removes the `/* … */` comment. The prompt is then exactly the Megadiff training format (instruction + buggy method), checked on all 163 prompts; the function aborts if any prompt doesn't fit that pattern.
  - `scripts/evaluate_all.sh`: `evaluate <name> <bits> <primary|secondary>`. Primary results add `<name>_t08` (both test-based benchmarks at T = 0.8, latency probe skipped because it's greedy and identical) and its scores `results/scores/<name>_t08_tests.json`.
  - Tested in a bash 5.2 container with a stub `python`: M0 and best-epoch adapters get the T = 0.8 run; `M2_final` doesn't; best epoch 3 → no `_final`.
- **Cost:** pilot timings on an A10: the T = 0.8 run adds ~2.5–3.3 GPU-h per primary model (~40–55 GPU-h for 16 primary results).
- **Diagnostic** (`scripts/description_diagnostic.sh`, Modal GPU job `fc-01M6F612VQ71V37SKZ2DT5NFZ0`, started 2026-11-02 ~23:30 CET; Modal usage this month before the job: $21.70 of the $30 credit):
  - `M2_pilotA10_nodesc`: 10k pilot adapter, no description.
  - `M0_pilotA10_nodesc`: untuned model, no description.
  - `M2_pilotA10_tok1024`: pilot adapter, with description, 1,024 tokens (checks the truncation fix).
  - All HumanEval-Java, 20 samples, T = 0.2. Scoring follows in the CPU `score` job.
  - **Run 1 scored** (2026-11-03 ~00:50 CET, CPU job `fc-01M6FA8EAS9CTT9J44PE471NAM`): the pilot adapter **without** descriptions reaches pass@1 **42.2%** / pass@10 47.9%, vs 55.3% / 63.7% with descriptions (512 tokens) and M0's 64.8% / 81.9% with descriptions.
    - On the 157 tasks not affected by truncation, the description is worth **+15.0 pp** to the fine-tuned model (57.2% vs 42.2%). Per task, 37 are ≥ 50 pp better with the description and 11 are worse.
    - It helps on both description sources: Java-file 36.2% → 47.0%; HumanEval 49.6% → 69.6%.
    - Without descriptions the copying problem remains: 194 samples return the buggy method unchanged (236 with descriptions). Distinct outputs: 2.0 of 20.
    - **Reading so far:** the description doesn't hurt the fine-tuned model; the model uses it. The comparison with M0 needs run 2 (M0 without descriptions).
  - **Literature check on the description question (2026-11-03, ScienceDirect LeapSpace + Zotero PDFs):**
    - LeapSpace is Elsevier's AI assistant over Scopus abstracts and Elsevier full text. Asked whether a problem description in the prompt helps LLM program repair, it cited prompt-ablation studies saying it does:
      - Hori et al. (LNCS 2025): specification is one of the helpful semantic inputs.
      - Liu, Li & Ren (ISCTIS 2026): "code description" is a high-value input on QuixBugs.
      - Li, Jiang, Sun & Zhang (ICSE 2025, NIER track): adding repair-relevant information increases correct and plausible patches.
      - It found no with/without-description ablation for fine-tuned models on HumanEval-Java. These are abstract-level claims; the papers haven't been read (venue tiers per #70 still to check).
    - Asked for the prompt formats in the full texts of the three closest IST papers, it answered that the passages weren't in its retrieved evidence, and didn't make anything up. Checked in the PDFs instead:
      - **Lee et al. (IST 2026), §3.3:** Jiang et al.'s format (defect lines marked, generation after `// fixed lines:`); 1 epoch; 10 patches per problem. No problem description is mentioned.
      - **Wang & Shen (IST 2027), §2.3 and §3.4:** a "unified input format" (Fig. 2, an image; not readable from the text); beam size 10, 10 candidates; 5 epochs (CodeLlama 1); checkpoint by lowest validation perplexity (as in #89).
      - **Patricio et al.** (Zotero copy is the preprint, not the IST version), §3.1–3.2: the prompt has the defective code with an infill marker on the faulty line plus instructions; the iterative pipeline adds failing-test details and a one-shot example. No problem description is mentioned.
    - → None of the closest fine-tuning papers states that it gives a problem description. This is consistent with #40 ("not directly comparable"), and is an argument for a secondary no-description variant if the user wants comparability.
  - **Runs 2 and 3 scored** (2026-11-03, CPU jobs `fc-01M6GDM7NT9720B5X6PZZB5S6D`, `fc-01M6GDM7WPY3K3JJZ3Q6H6GT37`). HumanEval-Java pass@1 / pass@10 (%), 20 samples at T = 0.2:

| Model, prompt | All 163 tasks | 157 tasks without the 6 truncated ones (pass@1) | Distinct outputs of 20 |
|---|---|---|---|
| M0, with description (512 tokens) | 64.8 / 81.9 | 65.0 | 17.7 |
| M0, without description | 44.1 / 66.1 | 43.9 | 17.3 |
| Pilot M2, with description, 512 tokens | 55.3 / 63.7 | 57.2 | 2.1 |
| **Pilot M2, with description, 1,024 tokens** | **57.1 / 65.1** | 57.2 | 2.1 |
| Pilot M2, without description | 42.2 / 47.9 | 42.2 | 2.0 |

    - **Truncation fix works:** at 1,024 tokens no sample hits the limit (94 at 512), compile errors fall from 287 to 193, and pass@1 rises by 1.8 pp. On the 157 unaffected tasks the score is unchanged (57.2), as expected.
    - Peak VRAM (generation): M0 16-bit without description 17.9 GiB; pilot M2 4-bit with description at 1,024 tokens 10.9 GiB. A 16-bit fine-tuned model with description at 1,024 wasn't measured; the estimate in decision 2 above says it fits.
    - **The description helps both models**, M0 more: **+21.0 pp** for M0 and **+15.0 pp** for the fine-tuned pilot (157 tasks). Tasks ≥ 50 pp better with the description: M0 39, pilot 37; worse: M0 7, pilot 11.
    - **Gap between the fine-tuned pilot and M0:** with descriptions −7.8 pp (57.2 vs 65.0), without −1.7 pp (42.2 vs 43.9). Most of the pilot's HumanEval-Java deficit is therefore about **how much each model gains from the description**: fine-tuning on Megadiff, whose prompts never contain one, seems to weaken the use of a natural-language specification. On the buggy code alone the two are close.
    - pass@10 without descriptions: M0 66.1 vs pilot 47.9. The pilot's collapsed sampling (2 distinct outputs of 20) still dominates pass@10 at T = 0.2, which supports the T = 0.8 decision.
    - Pilot only (epoch-3 adapter, A10/A10G mix, one seed): an indication, not a thesis result.
    - ❓ **Decision for the user:** add a **no-description HumanEval-Java variant** as a secondary result for the official models? (→ ✅ yes, #96) Arguments for:
      - It separates "repairs the bug" from "uses the specification", which is where the M0-vs-fine-tuned difference sits.
      - It is the format of the closest papers (Lee et al., Patricio et al.; Jiang et al.), so our numbers become comparable with theirs.
      - Cost: ~1–1.2 A10-h per model at T = 0.2.
      - Against: one more benchmark variant to report.
  - **How it will be read:** if removing the description helps the fine-tuned model clearly more than M0, the M0-vs-fine-tuned comparison on HumanEval-Java is confounded by the prompt format. A no-description variant is then reported as a secondary result for all models (also comparable with Jiang et al., Li et al. and RepairLLaMA, which gave no description). Otherwise, the diagnostic goes into the threats to validity. That decision is the user's, after the numbers.

### 94. Replies to the Hugging Face forum post about the rising validation loss (#87) 📥 (decided in #95)
- **Posted by the user** on the Hugging Face forum, 2026-11-02 (draft B of #87). By 2026-11-03 ~11:00 CET: 2 replies, 43 views. The thread URL is in the private OPS log.
- **Reply 1** (2026-11-02):
  1. **Mostly overconfidence.** The loss is averaged over ~85% copied tokens, so a few confidently wrong decision tokens dominate it. This also fits the identical samples at T = 0.2.
     - Cites **Chen, Raventos, Cheng, Ganguli & Druckmann, "Rethinking Fine-Tuning when Scaling Test-Time Compute: Limiting Confidence Improves Mathematical Reasoning", arXiv 2502.07154 (2025)**. Abstract (checked via the arXiv API): with cross-entropy training, pass@N can *decrease* with longer training because of overconfidence.
     - Suggested checks: validation loss computed separately for changed vs copied tokens, and test-based pass@1/pass@k for each epoch's checkpoint ("If changed-token loss rises while pass@k holds, it's calibration, not lost ability"). Notes that 0.083 → 0.086 is nearly flat; the real jump is epoch 3.
  2. **For a configuration study, use the same fixed schedule for all.** Early stopping on validation loss would pick a different epoch per configuration and confound bit-width × rank. Save every epoch, and select and report by test-based metrics. Also suggests an LR below 2e-4.
  3. **Masking or down-weighting copied lines helps on repair.** Cites **PAFT** (Yang, Cai, Jin & Tian, "PAFT: Preservation Aware Fine-Tuning for Minimal-Edit Program Repair", arXiv 2604.03113, 2026). Abstract checked: token-level preservation signals from aligning buggy and fixed code, full-sequence masking and an edit-difficulty curriculum; pass@1 up to +65.6% over standard SFT on Defects4J and HumanEval-Java; DeepSeek-Coder-6.7B on Defects4J 5.9% → 10.1%.
     - Also mentions "DM-SFT", a SQL-repair paper that randomly masks unchanged lines (no link; not verified).
     - Advice: don't zero the copied lines; down-weight them (0.1–0.2) or mask a random fraction, and keep full weight on changed lines plus some context.
- **Reply 2** (2026-11-03):
  - Check the split: the same pattern, method or file in both splits in slightly different form can make the validation loss behave oddly. Split by project or issue rather than by row.
  - Keep a held-out set from unseen projects for the test-based check.
  - Write down the split rule and the checkpoint rule before the next run.
- **Assistant's assessment against the current design (nothing changed):**
  - **Overconfidence (1):** consistent with #84 and the T = 0.8 pass@10 decision (#93). Chen et al. 2025 is a direct citation for "pass@N falls with longer CE training"; it's an arXiv preprint, so it needs the venue check of #70.
  - **Fixed schedule vs per-cell best epoch (2):** this is the objective raised by the user in #77 and answered in #91. Both views are already covered: the primary result uses the best-validation epoch (pre-specified, identical rule), and epoch 3 (the same fixed schedule for every cell) is evaluated whenever it differs, so a fixed-schedule comparison of all nine cells exists.
    - Selecting checkpoints *by test-based metrics* would select on the test benchmarks themselves (test-set leakage) and is not adopted.
    - Changing the LR would change the pre-specified recipe; not adopted without a new decision.
  - **Changed vs copied validation loss:** a cheap diagnostic that directly tests the overconfidence reading: one validation pass per saved epoch adapter, reusing the line-diff mask of #86. ❓ Proposal for the user (diagnostic only; doesn't change training).
  - **Masking / PAFT (3):** PAFT uses the same model and HumanEval-Java, and is the closest evidence for option (i) of #86. ❓ #86 stays open; the user decides whether it remains future work. PAFT should be cited either way (preprint, #70 venue check).
  - **Split (reply 2):** Megadiff has no project field, so a project split isn't possible (#39); the file-path split and its limits are documented there. The test-based benchmarks are separate datasets, filtered for overlap with the training data (#39), so they already play the role of the held-out set. Split and checkpoint rules were fixed before the official runs (#39, #91).

### 95. Decisions: changed/copied validation loss added to the official runs; loss masking stays future work; forum reply drafted ✅
- **User decisions (2026-11-03), on the proposals in #94:**
  1. **Add the changed vs copied validation loss to the official runs** ✅ (diagnostic only; training unchanged).
  2. **Loss masking / down-weighting copied tokens (#86) stays future work** ✅. The official runs keep the full-method loss. PAFT (arXiv 2604.03113) goes into related work and future work (preprint; #70 venue check).
  3. **Draft a reply to the forum thread** ✅ (`thesis/outreach/2026-11-02_overfitting/2b_huggingface_forum_reply.md`; the user posts it).
- **Code:**
  - `src/val_loss_split.py` (new): for every `adapter-epoch<N>` of a run, recomputes the validation loss with the training prompt format and labels, split into changed-line tokens, copied-line tokens and EOS. Lines are classified by the `difflib` line diff of #86; a token belongs to the line of its first character. Output: `<run>/val_loss_split.json`, with the overall token-weighted loss, the trainer-style loss (mean of per-batch means, batch 4) and the trainer's own `eval_loss` for comparison.
  - `scripts/run_matrix.sh` runs it after each training job (outside the timed section, so RQ3 is unaffected; skipped for dry runs and when the JSON exists). A training run is now skipped if its adapter exists, while the split still runs if it's missing.
- **Checks:**
  - Offline (tokenizer only): 18.4% of validation target tokens are on changed lines (pooled; median per pair 14.4%), consistent with the 14.5% of training pairs in #86.
  - **GPU test on both pilot epoch-3 adapters** (Modal job `fc-01M6GESH92PP296G3BV1CQEC33`, 4-bit, ~4.7 min per adapter, output `results/pilot/val_loss_split_pilots_epoch3.json`): the trainer-style loss **0.1044 (10k) / 0.1045 (18k)** reproduces the trainer's logged epoch-3 validation loss 0.1045 for both. The script is validated.
- **First result (epoch 3 only; the pilots kept no per-epoch adapters):**

| Pilot | Overall (token-weighted) | Changed tokens (38,274) | Copied tokens (168,417) | EOS (1,000) |
|---|---|---|---|---|
| 10k | 0.1017 | **0.518** | 0.0077 | 0.0009 |
| 18k | 0.1021 | **0.520** | 0.0076 | 0.0007 |

  - **~94% of the validation loss comes from the 18% of tokens on changed lines** (0.518 × 38,274 / 207,691 = 0.095 of 0.102). The copied lines are almost free (0.008 per token).
  - So the validation loss is effectively the **loss on the edit tokens**. The forum reply's wording ("dominated by a handful of decision tokens") is right; the assumption in #86 that copy tokens dilute the signal is wrong in effect, though right by token count.
  - Whether the edit-token loss is what rises after epoch 1, and whether the copy-token loss moves at all, will come from the official runs (three epoch adapters per cell). This also means early epochs are selected on edit-token loss in practice, which strengthens the #91 rule.
- **Forum reply draft:** thanks; what changed (split loss logged, with the 94% figure; pass@10 at T = 0.8; best-validation epoch plus epoch 3 for all, no selection on test benchmarks; masking/PAFT as future work; asks for the DM-SFT link); the split answer for reply 2.

### 96. Decision: no-description HumanEval-Java variant as a secondary result for the official models ✅
- **User decision (2026-11-03), on the question in #93:** add the no-description HumanEval-Java run as a **secondary result** for the official models ✅.
- **Why** (from #93):
  - The description diagnostic showed the description is worth +21.0 pp to M0 and +15.0 pp to the fine-tuned pilot. The pilot's deficit vs M0 is −7.8 pp with descriptions and −1.7 pp without, so the M0-vs-fine-tuned comparison on HumanEval-Java partly measures how well each model uses a natural-language specification.
  - The no-description prompt is exactly the Megadiff training format (instruction + buggy method), and none of the closest LoRA-APR papers (Jiang et al., Lee et al., Patricio et al., RepairLLaMA, Li et al.) gives a problem description. Their prompt formats still differ in other ways (e.g. marked defect lines), so the comparison is "no description on either side", not an identical prompt.
- **What stays the same:** the primary HumanEval-Java result keeps its descriptions (#40, #53, #93); the no-description run doesn't replace it.
- **Scope, as costed in #93:**
  - Primary results only: M0, M1–M9 at the best-validation epoch, and the seed runs (16 models). Not the `_final` adapters (#91).
  - Same decoding as the primary run: n = 20, T = 0.2, top-p 0.95, seed 42, `max_new_tokens` 1,024. Reports pass@1. pass@10 at T = 0.2 and distinct outputs are descriptive only (no T = 0.8 run for this variant; it wasn't part of the costed proposal).
  - No latency probe (RQ3 timing comes from the primary run).
- **Code:**
  - `scripts/evaluate_all.sh`: for primary results, after the T = 0.8 run, `<name>_nodesc` = HumanEval-Java with `--no_description --latency_samples 0`, scored into `results/scores/<name>_nodesc_tests.json`. `score_tests` now takes the list of benchmarks to score (default: both).
  - `src/evaluator.py`: `--no_description` help text and docstring no longer say "diagnostic only".
  - Tested in a bash 5.2 container with a stub `python` (M0, M2 with best epoch 1, M5 with best epoch 3): M0, M2 and M5 get `_nodesc` with the right adapter; `M2_final` doesn't; the scorer gets only the HumanEval-Java file.
- **Cost:** ~1–1.2 A10-h per model (pilot timing, #93) → ~16–19 GPU-h for 16 models. Peak VRAM in the pilot: 17.9 GiB for M0 at 16 bits, inside 24 GB.
- **How it will be read:** reported next to the primary HumanEval-Java numbers for every model, together with the description gain (with − without) per model. The thesis discusses it as the format effect (#93) and as the comparison point for the no-description papers.

### 97. Backlog ⚠️: 16-bit fine-tuned models can run out of memory on HumanEval-Java at chunks of 10 📋
- **Source (2026-11-04 to 06):** a worst-case GPU-memory measurement for the separate M609 module paper, run on the local branch `m609-memory-study`. Its code and log (`docs/M609_LOG.md`) are not on `main`, and this entry changes no code here.
- **Finding, NVIDIA A10G with 22.06 GiB usable:**
  - Set-up: HumanEval-Java worst case, i.e. the longest prompt (771 tokens) with all 20 samples forced to 1,024 new tokens, as in #93/#96.
  - At the current default `--batch_size 10` (2 × 10 samples), M7–M9 (16-bit + adapter) hit `torch.OutOfMemoryError` at 21.4 GiB allocated.
  - M0 just fitted (21.46 allocated / 21.72 reserved).
- **With `--batch_size 5`:**
  - All 10 models fit. 16-bit + adapter peaks at 17.09–17.31 allocated / 17.32–17.65 reserved.
  - Worst-case generation takes ~1.5× as long (e.g. M0 227 s vs 159 s).
  - Peaks for the same code, model and input were identical to the MB on an A10.
- **Why it matters:** the official HumanEval-Java runs (primary, `_t08`, `_nodesc`) for M7–M9 and the M8 seeds could crash mid-evaluation on a 24 GB A10/A10G whenever a task's samples run long. This is a worst case, but it can't be ruled out.
- **Option to decide before the official evaluation:** set `--batch_size 5` for all models. A uniform setting keeps sampling identical across models. The cost is roughly 1.5× the generation time, to be measured on a real run before re-costing #93/#96.
- **Status:** backlog, at the user's request (2026-11-07). To revisit before the official evaluation starts. Nothing changed on `main`.

### 98. Decision: Modal is no longer used; the official runs go on AWS or RunPod ✅
- **User decision (2026-11-07):** Modal is removed from the study. Both Modal apps were stopped, and no further jobs will run there.
- **What ran on Modal (all done):** the GPU dry run (#46), the Phase 0 checks, the 10k and 18k M2 pilots (#73, #90), the description diagnostic (#93) and the M609 memory grid (#97). All of their outputs (results, predictions, logs, pilot adapters) are kept in a local backup, so every number already reported in this log stays traceable.
- **Official runs:** none had started on Modal, so nothing has to be redone. The platform is now **AWS A10G** (G/VT quota still 0; being raised through the AWS student programme, #80) or **RunPod** (RTX 4090 configuration from #23/#62). The one-GPU-model rule (#49) still holds: all official runs go on a single GPU model, whichever platform is chosen.
- **Code:** `scripts/modal_app.py` stays in the repo as the record of how the pilots were run. Official runs use the VM path (`scripts/setup_gpu_vm.sh`, `requirements.lock.txt`).
- **Consequence for #97:** the chunk-size finding was measured on an A10G. If the official runs go on a different board (e.g. an RTX 4090, 24 GB), the out-of-memory margin should be checked there before the official evaluation.

### 99. AWS G/VT quota granted; first GPU smoke test passed on g5.xlarge ✅
**2026-11-10.** AWS raised the on-demand G and VT instance quota in eu-central-1 to **8 vCPUs**, which is one g5.2xlarge (A10G, 24 GB). Checked with the CLI under the IAM user: `L-DB2E81BA` = 8.0.

- **Smoke test design:** a g5.2xlarge on the Deep Learning OSS Nvidia Driver AMI (PyTorch 2.7, Ubuntu 22.04, build 20260427) with no SSH key and no open ports. User data runs `nvidia-smi`, prints the torch/CUDA versions and runs a bf16 8192² matmul. The output goes to the serial console, then the instance shuts down (shutdown = terminate; 20-minute failsafe).
- **Result so far:** the quota check passed (no `VcpuLimitExceeded`). Every launch failed with `InsufficientInstanceCapacity` in eu-central-1a, 1b and 1c, and also for g5.xlarge (same A10G). This is an AWS-side shortage in Frankfurt, not an account limit.
- **Action:** a retry loop tried g5.2xlarge, then g5.xlarge, every 2 minutes. Round 5 (12:47 UTC) got a **g5.xlarge** in eu-central-1b; g5.2xlarge was still unavailable.
- **Smoke test result ✅:** NVIDIA A10G, 23,028 MiB (22.1 GiB in torch), driver 580.126.09 (CUDA 13.0 driver API). The AMI ships torch 2.7.0+cu128, CUDA available, bf16 supported. Measured bf16 8192² matmul: 5.4 TFLOPS. That number is far below the card's real throughput, because the timed loop had no warm-up (cuBLAS initialisation and clock ramp-up were counted), so it's only a check that things run, not a benchmark. The instance shut itself down and terminated after ~3.5 min, costing a few cents of credit.
- **Host RAM test on g5.xlarge (16 GB) ✅ (2026-11-10, user request):** the code loads weights directly onto the GPU (`device_map={"": 0}`, safetensors). The Modal pilots asked for 16 GiB, but on Modal that was a minimum request, not a hard cap, so they don't prove 16 GB is enough. Measured test: real code at fa6d7e4 with `requirements.lock.txt`. It trains 16-bit (15 steps), 8-bit and 4-bit (10 steps each), all at r = 32, on the full training file plus 100 validation rows. Then it runs HumanEval-Java inference for the 16-bit adapter (10 tasks × 20 samples, chunks of 10) and the 4-bit adapter (5 tasks), and scores the 16-bit predictions with 4 workers. For each step it records peak system RAM in use (MemTotal − MemAvailable, sampled every 0.5 s), peak process RSS and any OOM kills. No swap. Launch loop tries g5.xlarge first, then g5.2xlarge (user request); on a g5.2xlarge the measured peak still answers the 16 GB question, though without a real out-of-memory event. **Launched 13:48 UTC on a g5.xlarge (16 GB)**, so it is the real 16 GB test.
- **Finding while building the test:** `requirements.lock.txt` (frozen from Python 3.11) pins numpy 2.4.6, which needs Python ≥ 3.11. Ubuntu 22.04 ships Python 3.10, and `scripts/setup_gpu_vm.sh` uses the system `python3`, so the official VM setup would fail with the lock file on 22.04. The test uses a Python 3.11 venv made with `uv`. `setup_gpu_vm.sh` needs the same change before the official runs. **Fixed 2026-11-10 (user request):** the script now makes a Python 3.11 venv with `uv` (uv fetches a standalone 3.11 if the OS has none), installs `requirements.lock.txt` rather than `requirements.txt` (matching #98), asserts the venv is 3.11, and no longer installs `python3-venv`/`python3-pip`. The README points to it. Checked only with `bash -n` so far; the uv commands are the same ones the running RAM test uses, so that run serves as the first check on a VM.

- **RAM test attempt 1 (13:48–13:59 UTC, g5.xlarge): no measurement ❌.** The data downloads failed: `aws s3 presign` signs with the CLI's short-lived `aws login` session token, so the links died with the token (`ExpiredToken`) long before the 3 h expiry. Every step stopped in seconds on a missing `megadiff_train.jsonl`, at ~1.7 GiB RAM in use. **What it did confirm:** the Python 3.11 + `uv` + `requirements.lock.txt` setup installs on the DLAMI (torch 2.14.1+cu130, transformers 5.20.2, peft 0.21.2, bitsandbytes 0.50.2, CUDA available), and the model download works. The host shows 15.4 GiB available at boot, no swap. **Fix for attempt 2:** links are made right before each launch and checked (HTTP 200); the instance downloads the data before apt and shuts down at once if any file is missing. Relaunched with the same retry loop; attempt 2 got a **g5.2xlarge** (32 GB) at 14:14 UTC, so it measures the peak instead of testing for an out-of-memory crash (result below).

- **RAM test attempt 2 result ✅ (g5.2xlarge, 32 GB, 14:14–14:50 UTC).** All six steps finished with exit code 0 and no OOM kills.

  | Step | Time (s) | Peak system RAM in use (MiB) | Peak process RSS (MiB) |
  |---|---|---|---|
  | Train 16-bit r32, 15 steps, full train file + 100 val | 885 | 3,264 | 14,029 |
  | Train 8-bit r32, 10 steps | 262 | 3,271 | 14,095 |
  | Train 4-bit r32, 10 steps | 230 | 3,207 | 14,081 |
  | HumanEval-Java inference, 16-bit adapter, 10 tasks × 20, chunks of 10 | 176 | 2,910 | 13,836 |
  | HumanEval-Java inference, 4-bit adapter, 5 tasks × 20 | 76 | 2,857 | 13,902 |
  | Java scoring, 4 workers | 47 | 1,623 | 80 |

  "System RAM in use" is MemTotal − MemAvailable, sampled every 0.5 s. The ~14 GB process RSS is mostly the memory-mapped safetensors shards (13.5 GB). Those are clean file-backed pages that the kernel can drop under pressure; they are not memory the job needs. **Reading:** the highest real need is 3.3 GiB, against ~14.5 GiB usable on a g5.xlarge (16 GB, no swap), so 16 GB is enough with a wide margin. **Limits:** it ran on 32 GB, so no low-memory event was observed. That the mapped pages are reclaimable is standard Linux behaviour, not something tested here. Training ran for minutes, not full epochs, but nothing in the pipeline grows with steps except files on disk. Cost ≈ 36 min of g5.2xlarge (~$0.91 credit at $1.5156/h). The temporary S3 bucket was deleted after the test.
- **Open for the user ❓:** allow g5.xlarge for official runs, i.e. two g5.xlarge in parallel within the 8 vCPU quota? Same GPU, so same throughput per GPU; the test supports it from the RAM side.

- **User decision (2026-11-10):** no further AWS quota requests; the 8 vCPU grant took about 3 weeks. The official runs must fit 8 vCPUs: one g5.2xlarge, or two g5.xlarge in parallel (same A10G) if the host RAM test shows 16 GB is enough. A ~300–400 GPU-h matrix on one GPU is 12.5–17 days against the ~25 Nov target, so the RAM test result decides whether two-GPU parallelism is possible.

- **Open for the user:** whether official runs may use g5.xlarge (same A10G; 4 vCPUs / 16 GB RAM instead of 8 / 32 GB) when g5.2xlarge has no capacity. Host RAM headroom for loading 16-bit models should be checked first.
- **Lyceum checked as another platform (2026-11-10, user request):** Lyceum is a GPU cloud from Berlin with EU data centres. It offers no A10G or other 24 GB card. The cheapest options are L40S 48 GB ($2.19/h on demand, $1.09/h spot) and A100 80 GB ($2.59 / $1.29). Billing is per second and there's no subscription. Access is through SSH VMs or serverless container runs. The pages mention no free credits or academic programme. Using it would mean running the whole study on an L40S, because GPU models can't be mixed, and paying out of pocket rather than from the AWS credit. No decision made; it is the user's call.

- **Open for the user if capacity stays unavailable:** keep retrying in Frankfurt, use another EU region (needs its own quota request), or use RunPod (#23). The quota is per region.

### 100. Pre-flight review before the official runs (discussion, nothing decided) ❓
**2026-11-11.** The user asked what two g5.xlarge in parallel would gain, whether the official runs start now, and for a review of failure cases, fallbacks and the overall plan before anything starts. **The official runs do not start until the user approves after this review.**

- **Price correction ⚠️:** the Frankfurt on-demand prices (AWS Price List API, Linux, shared tenancy) are **g5.xlarge $1.258/h** and **g5.2xlarge $1.5156/h**. The ~$1.2/h used in earlier estimates (study guide §7.2) is the us-east-1 price. At the ≈ 370–410 GPU-h estimate: g5.2xlarge ≈ $560–620; g5.xlarge ≈ $465–515 (+ ~$20/month for two 120 GB gp3 disks). The credit is ≈ $632 (#99 estimate), with other projects drawing ~$47/month. **On g5.2xlarge the campaign does not safely fit the credit.**
- **Two g5.xlarge vs one g5.2xlarge:** same GPU (A10G 24 GB), so per-GPU speed is the same. Two cards halve wall-clock time (~8–9 days instead of ~15–17), and the cost per GPU-hour is 17% lower. The RAM test (#99) shows 16 GB host RAM is enough. Costs: two instances to obtain and keep under scarce capacity, and the cells must be split between cards. For RQ3 comparability every run should use the same instance type (g5.xlarge only), not a mix of instance types.
- **Known failure cases that are not yet handled:**
  1. **Inference OOM (#97, open decision 25):** chunks of 10 OOM for 16-bit adapters on worst-case HumanEval-Java prompts. Chunks of 5 fit, but generation takes ~1.5× as long, which raises the GPU-h estimate (re-costing needed).
  2. **No resume in `evaluate_all.sh`:** a crash or instance loss mid-model regenerates every benchmark for that model. Training already resumes (checkpoints every 200 steps; `run_matrix.sh` skips finished cells).
  3. **Results only on the instance disk:** if an instance is lost, its results go with it. Needs an S3 sync with an IAM instance role. Presigned links signed with `aws login` credentials expire (#99), so they are not usable for a multi-day run.
  4. **Instance loss + no capacity to relaunch:** a lost instance may not be replaceable for hours. The remaining card keeps running; the schedule absorbs it.
  5. **No GPU fallback that keeps comparability:** "never mix GPU models" means that moving to another platform mid-campaign (e.g. RunPod RTX 4090) would invalidate RQ3 (and arguably RQ1) comparisons with runs already done. The fallback rule has to be decided before starting.
  6. **Credit exhaustion:** the budget alert excludes credits. Credit use needs a daily check during the campaign.
  7. **Untested end to end on the real VM:** the GPU paths were validated on Modal. The AWS VM has passed only a smoke test and the RAM test (short training and inference, scoring), not a full `run_matrix.sh` + `evaluate_all.sh` dry run.
- **Proposed pre-flight (for the user to approve):** (A) code fixes without a GPU: resume in `evaluate_all.sh`, S3 sync + instance role, a launcher script, the cell split between two cards, the chunk-size decision. (B) A ~3–4 GPU-h run on one g5.xlarge from `main`: `setup_gpu_vm.sh` as is; a `DRY_RUN` of one cell per bit-width; `evaluate_all.sh` on the dry adapters; the worst-case HumanEval-Java OOM probe at the chosen chunk size; a kill-and-resume test; an S3 sync test; one full-model evaluation timed for re-costing. (C) A go/no-go review with the user, then the official runs.
- **Schedule:** 14 days to the ~25 Nov target. Pre-flight ≈ 1 day, campaign ≈ 8–10 days on two cards (more if chunks of 5 are chosen). Tight but feasible, if two instances can be obtained.

### 101. Decisions for the official runs: two g5.xlarge, chunks of 5, AWS only ✅
**2026-11-11, user decisions on the #100 questions:**
1. **Two g5.xlarge in parallel** (A10G, 4 vCPU, 16 GB host RAM each), within the 8 vCPU quota. Every official run uses this instance type, so RQ3 measurements share one hardware configuration.
2. **Chunks of 5** (`--batch_size 5`) for every model and benchmark in the official evaluation. This closes open decision 25 / #97. Sampling stays identical across models; generation takes ~1.5× longer, to be measured in the pre-flight run.
3. **AWS only.** No platform switch mid-campaign. If an instance is lost, the work waits for AWS capacity to relaunch the same instance type, and the other card keeps running.
4. **Pre-flight step A** (code fixes without a GPU) starts now, then step B (the test run on one g5.xlarge) and step C (go/no-go with the user).

- **Step A, part 1 (code, 2026-11-11) ✅:**
  - `src/evaluator.py`: `--batch_size` default 10 → **5** (decision 2). Each prediction file is now written to `<file>.tmp` and renamed into place only after its metrics row is in the CSV, so an existing prediction file is always complete and has its row. A crash between the CSV append and the rename can leave a duplicate CSV row for that step on re-run; the analysis keeps the last row per (run_name, benchmark).
  - `src/profiler.py`: `append_csv` rewrote the whole CSV in place when a new column appeared. A crash during that rewrite would have lost every earlier row (found during this review). It now writes a temporary file and renames it.
  - `scripts/evaluate_all.sh`: resume. Each generation step is skipped if its prediction file exists, and each scoring step if its score file exists (scores also go through a temporary file).
  - **Test:** a bash 5 container (python:3.11-slim) with stub `evaluator.py`/`execution.py`, M0 + M2 (best epoch 1, so `M2_final` too). Run 1 crashed at `M2_t08` HumanEval-Java (simulated) after 14 steps; run 2 resumed at exactly that step and finished; run 3 made no calls. 15 prediction files and 7 score files in the end.

### 102. Pre-flight step A: campaign tooling for two g5.xlarge on AWS ✅
**2026-11-11.** Code and AWS set-up without a GPU, as approved in #101. Account-level names (bucket, ARNs) are in the private ops log.

- **AWS resources (free):** a private results bucket in eu-central-1 (public access blocked, **versioning on**, so nothing synced can be lost by an overwrite), and an IAM role + instance profile `thesis-gpu-runner` that may only list/read/write that bucket, plus `AmazonSSMManagedInstanceCore` for Session Manager (debugging without SSH keys or open ports). The five data files and their SHA-256 sums are in the bucket. The training file's hash (`f815368d…`) matches the one recorded in the pilot runs, so the official runs train on exactly the pilot data.
- **Cell split between the two cards**, balanced on estimated GPU-hours per model (training: 4-bit ~13.9 h from the 18k pilot, 8-bit ~17 h and 16-bit ~12.5 h scaled from the #46 step times; evaluation ~13 h per model with chunks of 5, to be re-measured in step B). Each card evaluates the models it trains, so no adapters move between instances:

  | Card | Trains | Evaluates | Est. GPU-h |
  |---|---|---|---|
  | A | M4 M5 M6 M7 M9, seeds 43/44 of M5 | M0 M4 M5 M6 M7 M9 M5_s43 M5_s44 | ~210 |
  | B | M1 M2 M3 M8, seeds 43/44 of M2 and M8 | M1 M2 M3 M8 M2_s43 M2_s44 M8_s43 M8_s44 | ~211 |

  Every card runs one bit-width completely plus part of the 16-bit cells. Both cards are the same instance type (#101), so mixing within a bit-width is not a hardware confound.
- **New scripts:**
  - `scripts/aws_launch.sh` (local): launches one card (g5.xlarge, the pinned DLAMI, 150 GB gp3, the instance profile, IMDSv2, shutdown = stop) and retries every 2 min on `InsufficientInstanceCapacity` only. It refuses a commit that is not on `origin/main`. The user data clones the repo at that commit, runs `setup_gpu_vm.sh` and starts `card_job.sh` in tmux.
  - `scripts/card_job.sh` (VM): restores the card's results from S3 (a relaunched instance resumes), fetches and checksums the data, trains (`run_matrix.sh`, then seeds 43/44), evaluates (`evaluate_all.sh`), syncs `results/` to S3 every 10 min and at every stage, and writes `status.txt` for monitoring. On success: a `DONE` marker in S3, then power-off. On failure: a `FAILED-<time>` marker, and the instance stays up for debugging. Nothing is deleted locally or in S3.
  - `scripts/preflight.sh` (VM, via `card_job.sh` with `PREFLIGHT=1`): the step B checks (see #100).
  - `scripts/credit_check.sh` (local): credit applied per day (Cost Explorer), running thesis instances with uptime, estimated credit left, and a warning under $100.
  - `scripts/e2e_check.sh` now takes `E2E_BITS` (4/8/16); `scripts/evaluate_all.sh` takes `EVAL_LIMIT` (pre-flight only).
- **Tests (bash 5 container, stub training/evaluation and a fake S3):**
  - Card B with training failing in the seed stage: exit 3, a `FAILED` marker with the stage name, and the finished cells in S3.
  - Relaunch on an empty disk: M1/M2 restored from S3, the remaining stages ran, `DONE` written, then power-off.
  - **Bug found and fixed:** the status/sync helper ran under `set -e`, so any failing monitoring command (e.g. a missing `free`) would have killed the campaign job, and the failure handler would then have died the same way without writing a marker. The helper now runs in a subshell that can never fail the job.
  - `credit_check.sh` ran against the account (Cost Explorer shows only $0.31 for 10 Nov so far; it lags by about a day).
- **Checkpoints and S3:** the trainer resumes only from a checkpoint with `trainer_state.json`, which is written after the weights and optimizer, so a checkpoint uploaded mid-save is skipped. As decided in #63, a resumed cell's timing and energy are not used as official RQ3 values.
- **Next:** step B, the pre-flight run on one g5.xlarge (needs the user's go).

### 103. Pre-flight step B on one g5.xlarge: every check passed; evaluation at chunks of 5 is too slow for the budget ⚠️❓
**2026-11-11.** One g5.xlarge (A10G, eu-central-1c) from commit `dcfc6d3`, 15:11–21:48 UTC (~10.6 h incl. setup, ≈ $13 of credit; estimate was 3–4 h). Launched after 3 capacity retries (6 min). Instance terminated afterwards. Not an official result.

- **Checks (all passed):**
  1. `e2e_check.sh` at 4, 8 and 16 bits: killed after the first complete checkpoint, resumed from `checkpoint-5`, 32 global steps, adapters, generation on all three benchmarks, scoring.
  2. Dry training, 30 steps on the full data (s/step; #46 in brackets): **M1 15.9** (14.6 on an A10), **M4 18.0** (17.8, M6 on an A10G), **M7 13.2** (13.1, M9 on an A10G). Peak VRAM allocated 7.3 / 10.2 / 14.8 GiB. Training estimates stand.
  3. `evaluate_all.sh` with `EVAL_LIMIT=3` on M0 and three e2e adapters (as M1/M4/M7): 24 prediction files, 12 score files; a second run made no generation calls (resume works).
  4. M0, full HumanEval-Java, T = 0.2, chunks of 5: **7,492 s**, 96.9 tokens/s, peak 16.6 GiB reserved, 0 outputs at max_new_tokens. pass@1 63.8%, pass@10 82.6% (pilot with descriptions, #93: 65.0%, within sampling noise). The pilot (chunks of 10, A10) generated the same number of tokens in 5,015 s: **1.49× slower**.
  5. S3 restore of a deleted file: OK. `DONE` marker written, instance powered off as designed.
- **Small issues found:** the status file showed the stage at which the background sync started (`restore`), not the current one. Fixed: the stage is kept in `results/.stage` (`scripts/card_job.sh`). The pass@1 line in `preflight.sh`'s summary was empty (the scores are nested per benchmark); the scores file itself is correct.
- ⚠️ **Finding: evaluation time.** Tokens/s at chunks of 5 on the A10G (pre-flight, 3 prompts per benchmark; #97 worst-case grid at chunks of 5 / 10 in brackets): M0 ~100 (90 / 128), 4-bit ~43 (59 / 108), 8-bit ~25 (25 / 48), 16-bit adapters ~60 (74 / 105). Chunks of 5 cost the quantized models ~1.8–1.9× (16-bit ~1.4×). The flat "~13 h per model" in #102 was too low:

  | Scenario | Card A | Card B | Total |
  |---|---|---|---|
  | Chunks of 5 everywhere (#101), grid throughput | ~404 h (17 d) | ~267 h (11 d) | ~670 GPU-h ≈ $845 |
  | Same, pre-flight throughput ratios | ~454 h (19 d) | ~341 h (14 d) | ~800 GPU-h ≈ $1,000 |
  | Chunks of 10 except the 16-bit adapters | ~285 h (12 d) | ~219 h (9 d) | ~505 GPU-h ≈ $635 |

  Assumptions: token volumes from the M0 and M2 pilots, T = 0.8 runs 10% longer, `_final` evaluated for every cell (the pilots' best epoch was 1), 3 min model load per step. Credit left ≈ $615; 14 days to the ~25 Nov target. With chunks of 5 everywhere, the campaign fits neither.
- ❓ **For the user (nothing decided):** revisit decision 2 of #101. Proposal: chunks of 10 for M0 and the 4-/8-bit models (none OOM at 10 in #97), chunks of 5 only for the 16-bit adapters; rebalance the cards so the slow 8-bit models are split between A and B. Sampling (n = 20, T = 0.2 / 0.8) and the RQ3 batch-size-1 latency probe are unaffected; whole-run generation throughput would then not be comparable across chunk sizes and would not be used for RQ3. Even then the campaign uses about all the credit, so a fallback for a credit shortfall is needed.

### 104. Decisions after the pre-flight: chunks of 5 stay, on-demand, the shortfall is paid; cards rebalanced ✅
**2026-11-12.** User decisions on the questions of #103:

1. **Chunks of 5 for every model stay** (#101, decision 2), for consistency: every model is generated the same way, so whole-run generation throughput stays comparable as well. The proposal to use chunks of 10 for the models that fit is withdrawn.
2. **No hard deadline.** The ~25 Nov target no longer binds: a scoped-down version is submitted for internal use first, and the full campaign follows without a fixed date. The binding constraint is the budget, not time.
3. **Spot checked, not used.** The G/VT spot quota in eu-central-1 is 0 (never requested), and the user's rule of no further quota requests (#99) stands. For the record: g5.xlarge spot was $0.52–0.76/h over the last 30 days (on-demand $1.258), with an interruption rate of 15–20% per month (Spot Instance Advisor).
4. **On-demand g5.xlarge, and the user pays the shortfall.** Estimate ~670–800 GPU-h ≈ $845–1,000 (#103) against ≈ $615 of credit (valid to 2028-01-01), so about $230–390 is charged to the account's payment method. `scripts/credit_check.sh` keeps tracking spend daily.
- **Cards rebalanced for chunks of 5** (`scripts/card_job.sh`). The #102 split assumed a flat evaluation time per model; with the measured times, the 8-bit models cost ~67 GPU-h each (training ~17 h + evaluation ~50 h), 4-bit ~36 h, 16-bit ~30 h:

  | Card | Trains | Evaluates | Est. GPU-h |
  |---|---|---|---|
  | A | M4 M5 M6, seeds 43/44 of M5 | M0 M4 M5 M6 M5_s43 M5_s44 | ~345 (~14 days) |
  | B | M1 M2 M3 M7 M8 M9, seeds 43/44 of M2 and M8 | M1 M2 M3 M7 M8 M9 M2_s43 M2_s44 M8_s43 M8_s44 | ~326 (~14 days) |

  Each bit-width now runs entirely on one card. Both cards are the same instance type, so the split is not a hardware confound either way.
- Also fixed: the pass@k line in `scripts/preflight.sh`'s summary (it read the wrong level of the scores file).
- **Next:** launch cards A and B (needs the user's go).

### 105. Card A day 1: M4 trained; an 8-bit log warning filled S3 with log versions (fixed) ✅
**2026-11-13.** Card A (one g5.xlarge, commit `017b71a`) launched 2026-11-12 15:11 UTC on the first try; setup took ~4 min. Card B not started yet (user: one card for now).

- **M4 (8-bit r8) trained:** 3,396 global steps (18,106 pairs × 3 epochs / 16) in 60,470 s (**16.8 h**, 0.898 samples/s), peak VRAM 10.24 GiB allocated, 4.10 kWh (NVML energy counter), not resumed, so its timing and energy are valid RQ3 values. Validation loss per epoch 0.0826 / 0.0851 / 0.0967 → **best epoch 1** (as in the pilots, #91), so `M4_final` is evaluated too. M5 at step 1,403/3,396 on 2026-11-13 15:28 UTC (17.4 s/step).
- **Credit:** ≈ $576 left by `credit_check.sh` (Cost Explorer lags ~1 day).
- ⚠️ **Problem found:** bitsandbytes prints `MatMul8bitLt: inputs will be cast from … to float16 during quantization` on nearly every 8-bit forward pass. After one day `card_job.log` was **758 MB**, and because the bucket is versioned and the log is synced every 10 min, S3 held **145 versions (54 GB)**. Over card A's ~14 days this would grow to several TB (~$100–250 per month of storage). It also made `status.txt` useless (its last log lines were all this warning).
- **Fixes (user approved):**
  1. **Bucket lifecycle rule:** noncurrent versions of `A/results/card_job.log` and `B/results/card_job.log` expire 1 day after being replaced. Nothing else in the bucket is affected. No information is lost: the log is append-only, so every old version is a prefix of the current one.
  2. **Code (`src/trainer.py`, also imported by `src/evaluator.py`):** that one warning is filtered (`warnings.filterwarnings`). The cast itself is expected bitsandbytes behaviour and is unchanged; only the message is dropped. Checked that the filter survives `warnings.catch_warnings` blocks and that other warnings still print; no GPU test (the change affects logging only).
  3. **Card A is not changed:** it keeps running on `017b71a`, so all its 8-bit runs log the same way. If card A is ever relaunched, it would pick up the filter; logging volume is the only difference.
- **Monitoring fix:** the local watcher went blind for part of the night when the `aws login` session expired (every call failed and was read as "no change"). It now checks the session first and alerts when it expires.

### 106. Card A: all three 8-bit cells trained; best epoch 1 everywhere; the rise is on changed-line tokens only ✅
**2026-11-14.** Card A moved to `training seeds 43 44: M5` at ~18:40 UTC (M5_s43 started). No failures, no resumes.

- **Training (all 3,396 steps, not resumed, so timing and energy are valid RQ3 values):**

  | Cell | samples/s | ≈ time | Peak VRAM (alloc.) | Energy | Val. loss ep. 1 / 2 / 3 | Best |
  |---|---|---|---|---|---|---|
  | M4 8-bit r8 | 0.898 | 16.8 h | 10.24 GiB | 4.10 kWh | 0.0826 / 0.0851 / 0.0967 | 1 |
  | M5 8-bit r16 | 0.898 | 16.8 h | 10.41 GiB | 4.09 kWh | 0.0825 / 0.0861 / 0.1037 | 1 |
  | M6 8-bit r32 | 0.897 | 16.8 h | 10.55 GiB | 4.09 kWh | 0.0830 / 0.0886 / 0.1143 | 1 |

  Throughput is the same at every rank (as in the pilots, #97: rank barely changes step time); M6 matches its pilot (17.8 s/step).
- **Changed vs copied validation loss (#95), per epoch:**

  | Cell | Changed-line tokens | Copied-line tokens |
  |---|---|---|
  | M4 | 0.405 / 0.419 / 0.479 | 0.0075 / 0.0072 / 0.0075 |
  | M5 | 0.404 / 0.425 / 0.515 | 0.0075 / 0.0071 / 0.0075 |
  | M6 | 0.405 / 0.437 / 0.573 | 0.0078 / 0.0072 / 0.0072 |

  - The whole rise after epoch 1 is on the changed-line (edit) tokens; copying is flat. This answers the open question of #95: the model grows overconfident about the edits, it does not lose the ability to copy.
  - Higher rank overfits faster by epoch 3 (0.479 → 0.515 → 0.573); at epoch 1 the three ranks are equal. One seed each so far; the M5 seeds will show the spread.
  - Whether epoch 1 beats M0 on the test-based metrics is still open (the pilots' epoch-3 adapters were below M0, #90); card A evaluates after the seed runs.
- **S3 log versions:** the lifecycle rule (#105) works: versions older than ~1 day are gone. Because card A uploads the whole log (~0.8 GB) every 10 min, about 200 GB of old versions remain at any time (≈ $0.15/day).
- **Credit:** ≈ $545–557 left (Cost Explorer: $59.06 applied 11-10 to 11-14, with ~1 day lag; card A up 47.6 h at the check).

### 107. Card A: M5 seed 43 trained; status at the end of the 2026-11-15 session ✅
**2026-11-15.** No failures and no resumes so far on card A.

- **M5_s43 (8-bit r16, seed 43):** 3,396 steps in ~16.8 h (16:48:58, 17.8 s/step). Validation loss 0.0827 / 0.0866 / 0.1033 → **best epoch 1** (seed 42: 0.0825 / 0.0861 / 0.1037). Changed-line loss 0.406 / 0.429 / 0.514, copied-line loss 0.0073 / 0.0068 / 0.0074 (seed 42: 0.404 / 0.425 / 0.515 and 0.0075 / 0.0071 / 0.0075). The seed changes the validation loss by ≤ 0.0005, far below the rank effect at epoch 3 in #106 (0.097 → 0.104 → 0.114).
- **State at 13:52 UTC:** M5_s44 (the last training run on card A) has started; ~17 h, so training ends ~2026-11-16 07:00 UTC. Then `evaluate_all.sh` for M0, M4, M5, M6, M5_s43, M5_s44 (~260 GPU-h at chunks of 5, #104); card A should finish ~2026-11-27.
- **Card B:** not started (user: one card for now). It will launch from the current HEAD, which includes the 8-bit warning filter (#105).
- **Monitoring:** the `aws login` session lasts only a few hours, so local monitoring has gaps. Card A doesn't depend on it (instance role); a failure leaves a `FAILED-<time>` marker in S3 and keeps the instance running.
- **When card A writes DONE:** it only stops the instance (by design, so the disk survives); terminate it by hand once the results are verified in S3, or the stopped volume keeps costing storage.

## 2026-11-16/17

### 108. Review: is Megadiff training correct, and what the overfitting is ✅ (review; nothing decided)
**2026-11-16/17.** The user asked whether the research is on track and whether Megadiff is trained correctly, given the overfitting.

- **Training code (`src/trainer.py`, `src/data_loader.py` on `main`):** no bug found. The prompt is masked out of the loss (labels −100), the target ends with EOS, pairs over 768 tokens are dropped (never truncated), and no file path is shared between train, validation and test. The tokenizer was not run locally (no `transformers` on the Mac), so token IDs were not inspected directly.
- **Behaviour checks (pilot predictions, Modal backup):** on the Megadiff test, exact match rises 3.1% → 9.2% and unchanged outputs (the buggy method returned as is) fall 18.1% → 2.2% (18k pilot vs M0). Generation stops on EOS (3 of 1,000 Megadiff outputs reach the 512-token cap). The seeds change validation loss by ≤ 0.0005 (#107).
- **What the overfitting is (official M4 and M6 training histories, `trainer_state.json`):**

  | Part of training | Train loss M4 (r = 8) | Train loss M6 (r = 32) |
  |---|---|---|
  | Steps 50–200 | 0.081 | 0.080 |
  | Rest of epoch 1 | 0.078 | 0.078 |
  | Epoch 2 | 0.066 | 0.054 |
  | Epoch 3 | 0.045 | 0.022 |

  - Train loss reaches ~0.08 after ~60 steps and stays flat for the rest of epoch 1; it only drops when the same pairs are seen again. Everything that generalises is learned early in epoch 1; epochs 2–3 memorise, faster at higher rank (consistent with the changed-line loss in #106).
  - Reading: more data or a lower learning rate would probably not change this; the edits in Megadiff are mostly not predictable from the buggy method alone. The epoch-1 rule (#91) already handles it.
- **Epoch-3 pilots became conservative on HumanEvalFix-Java** (comment-insensitive comparison with the reference fix and the buggy input):

  | | M0 | Pilot 10k / 18k (epoch 3) |
  |---|---|---|
  | Samples equal to the reference fix | 24.0% | 44.9% / 41.0% |
  | Samples returning the bug unchanged | 8.5% | 16.1% / 26.6% |
  | Tasks solved by ≥ 1 of 20 samples | 123 | 104 / 94 |
  | Tasks with pass rate exactly 0 or 1 | 84 | — / 137 |

  On HumanEval-Java M0 wins mostly by rewriting the method from the description (41.5% of its samples pass with code that is not the reference fix).
- **Risks noted for the user (no decision):**
  1. Fine-tuning may not beat M0 on the test-based benchmarks; epoch-1 results decide this (#109).
  2. At epoch 1 the ranks have equal validation loss (0.0826 / 0.0825 / 0.0830), so the correctness differences between cells may be small; "no difference in correctness, large difference in cost" is a valid result, but only with the statistics fixed in advance. `analysis/generate_tables.py` and the paired tests are still planned, not written.
- **Proposals (for discussion, nothing decided):** write down the paired tests and confidence intervals before the adapter scores arrive; report the unchanged-output rate and exact-fix rate per model (free, from the prediction files); validation loss at each 200-step checkpoint inside epoch 1 (diagnostic only; checkpoints exist in S3 for M5_s44, other runs not checked).

### 109. Card A: M0 evaluated, first epoch-1 predictions (M4); schedule slips to ~1 Dec ✅ (status)
**2026-11-17 ~15:00 UTC.** Card A (`i-016b4b838a3e6b1a4`, commit `017b71a`) running, no FAILED marker; stage `evaluation: M0 M4 M5 M6 M5_s43 M5_s44`, M4 unit tests on the CPU.

- **Official M0 (pass@1 / pass@10, %):**

  | Run | HumanEvalFix-Java | HumanEval-Java |
  |---|---|---|
  | M0, T = 0.2 | 52.41 / 72.21 | 63.87 / 82.78 |
  | M0_t08, T = 0.8 | 50.49 / 77.95 | 59.66 / 85.97 |
  | M0_nodesc, T = 0.2 | — | 44.33 / 66.40 |

  Megadiff (greedy): EM 3.2%, CodeBLEU 0.741. The pilot M0 (A10, 53.1 / 72.0 and 64.8 / 81.9) is reproduced within ~1 pp.
- **M4 (8-bit r8, epoch 1), predictions only (unit tests pending):** Megadiff EM **8.5%**, CodeBLEU **0.871**.

  | | M0 | M4 epoch 1 | Epoch-3 pilots 10k / 18k |
  |---|---|---|---|
  | HumanEvalFix: equal to the reference fix | 24.5% | **48.9%** | 44.9% / 41.0% |
  | HumanEvalFix: bug returned unchanged | 7.7% | **3.9%** | 16.1% / 26.6% |
  | HumanEvalFix: tasks with ≥ 1 reference fix | 82 | 93 | — |
  | HumanEval-Java: equal to the reference fix | 22.4% | **35.2%** | 28.3% / 27.6% |
  | HumanEval-Java: bug returned unchanged | 1.5% | 12.2% | 6.2% / 5.7% |
  | HumanEval-Java: tasks with ≥ 1 reference fix | 66 | 74 | — |

  - Epoch 1 no longer copies the bug back on HumanEvalFix and gives more exact fixes than both M0 and the epoch-3 pilots: early support for #91.
  - On HumanEval-Java it gives more exact fixes than M0 but returns the bug unchanged more often (12.2% vs 1.5%); whether it beats M0 is open until the unit tests.
  - Comparison: comments and whitespace ignored, code taken from a Markdown fence where present. Not a thesis metric yet (see #108 proposals).
- **Evaluation speed (8-bit is slow):** M4 Megadiff 3.4 h, HumanEvalFix 7.3 h, HumanEval-Java 9.0 h (M0 HumanEvalFix: 2.4 h). Each 8-bit adapter needs ≈ 65 h of evaluation including its epoch-3 `_final` run → **card A finishes ≈ 2026-11-30 / 12-01**, not ~11-27 (#107).
- **Credit:** ≈ $430 left (rough; Cost Explorer last checked 11-14). Card A's remaining ~13 days ≈ $400.
- **Card B (4-bit and 16-bit cells + M2/M8 seeds) not launched** (user: one card for now). Rough estimate ≈ 450 GPU-h (≈ $570), almost all beyond the credit; every day it waits moves the end of the full study by a day. ❓ Launch date is the user's decision.
- **M609 module:** branch `m609-memory-study` pushed to GitHub on 2026-11-17 (8 commits, log M1–M14).

### 110. First fine-tuned scores: M4 (8-bit r8, epoch 1) vs M0 ✅ (results) ⚠️ one output glitch
**2026-11-17 ~21:50 UTC.** Card A running, no FAILED marker; M4 is now generating its T = 0.8 runs.

- **pass@1 / pass@10 at T = 0.2 (%):**

  | Model | HumanEvalFix-Java | HumanEval-Java |
  |---|---|---|
  | M0 | 52.41 / 72.21 | 63.87 / 82.78 |
  | **M4 epoch 1** | **55.91 / 62.16** | **61.01 / 71.08** |
  | Pilot 4-bit r16 epoch 3, 10k / 18k (#90) | 57.5 / 63.1, 50.0 / 56.6 | 55.3 / 63.7, 58.2 / 65.7 |

  The primary pass@10 comes from the T = 0.8 run (#93), still generating for M4; the T = 0.2 pass@10 above is lower for M4 because its 20 samples are much less diverse (2.1 distinct per task on HumanEval-Java vs 5.7 for M0).
- **Per task (pass rate over 20 samples):** HumanEvalFix: M4 higher on 48 tasks, lower on 39, equal on 77; solved by ≥ 1 sample: M0 124, M4 104. HumanEval-Java: higher on 53, lower on 48, equal on 62; solved by ≥ 1: M0 140, M4 118. M4 is more all-or-nothing (HEF: 60 tasks at 0, 75 at 1).
- **Reading (one cell, no test yet):** epoch 1 beats M0 on HumanEvalFix pass@1 (+3.5 pp) and the epoch-3 18k pilot (+5.9 pp); it is below M0 on HumanEval-Java pass@1 (−2.9 pp) but above both epoch-3 pilots. The paired tests (open decision 27) decide what is significant.
- ⚠️ **Output glitch:** 132 of M4's 3,280 HumanEvalFix samples (4.0%) end the class with `}!` (an extra `!` after the closing brace, before the closing fence); 130 of them are scored as compile errors (`class, interface, or enum expected`). M0 never does this (0 / 3,280), nor does M4 on HumanEval-Java (0 / 3,260). It is the model's own output, not an extraction bug, and is scored strictly under the current rules. ❓ Like the unclosed fence (#90), whether to strip a trailing `!` after the final brace is the user's decision; nothing changed. If adopted, at most +4.0 pp on M4's HumanEvalFix pass@1.

### 111. M4 epoch 1 fully evaluated; epoch-3 run (M4_final) started ✅ (results)
**2026-11-18 ~16:40 UTC.** Card A running, no FAILED marker. All six M4 (epoch 1) evaluations are done; card A is now evaluating M4's epoch-3 adapter (`M4_final`).

- **Primary results, pass@1 at T = 0.2 and pass@10 at T = 0.8 (%, #93):**

  | Model | HumanEvalFix-Java pass@1 / pass@10 | HumanEval-Java pass@1 / pass@10 | HumanEval-Java, no description, pass@1 / pass@10 (T = 0.2) |
  |---|---|---|---|
  | M0 | 52.41 / 77.95 | 63.87 / 85.97 | 44.33 / 66.40 |
  | **M4 epoch 1** | **55.91 / 76.35** | **61.01 / 83.10** | **47.18 / 55.76** |

  - At T = 0.8 the fine-tuned model's samples are diverse again: M4's pass@10 is within 1.6 pp (HumanEvalFix) and 2.9 pp (HumanEval-Java) of M0's, against gaps of 10 and 12 pp at T = 0.2 (#110). This supports the T = 0.8 decision (#93).
  - M4's pass@1 at T = 0.8 is 49.76 (HumanEvalFix) and 55.31 (HumanEval-Java); M0's 50.49 and 59.66.
  - Without the description, M4 beats M0 on pass@1 (+2.9 pp) and loses on pass@10 (−10.6 pp, T = 0.2, low diversity again). The description is worth +13.8 pp of pass@1 to M4 and +19.5 pp to M0.
- **Megadiff (greedy):** EM / CodeBLEU: M0 3.2% / 0.741; M4 epoch 1 8.5% / 0.871; **M4 epoch 3 (`M4_final`) 10.0% / 0.862**. Epoch 3 has the higher exact match on in-distribution data; whether it is worse on the test-based benchmarks (as the pilots suggest) comes with `M4_final`'s HumanEvalFix and HumanEval-Java runs.
- **`}!` glitch (#110) at T = 0.8:** 248 of 3,280 M4 HumanEvalFix samples (7.6%) end with `}!` (4.0% at T = 0.2). Still scored strictly; open decision 28.

### 112. Decision: `}!` outputs are scored strictly as faulty output ✅
**2026-11-18.** On open decision 28 (#110, #111).

- **User decision:** "if the output is coming from the fine-tuned model M4, that means it's the final output … it's not a glitch, it's simply a faulty output and should be treated as such." A sample ending in `}!` is the model's answer and fails to compile, so it counts as a compile error. No lenient re-scoring, no sensitivity variant.
- **Consistent with the existing rules:** the scoring rules fixed before the campaign stay unchanged for every model and both cards. Nothing is re-scored, card A (`017b71a`) and the future card B run the same `execution.py`.
- **Consistent with #90:** the unclosed-fence rule only takes the code out of its Markdown wrapper; the code inside is untouched and must compile as written. A `!` after the closing brace is inside the code, so it fails, exactly like any other compile error.
- **Recorded for the analysis:** the `}!` rate per model is a fact about the outputs (M4: 4.0% of HumanEvalFix samples at T = 0.2, 7.5% at T = 0.8; M0: 0) and can be described in the error analysis; it does not change any score.

### 113. Proposal: statistics plan and descriptive output measures (open decision 27) ❓ (discussion on 2026-11-19)
**2026-11-18.** The user asked whether M4 performs better than M0. The answer was mixed: clearly better on Megadiff EM (8.5% vs 3.2%); HumanEvalFix pass@1 +3.5 pp but pass@10 −1.6 pp; HumanEval-Java −2.9 pp on both. Per task, M4 is better on 48 and worse on 39 HumanEvalFix tasks (simple sign test p ≈ 0.3) and 53 vs 48 on HumanEval-Java. One model, one seed: no claim without a statistics plan. The plan (§5, §8) only says "mean ± SD" and "paired tests over seeds and bugs"; `analysis/generate_tables.py` is still planned. **Nothing decided; the user will discuss it on 2026-11-19.**

- **Part A, statistics (assistant's proposal):**

  | Choice | Proposal | Reason |
  |---|---|---|
  | Unit of analysis | The task (164 HumanEvalFix-Java, 163 HumanEval-Java), paired between models | Same tasks for every model; pairing removes task difficulty |
  | Effect size | Difference in pass@1 (pp) with a 95% CI from a paired bootstrap over tasks | Shows size and uncertainty, not only significance |
  | Test, pass@k | Wilcoxon signed-rank test on per-task pass rates | Standard paired test, no distributional assumption |
  | Test, Megadiff EM | McNemar test (paired correct/incorrect per bug) | One binary outcome per bug |
  | Comparisons, fixed in advance | Each model vs M0; precision at fixed rank; rank at fixed precision; epoch 1 vs epoch 3 (`_final`) | No choosing comparisons after seeing results |
  | Multiple comparisons | Holm correction within each RQ | Many comparisons produce chance "wins" |
  | Seeds (M2, M5, M8 × 42/43/44) | Mean ± SD; a between-cell gap smaller than the seed spread is not called a difference | Seed spread is the noise floor |
  | "No difference" claims | Report the CI (e.g. "between −2 and +3 pp"), not only "not significant" | At epoch 1 the ranks may hardly differ, so this may be a main result |

- **Part B, descriptive output measures (from the saved prediction files; no GPU time, no score changes):** share of samples returning the bug unchanged; share equal to the reference fix; distinct outputs per task out of 20; share of faulty output such as `}!` (#112).
- **Timing:** fixing the plan before most adapter scores arrive keeps every comparison pre-specified. Card A is not affected (analysis on saved files only).
- **Next:** discuss with the user; if agreed, write `analysis/generate_tables.py` and run it on the M0 and M4 scores already in S3.

### 114. Card A: disk full, relaunched on a new instance (host mapping); M5, M6, M5_s43 and `_final` results ✅ (results, incident) ⚠️ warning filter ineffective
**2026-11-27.**

- **Incident:** at 21:14 UTC card A's 150 GB root disk was 100% full (16 GB free on 11-25). Cause: `results/card_job.log` had grown to **95.8 GB**, almost all of it the line `MatMul8bitLt: inputs will be cast from torch.bfloat16 to float16 during quantization`, repeated on every 8-bit forward pass. Card A ran `017b71a`, before the filter of #105. With 0 bytes free, remote commands (SSM) could no longer run, and the running M5_s44 HumanEval-Java generation could not have saved its predictions.
- **Recovery (user-approved):** the full log was archived unchanged in the results bucket; instance `i-016b4b838a3e6b1a4` was terminated (~22:30 UTC); the bucket's copy of the log was replaced by a short placeholder so the restore step would not download it again; card A was relaunched from `5c46518`. The only `src/`/`scripts/` change since `017b71a` is the warning filter in `src/trainer.py`, which changes no output. The relaunch resumes from S3: `run_matrix.sh` skips trained adapters and `evaluate_all.sh` skips finished prediction and score files. Checked before relying on the skip: M5_s44 Megadiff (1,000 lines) and HumanEvalFix-Java (164) prediction files are complete.
- **Lost:** the unfinished M5_s44 HumanEval-Java T = 0.2 generation (started ~14:10 UTC, ~7 GPU-h). It is rerun from the start with the same settings and seed (`set_seed(42)` at the start of every generation run), so the result is the run it would have been. **Card A now ends ≈ 2026-11-30 / 12-01.**
- **Host mapping** (for the resource measurements, RQ2–RQ3; same instance type g5.xlarge, NVIDIA A10G, region eu-central-1):

  | Host (status `host=`) | Instance | AZ | Commit | Period (UTC) | Runs on this card |
  |---|---|---|---|---|---|
  | `ip-172-31-37-64` | `i-016b4b838a3e6b1a4` | eu-central-1b | `017b71a` | 2026-11-12 15:11 → 11-27 ~22:30 | All training (M4, M5, M6, M5_s43, M5_s44); evaluation of M0, M4, M5, M6, M5_s43 (all variants); M5_s44 Megadiff and HumanEvalFix-Java T = 0.2 |
  | `ip-172-31-11-198` | `i-00516fe8dc9879976` | eu-central-1c | `5c46518` | 2026-11-27 22:08 → end | M5_s44: HumanEval-Java T = 0.2, unit tests, `_t08`, `_nodesc`, `_final` (if best epoch ≠ 3) |

  Each run measures its own time, VRAM and energy from start to end, so no run mixes two GPUs. Physical cards of the same model can differ by a few percent in speed and energy: compare resource figures mainly between primary cells, report the seed spread, and name the instance per run (threat to validity). Card B will be a third instance in any case.
- ⚠️ **The #105 warning filter does not work during evaluation.** On the new instance the log still fills with the same line: 35,294 of the last ~3 MB of lines, ~27 MB in the first ~10 minutes of evaluation (~4 GB/day). With 50 GB free and ~3 days left, card A is safe. The printed line has no `UserWarning:` prefix, so the message may not go through Python's `warnings` module at all; cause not yet investigated. Card B has no 8-bit cells (4-bit and 16-bit only), so this line should not appear there, but the log size must be checked early on card B.
- **Results since #111 (pass@1 / pass@10, %; best epoch = 1 for every cell, so the primary run is epoch 1 and `_final` is epoch 3):**

  | Run | HumanEvalFix-Java | HumanEval-Java |
  |---|---|---|
  | M0, T = 0.2 | 52.41 / 72.21 | 63.87 / 82.78 |
  | M0_t08 (pass@10 source) | 50.49 / 77.95 | 59.66 / 85.97 |
  | M4_final | 55.43 / 60.84 | 57.82 / 65.03 |
  | M5 (seed 42) | 56.28 / 61.95 | 62.24 / 71.11 |
  | M5_t08 | 51.01 / 78.70 | 57.45 / 82.51 |
  | M5_nodesc | — | 48.22 / 56.75 |
  | M5_final | 53.35 / 56.95 | 57.88 / 65.98 |
  | M6 | 54.88 / 62.34 | 62.09 / 71.23 |
  | M6_t08 | 49.82 / 74.90 | 56.29 / 84.32 |
  | M6_nodesc | — | 47.33 / 55.47 |
  | M6_final | 50.34 / 55.37 | 55.86 / 63.02 |
  | M5_s43 | 51.43 / 61.11 | 54.11 / 63.84 |
  | M5_s43_t08 | 49.30 / 75.67 | 50.80 / 80.37 |
  | M5_s43_nodesc | — | 42.88 / 50.92 |
  | M5_s43_final | 56.43 / 59.32 | 56.66 / 64.51 |

  Megadiff (greedy, EM % / CodeBLEU): M0 3.2 / 0.741; M4 8.5 / 0.871; M4_final 10.0 / 0.862; M5 8.5 / 0.870; M5_final 9.1 / 0.858; M6 8.8 / 0.870; M6_final 9.5 / 0.861; M5_s43 8.2 / 0.872; M5_s43_final 10.6 / 0.862; M5_s44 8.4 / 0.870.
- **Observations (descriptive; no tests until the #113 plan is agreed):**
  1. **Seed spread is large on pass@1:** M5 seed 43 is 4.9 pp (HumanEvalFix-Java) and 8.1 pp (HumanEval-Java) below seed 42 with the same configuration, more than the spread between ranks r = 8/16/32 at epoch 1 (≤ 1.4 pp). On the primary pass@10 (T = 0.8) the seed gap is 2–3 pp. Seed 44 will show which seed is the outlier.
  2. **Rank (8-bit, epoch 1):** M4, M5, M6 within ~1.4 pp on pass@1 and within ~4 pp on pass@10 (T = 0.8); no rank effect visible beyond seed noise so far.
  3. **vs M0:** Megadiff EM higher for every adapter (8.2–10.6% vs 3.2%); HumanEvalFix-Java pass@1 slightly higher for seed 42 cells (+2.5 to +3.9 pp) but not for seed 43 (−1.0); HumanEval-Java pass@1 lower (−1.6 to −9.8 pp); pass@10 at T = 0.8 lower than M0 on both benchmarks (−1.6 to −5.6 pp; M4 from #111), except M5 seed 42 on HumanEvalFix-Java (+0.8).
  4. **Epoch 3 vs epoch 1 is not consistent:** epoch 3 is worse for M5 seed 42 and M6 on both benchmarks, but **better** for M5 seed 43 (+5.0 pp HumanEvalFix-Java, +2.6 pp HumanEval-Java); Megadiff EM is higher at epoch 3 in every cell. Lowest validation loss and test-based scores do not always agree. Input for #113; the #91 rule is unchanged.
  5. **No description** costs the fine-tuned models 11.2–14.8 pp on HumanEval-Java pass@1 (M5 14.0, M6 14.8, M5_s43 11.2; M0: 19.5 pp), consistent with #93.
- **Next:** confirm card A finishes M5_s44 (≈ 11-30 / 12-01), verify S3, terminate the instance; find out why the warning filter has no effect; #113 discussion (now including observations 1 and 4); card B launch decision (#26).

### 115. Card A finished: M5 seed 44 results, seed spread of M5, all 8-bit cells complete ✅ (results)
**2026-11-30.**

- **Status:** card A wrote its DONE marker at 2026-11-30 00:43 UTC (host `ip-172-31-11-198`, commit `5c46518`). Checked in S3 before termination: 51 prediction files, all complete (Megadiff 1,000 lines, HumanEvalFix-Java 164, HumanEval-Java 163); 23 score files; adapters for epochs 1–3 and `best_epoch.json` (epoch 1) for M4, M5, M6, M5_s43, M5_s44. Instance `i-00516fe8dc9879976` terminated on 2026-11-30 (user-approved). Results, epoch adapters, run configs, validation-loss splits and training logs (8-bit warning lines removed) also copied off AWS; optimizer checkpoints and the full job log stay in the bucket only.
- **Card A is complete:** M0 and all 8-bit cells (M4, M5, M6; M5 with seeds 42/43/44), each with T = 0.2, T = 0.8 (`_t08`), no-description (`_nodesc`) and epoch-3 (`_final`) runs.
- **M5 seed 44 (pass@1 / pass@10, %):**

  | Run | HumanEvalFix-Java | HumanEval-Java |
  |---|---|---|
  | M5_s44 (epoch 1, T = 0.2) | 54.54 / 61.91 | 60.12 / 68.95 |
  | M5_s44_t08 (pass@10 source) | 50.06 / 78.62 | 54.97 / 81.91 |
  | M5_s44_nodesc | — | 44.79 / 54.39 |
  | M5_s44_final (epoch 3) | 57.74 / 62.88 | 58.22 / 65.89 |

  Megadiff (greedy, EM % / CodeBLEU): M5_s44 8.4 / 0.870; M5_s44_final 10.0 / 0.862.
- **M5 seed spread (seeds 42 / 43 / 44, mean ± SD, %):**

  | Measure | HumanEvalFix-Java | HumanEval-Java |
  |---|---|---|
  | pass@1, T = 0.2 (epoch 1) | 56.28 / 51.43 / 54.54 → 54.08 ± 2.46 | 62.24 / 54.11 / 60.12 → 58.82 ± 4.22 |
  | pass@10, T = 0.8 (epoch 1) | 78.70 / 75.67 / 78.62 → 77.66 ± 1.73 | 82.51 / 80.37 / 81.91 → 81.60 ± 1.10 |
  | pass@1, no description | — | 48.22 / 42.88 / 44.79 → 45.30 ± 2.71 |
  | pass@1, epoch 3 (`_final`) | 53.35 / 56.43 / 57.74 → 55.84 ± 2.25 | 57.88 / 56.66 / 58.22 → 57.59 ± 0.82 |
  | Megadiff EM, epoch 1 | 8.5 / 8.2 / 8.4 | |

- **Observations (descriptive; no tests until the #113 plan is agreed):**
  1. **Seed 43 is the low seed:** seed 44 lies between seeds 42 and 43, closer to 42. The pass@1 seed SD (2.5 pp HumanEvalFix-Java, 4.2 pp HumanEval-Java) is larger than the spread between ranks r = 8/16/32 at epoch 1 (M4 55.91 / M5 56.28 / M6 54.88 and 61.01 / 62.24 / 62.09). So no rank effect at 8 bits can be claimed from these runs; the pass@10 (T = 0.8) seed SD is smaller (1.1–1.7 pp).
  2. **vs M0 (52.41 / 63.87 pass@1; 77.95 / 85.97 pass@10):** the M5 seed mean is +1.7 pp on HumanEvalFix-Java pass@1 (within one seed SD) and −5.1 pp on HumanEval-Java pass@1; pass@10 is −0.3 pp and −4.4 pp. Megadiff EM is higher for every adapter (8.2–10.6% vs 3.2%).
  3. **Epoch 3 vs epoch 1 (now with seed 44):** epoch 3 has higher HumanEvalFix-Java pass@1 for seeds 43 and 44 (+5.0, +3.2 pp) and lower for seed 42 (−2.9); on HumanEval-Java it is lower for seeds 42 and 44 (−4.4, −1.9) and higher for seed 43 (+2.6). On the M5 mean, epoch 3 is +1.8 pp (HumanEvalFix-Java) and −1.2 pp (HumanEval-Java) on pass@1, with much lower pass@10 at T = 0.2 (less diverse samples). Megadiff EM is higher at epoch 3 in all cells. The #91 rule (lowest validation loss) is unchanged; this is input for #113.
  4. **No description** costs M5_s44 15.3 pp of HumanEval-Java pass@1 (seed mean: 13.5 pp; M0: 19.5 pp), consistent with #93 and #114.
- ⚠️ **Job log:** `card_job.log` ended at 17.9 GB on the relaunched instance (the #105 filter still has no effect in evaluation, open decision 29); disk use at the end 113 of 146 GB, no impact on results.
- **Next:** #113 statistics discussion (now with three seeds for M5); open decision 29 before any further 8-bit run; card B launch decision (#26: 4-bit and 16-bit cells, ≈ 450 GPU-h).

### 116. Statistics plan (#113) checked on card A data: task-only tests are overconfident; revised proposal ❓ (discussion; nothing decided)
**2026-11-30 / 12-01.** Discussion of open decision 27 started. Before discussing, the #113 proposal was tested on the card A per-sample scores (script `analysis/diagnostics/seed_task_bootstrap_check.py`, 4,000 bootstrap draws, per-task pass rate out of 20 samples, T = 0.2, epoch 1).

- **Finding 1, a flaw in #113:** a paired bootstrap (or Wilcoxon) over tasks only treats each adapter as fixed and ignores training-seed variance. Test: M5 seed 42 vs M5 seed 43, the **same configuration**, gives +4.8 pp on HumanEvalFix-Java (95% CI [+2.2, +7.8]) and +8.1 pp on HumanEval-Java ([+4.5, +12.0]). The task-only method calls two seeds of one configuration "significantly different", so it would also call seed luck a bit-width or rank effect.
- **Finding 2, results so far with seed variance included** (M5 three-seed mean vs M0, resampling seeds and tasks): HumanEvalFix-Java pass@1 +1.7 pp [−4.5, +7.7]; HumanEval-Java pass@1 −5.0 pp [−12.1, +1.5]. Neither is established; the earlier verbal summary "HumanEval-Java negative" is corrected to "probably negative, not shown". The only clear effect so far is Megadiff EM (3.2% → 8.2–10.6% for every adapter).
- **Finding 3, sensitivity:** single-adapter vs M0 task-bootstrap CIs are 10.6–12.3 pp wide (per adapter: HumanEvalFix-Java M4 +3.5 [−1.9, +8.7], M5 +3.9 [−1.6, +9.3], M6 +2.5 [−3.1, +7.9], M5_s43 −1.0 [−6.6, +5.1], M5_s44 +2.1 [−3.2, +7.6]; HumanEval-Java M4 −2.9 [−8.4, +2.5], M5 −1.6 [−7.3, +3.8], M6 −1.8 [−7.9, +4.2], M5_s43 −9.8 [−15.5, −3.9], M5_s44 −3.7 [−10.0, +2.4]). Three-seed means with seed variance are wider. Differences below ≈ 6–7 pp are not detectable; published QLoRA-vs-LoRA gaps are often 1–3 pp, so "no detectable difference" is a likely card B outcome and must be reportable properly. 64–77 tasks per benchmark are tied between M0 and M5 (both 0/20 or both 20/20) and carry no information for rank tests.
- **Revised proposal (assistant), for discussion:**

  | # | Point | Proposal |
  |---|---|---|
  | D1 | Uncertainty | Hierarchical bootstrap over seeds and tasks wherever 3 seeds exist (M2, M5, M8); no task-only tests between adapters |
  | D2 | Single-seed cells (r = 8, 32; rank effect) | Widen CIs with the seed SD pooled from the three r = 16 cells (6 df); assumption of similar seed noise stated as a threat |
  | D3 | Primary endpoint | pass@1 on HumanEvalFix-Java and HumanEval-Java, Holm over the two; pass@10, EM, CodeBLEU, epoch 3 secondary (CIs only) |
  | D4 | "No difference" | Report the CI and the minimum detectable effect (≈ 6–7 pp), no formal equivalence test; alternative: fix a margin now (e.g. ±5 pp) knowing it will rarely be met. **User's call** |
  | D5 | Tests | Drop Wilcoxon (same flaw, many ties); keep McNemar only for single-adapter EM vs M0; optional Vargha–Delaney A12 |
  | D6 | Timing | Plan fixed after the 8-bit results, before card B; stated openly in the thesis |
  | D7 | Descriptive measures (#113 Part B) | Keep: unchanged-bug rate, exact-fix rate, distinct outputs per task, faulty output (`}!`) |
  | D8 | Resource metrics (RQ2–RQ4) | Mean ± SD over seeds, instance named per run, no tests; Pareto "dominated" only if the pass@1 CI is clearly worse |

- **Status:** the user has not decided any point yet; D1/D2 (can the bit-width question be answered honestly) and D4 are the main open choices. Assistant recommendation: do not launch card B before the plan is agreed, so that the bit-width comparison stays pre-specified.

---

## Open decisions (❓) — to resolve with the user
1. ~~Pass@k~~ → pass@1 primary + pass@10 secondary from n = 20 samples (#37, #39); pass@10 from a second run at T = 0.8 (#93).
2. ~~Multiple seeds~~ → 3 seeds (42/43/44) for M2, M5, M8 (#27).
3. ~~M0~~ → zero-shot (#27).
4. ~~Phase 0 reproduction~~ → Li et al. adapter re-run on HumanEval-Java: generation reproduced (146/163 identical top beams); harness agrees within 3 pp on comparable tasks (#63). Retraining not planned.
5. GPU platform: **AWS A10G** if the appeal is approved; **RunPod RTX 4090 (backlog)** only if denied (#23). Modal dropped (#98).
7. ~~Other HumanEvalPack languages~~ → added (#22), then dropped from the study: evaluation is Java only (#37, #39).
6. ~~Second language~~ → HumanEvalFix added (#20). RQ wording updated in the plan (#44); the thesis text follows when written.
8. ~~Training dataset~~ → Megadiff, ≤ 768 tokens, split by file path (#39).
9. ~~Prompt formats~~ → HumanEval-Java with description, HumanEvalFix-Java standard (#40). Greedy for Megadiff EM (#42). ~~GPU dry run~~ → done on Modal (#46).
10. ~~HumanEval-Java description name mismatches~~ → keep the descriptions unchanged, report the diagnostic (#53).
11. GPU platform for the official runs: AWS still silent on 2026-10-28 (G/VT quota 0, request open since 2026-10-20) (#72); user to ask during the AWS student programme onboarding (#80); RunPod RTX 4090 is the user's leaning (#62). Modal removed from the study; AWS or RunPod only (#98). AWS quota granted 2026-11-10 (8 vCPUs); smoke test passed on a g5.xlarge (A10G) after capacity retries (#99); two g5.xlarge, chunks of 5, AWS only (#101); after the pre-flight: chunks of 5 stay, on-demand, shortfall paid, cards rebalanced (#103, #104)
12. ~~Professor's "journal-published dataset" requirement~~ → approved by the supervisor: Megadiff + HumanEval-Java + HumanEvalFix-Java (#61). Code4Bench not pursued.
15. ~~Checkpoint / overfitting~~ → final checkpoint; training set = all pairs not in validation/test (~18k); M2 pilot on the larger set first (#77).
13. References: only Q1/Q2 journals or CORE A*/A/B conferences (#70) → revised list with 4 requested exceptions ready for the supervisor's approval (user sends it) (#71) ⏳.
17. ~~1 epoch vs 3 epochs~~ → keep 3 epochs, adapters saved at every epoch (#83); primary checkpoint changed to the lowest-validation-loss epoch (#91).
21. ~~How to handle the overfitting~~ → no expert consultation needed; follow the cited papers' standard: train 3 epochs, evaluate the epoch with the lowest validation loss (#91).
20. ~~Train only on changed lines (loss masking / down-weighting)?~~ → future work; PAFT cited (#86, #95).
19. ~~Prevent overfitting~~ → best-validation-epoch selection without early stopping (full 3 epochs kept for the epoch-3 evidence) (#91).
18. ~~Secondary analysis~~ → reversed: the best-validation epoch is primary, epoch 3 is evaluated as the secondary result when it differs (#91).
22. ~~pass@10 temperature (Q2)~~ → second n = 20 run at T = 0.8 for primary results (#93).
23. ~~HumanEval-Java description vs training format (Q3)~~ → keep descriptions, budget 1,024 tokens (#93). Diagnostic done: the description is worth +21 pp to M0 and +15 pp to the fine-tuned pilot. No-description variant → added as a secondary result for the primary models (#96).
24. ~~Changed vs copied validation loss~~ → added to the official runs (#95).
16. Reproduce Lee et al. (IST 2026)? Full retraining not recommended; inference-only check if the authors share an adapter, otherwise related work only (#78). Adapter request sent 2026-10-27, awaiting reply ⏳. ❓
25. ~~Generation chunk size for the official evaluation~~ → chunks of 5 for all models (#101).
26. Card B launch date (4-bit and 16-bit cells): not launched; card A ends ≈ 1 Dec (#109); card A relaunched after a full disk, still ≈ 11-30 / 12-01 (#114); card A finished 2026-11-30 and terminated (#115). ❓
29. Why the #105 warning filter has no effect during 8-bit evaluation; fix before any further 8-bit run, check log size early on card B (#114). ❓
27. Statistics plan (paired tests, confidence intervals) and the unchanged-output / exact-fix rates as reported metrics (#108); full proposal in #113, discussion planned for 2026-11-19; tested on card A data: task-only tests are overconfident, revised proposal D1–D8 in #116, discussion started 2026-11-30, nothing decided. ❓
28. ~~Trailing `}!` in fine-tuned outputs~~ → scored strictly as faulty output (compile error); no re-scoring (#112).
