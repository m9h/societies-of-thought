# Does reasoning work by simulating a "society of thought"?

A replication and stress-test of **"Reasoning Models Generate Societies of Thought"**
(Kim, Lai, Scherrer, Agüera y Arcas & Evans, Google / UChicago / Santa Fe Institute,
[arXiv:2601.10825](https://arxiv.org/abs/2601.10825), Jan 2026).

The paper ships **no code and no data**. Everything here is rebuilt from public artifacts.

---

## The claim we're testing

When a reasoning model like DeepSeek-R1 "thinks", its chain of thought reads like a
*conversation* — it asks itself questions, changes its mind, argues, and reconciles.
Instruction-tuned models (the same base model, different post-training) don't do this;
they produce one-sided monologue.

The paper says this dialogue **is the mechanism**: reasoning works *because* the model
simulates diverse internal voices that debate. Its evidence comes in two parts.

**Part A — descriptive (we don't dispute this).** Across 8,262 problems, R1's traces
contain far more question-asking, perspective-shifting, and disagreement than V3's, even
controlling for how long the traces are. The effect is large and holds at every model size.

**Part B — causal (this is what we test).** They find a single feature inside the model
that fires on conversational surprise markers — the "Oh!" feature — and *turn it up*.
Accuracy on a puzzle task **doubles**, 27.1% → 54.8%. They read this as: induce more
society-of-thought, get more reasoning.

**The gap:** Part B was only ever run on **one task** — Countdown, an arithmetic puzzle.
The benchmarks that make it look like a general result (GPQA, MATH) were only *observed*,
never intervened on.

---

## What we did

### Experiment 1 — Steering (the main result). ✅ Complete

Turn the "Oh!" feature up and down inside DeepSeek-R1-Distill-Llama-8B and measure
accuracy. Three things the paper didn't do:

1. **Sweep the strength** instead of using one setting. (The paper's setting is
   ambiguous enough to mean two different doses; both are on our ladder.)
2. **Run it on the paper's own benchmarks** — GPQA-Diamond and MATH-Hard — not just
   Countdown.
3. **Compare against matched control features.** The paper's controls weren't matched on
   how often a feature fires or how strongly, so "this is just a bigger poke" was never
   ruled out. Ours are matched on both.

**Result: the effect is a Countdown artifact.**

| | Countdown (paper's task) | MATH-Hard (paper's benchmark) |
|---|---|---|
| baseline | 24.0% *(paper: 27.1% — we reproduce)* | 62.0% |
| the paper's feature, turned up | **+10.0 pts** | **−22.0 pts** |

The same feature, at the same strength, **helps on Countdown and wrecks MATH**. Turn it up
further and the model degenerates into literal babble (*"cyclochoh! Wait, no, wait, no,
wait..."*).

And the paper's own mechanism story fails: steering **does** make the traces more dialogic
(self-interruptions +36%, contradictions and questions up) — and accuracy falls anyway.
**You can induce the society of thought and get a dumber model.**

Why? Countdown is a *search* puzzle — combine 3–4 numbers to hit a target. The way to win
is to try more candidate expressions. On a task like that, "poke the model into trying more
things" and "make the model reason better" are indistinguishable. On MATH you can't
brute-force your way to the answer, and the poke just makes it ramble.

→ **[Full findings, with all the numbers](results/steering/FINDINGS.md)**

### Experiment 2 — Reinforcement learning (Claim B). ✅ Run on the paper's config, n = 1 per arm

The other half of the paper, and the only part that touches *real* RL rather than a
pre-trained model. Take a base model (Qwen-2.5-3B), fine-tune it two ways over **identical
problems with identical correct answers**:

- **dialogue** — traces written as several experts talking it through
- **monologue** — the same solutions, written as one voice

Then run identical RL on both. The paper says the dialogue-primed model learns faster. If
true, the social account survives our steering result — the mechanism would be real but
*mislocated*: it emerges in training rather than living in a steerable feature.

**Result (Qwen-2.5-3B, 3 arms, 250 PPO steps, the paper's teacher and prompts):** dialogue
leads monologue by +0.04 through step 60, is caught by step 70, and finishes last — step-250
reward 0.653 (dialogue) vs 0.671 (monologue) vs 0.661 (un-primed baseline). We reproduce the
paper's one per-arm number (their step 40: 38 / 28; ours 37.7 / 30.4). The surviving variable
is *priming*, not *dialogue*. This is **one seed per arm**; the paper's headline is an
early-training gap, exactly where seed noise is largest, and a co-author has told us their
own result is seed-sensitive. Two more seeds are costed in `docs/ROADMAP.md`.

→ **[Full result](results/claimB/RESULT_faithful.md)**

### Experiment 3 — Does the "society" emerge under RL? (Fig. 4). ✅ Answered on the paper's config

The paper's Fig. 4: train a base model (Qwen-2.5-3B) with PPO on Countdown, rewarding
only correctness, and watch conversational behaviours and a persona count rise over
training. We ran it on the paper's configuration (seed 0, 250 steps, 0.10 → 0.70 accuracy)
and judged every trace with **the paper's own judge prompts, verbatim** (they are in the v1
supplement), under two judges, with chance-corrected agreement.

**Result: the paper's curves reproduce, and here is what they are counting.** Conflict of
perspectives rises ~1 → 9 per trace and the persona count 1.3 → 1.8 under both judges.
Judge-free, the same traces contain **no question marks**, "we" goes 100% → 0%, and the
second "persona" is always the `<think>`/`<answer>` split. A third rater reading the blind
sheet by the definitions' plain sense agrees with the judge at κ ≤ 0.07. That is a
reliability-without-validity result, not a non-replication — and it reversed our own earlier
reading, which is recorded with the three errors that produced it.

→ **[Full findings](results/emergence/FINDINGS.md)** (read §4.10–4.12 first) ·
[2,555 rollouts + verdicts on the Hub](https://huggingface.co/datasets/mhough/sot-fig4-countdown-ppo-rollouts) ·
[note to the authors](docs/note_to_authors.md) · [roadmap](docs/ROADMAP.md)

Tooling that came out of it, all test-first: `analysis/cross_judge.py` (re-judge a published
sample with any OpenAI-compatible or Anthropic model), `analysis/judge_agreement.py`
(κ, ICC(3,1), ρ; NaN on constants), `analysis/human_annotation.py` (blind annotation sheet
and scorer), `scripts/export_fig4_corpus.py` (the Hub export).

### Independent support: accuracy and "society" come apart

[Huot, Kaisers & Lapata (2026)](https://arxiv.org/abs/2607.09197) reach the same
dissociation from the opposite direction — between models rather than inside one. Routing
over a society of models, they argue, is judged almost entirely on accuracy, and that is
not enough: *"high task accuracy is compatible with ... a **redundant society**."* They
conclude that **"accuracy and meaningfulness can sharply diverge."**

Mirror images:

| | they show | we show |
|---|---|---|
| | high accuracy with a **fake** society | a **real** society with worse accuracy |
| level | between models (routing) | inside one model (steering) |

Both break the inference the paper depends on. It measures conversational behaviour and
accuracy *together*, on a task where both rise, and concludes the first causes the second.
You can have the accuracy without the society — and, as we show, the society without the
accuracy.

Their **Hierarchic Social Entropy** is also a judge-free alternative to the paper's
"perspective diversity" measure (an LLM-judge that *infers* the personas it then *scores*).
Applying it would test whether R1's internal voices are genuinely differentiated, or a
redundant society wearing dialogic clothes. We haven't done that; it's the obvious next step.

---

## The bugs worth knowing about

Six silent failures, none of which raised an error, each of which would have produced a
confident wrong answer. They're documented because **anyone replicating this paper will hit
them**:

1. **Neuronpedia lists the wrong hook point** for this SAE (`resid_pre`; it's actually
   `resid_post`). Replicate from the published metadata and you steer the wrong layer.
2. **The first token is an attention sink** (norm 466 vs 11 for everything else). Include
   it and every measurement is garbage.
3. **The activation function is JumpReLU, not ReLU.**
4. **Neuronpedia's activation scale is ~2.5× off the SAE's own** — size your steering from
   it and every intervention is 2.5× too weak.
5. **The model answers in LaTeX `\boxed{}`, not the `<answer>` tag the prompt demands.**
   Grading only the tag scored 74% of *correct* traces as unparseable and put our baseline
   at 5.5% instead of 24% — which looks exactly like "the paper doesn't reproduce."
6. **`truncated` measured the padded batch, not the sequence** — 96% "truncation" that was
   really 12%.

The lesson, and the reason for the test suite: *an unparseable answer must score **wrong**,
never be dropped.* Otherwise a degenerating model "improves" by shrinking its own
denominator.

---

## Running it

```bash
uv sync --group dev                 # CPU is fine for the tests and the analysis
uv run pytest -q                    # 441 tests, ~30 s, no GPU, no API key

./scripts/setup.sh                  # GPU box: uv venv + CUDA torch + deps

./scripts/run_stages.sh hook        # REQUIRED: resolve the hook point by reconstruction
./scripts/run_stages.sh calibrate   # REQUIRED: measure activation scales in OUR units
./scripts/run_stages.sh control     # the Countdown dose-response
./scripts/run_stages.sh main        # GPQA + MATH-Hard with matched controls

python -m rl.generate_sft           # dialogue/monologue SFT data (verified, matched)
python -m rl.train_grpo --arm baseline --seed 42     # Gate 2: does RL learn at all?

# Fig. 4 analysis, from the shipped log and judge cache (ANTHROPIC_API_KEY only for new verdicts)
python -m analysis.cross_judge --log results/emergence/fig4_s0_final.log --source validation \
    --primary claude-sonnet-5 --judges gemini/gemini-2.5-pro --cache results/emergence/judge_cache.jsonl
```

Stages are **gates**. If the Countdown control doesn't reproduce ~24%, the harness is
wrong and nothing downstream means anything — fix that first.

Needs one GPU with ≥20GB. **Don't run this on a unified-memory box** (DGX Spark): a GPU
over-allocation there starves the OS and takes the whole machine down, rather than just
killing your job. We learned that twice.

## Layout

```
sot/            steering: SAE loading, the hook, calibration, grading, the sweep
rl/             the RL half: SFT data generation, GRPO/PPO training, the LLM judge (paper's prompts)
analysis/       judge-free instruments (HSE), cross-judge agreement, emergence parsing, annotation
tests/          441 tests — graders, SAE maths, the hook, arm-matching, parsers, κ/ICC, judge backends
scripts/        staged runners, RunPod provisioning, run_status.sh, the Hub export
results/        findings per experiment (steering/, claimB/, emergence/, qwq/) + the Fig. 4 log and judge cache
docs/           ROADMAP, note to the authors, fidelity audit, literature review, dataset cards
HANDOFF.md      where every result stands, with the numbers — start here if you want to continue the work
```

## Provenance of the artifacts

- Model: `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` (MIT)
- SAEs: `OpenMOSS-Team/Llama-Scope-R1-Distill` (Apache-2.0) — the paper's is the
  `800M-Slimpajama-0-OpenR1-Math-220k/L15R` subdirectory
- Feature labels + firing stats: Neuronpedia's S3 export (GPT-4o-mini autointerp)
- GPQA: `fingertap/GPQA-Diamond` (the official one is gated) · MATH: `lighteval/MATH-Hard`
  · Countdown: `Jiayi-Pan/Countdown-Tasks-3to4`

## The caveat that applies to us *and* to the paper

`DeepSeek-R1-Distill-Llama-8B` **was never RL'd**. It's Llama-3.1-8B fine-tuned to *imitate*
R1's outputs. It's the only reasoning model with a public SAE, so it's what the paper used
and what we used.

Which means the field's mechanistic understanding of reasoning models currently rests on a
model that is an *impersonation* of one. Training an SAE on a genuinely RL'd reasoner
(QwQ-32B) is the obvious next step, and nobody has done it.

---

## Related

Part of one program — a controls-first, open-weights attempt to make the 2025–26 interpretability
claims checkable:

| repo | what |
|---|---|
| [spinning-up-in-mech-interp](https://github.com/m9h/spinning-up-in-mech-interp) | the **curriculum** — 8 rungs, 6 runnable on a laptop, each ending in its own null |
| [jacobian-lens](https://github.com/m9h/jacobian-lens) | the **research** — OLMo post-training ladder, metacognition, the Consciousness-Indicator Scorecard |
| [tri-lens](https://github.com/m9h/tri-lens) | do **three instruments agree** about the same activation? |
| [societies-of-thought](https://github.com/m9h/societies-of-thought) | the **adversarial replication** — rebuild a no-code/no-data paper, then try to break it |
| [controls-and-trajectories](https://github.com/m9h/controls-and-trajectories) | the **published datasets** — nulls and developmental trajectories |

This repo is the program's stress test: the paper ships nothing, so everything is rebuilt from
public artifacts and every claim is run against the control that could kill it. Three results have
been retracted or corrected here after exactly that treatment — see
`results/steering/RECHECK_length_and_filtering.md` and `results/qwq/FINDINGS.md`.

**Direct link to tri-lens.** Our open question is an instrument-agreement question: our diversity
nulls are nulls *for* Hierarchic Social Entropy, and HSE has never been run against the paper's own
LLM judge on shared inputs. If two instruments disagree about the same traces, that belongs
alongside the three-instrument study.

Datasets: [sot-priming-traces-dialogue-monologue](https://huggingface.co/datasets/mhough/sot-priming-traces-dialogue-monologue) (the corpus the paper does not ship);
[sot-fig4-countdown-ppo-rollouts](https://huggingface.co/datasets/mhough/sot-fig4-countdown-ppo-rollouts) (the 2,555 Fig. 4 rollouts with the paper-prompt verdicts).

## License

Code and analysis outputs: [Apache-2.0](LICENSE). The datasets on the Hub carry the same licence.
