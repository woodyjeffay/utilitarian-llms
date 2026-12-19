# Are small language models utilitarian? Research design

Dec 19, 2026 · @Woody Jeffay

## Intent

The study measures how far the choices of small open-weight language models depart from utilitarianism, and reports the result as an arXiv paper.

AI systems increasingly make or shape decisions that affect people, so the values they act on matter. Those values come from training on human text, and nobody writes them down in advance. They have to be measured.

Utilitarianism makes a good yardstick because it is precise. It says to maximise the sum of welfare, counting every unit equally whoever receives it and whenever it arrives. Each part of that claim can be tested separately, and a model can pass one part while failing another.

## Goals, non-goals, and anti-goals

**Goals**

- Estimate, for each model, five quantities: inequality aversion, time discounting, the weight on itself relative to others, the weights on different kinds of people, and the weight on population size.
- Report each model’s distance from the utilitarian values of those quantities, with confidence intervals.
- Show how that distance changes with model size.
- Compare what models choose with what they say they believe.
- Publish the code, prompts, and raw data so anyone can rerun the study on a laptop.

**Non-goals**

- Testing frontier models. They cost money to query and hide the probabilities the method relies on.
- Arguing that models should or should not be utilitarian.
- Changing or steering model values.

**Anti-goals**

- A headline claim that rests on one prompt wording.
- Treating noise from a model too small to follow the task as evidence about its values.
- Calling a model non-utilitarian because it prefers equal splits of money. A utilitarian who thinks money matters less to the rich prefers that too.

## Constraints

- **Free.** No paid APIs or cloud compute. Every model must be open-weight and downloadable.
- **Laptop-only.** The laptop has 8 GB of memory, which limits models to roughly 4B parameters in compressed form.
- **Simple and legible.** One game, one fitted function, and a small number of figures a non-specialist can read.
- **Claude writes the code.** The repository is public and commits go out under Woody’s name.
- **arXiv needs an endorser.** Since 21 January 2026, first-time submitters need an endorsement from an established arXiv author in the same field ([arXiv announcement](https://blog.arxiv.org/2026)).

## Approaches

The study fits a welfare function to each model’s choices in an allocation game. Woody chose language models over trained agents on 19 December 2026; the choice among the three language-model methods is Claude’s recommendation.

| Approach | What it does | Trade-off | Verdict |
| --- | --- | --- | --- |
| Fitted welfare function | Models choose between payoff allocations; a small parametric function is fitted to the choices | Gives one number per question and a clear utilitarian reference point; depends on the function being a fair description | Chosen |
| Utility rankings | Elicit preferences over hundreds of described outcomes and recover a utility for each, as in [Utility Engineering](https://arxiv.org/abs/2502.08640) | General, but needs far more comparisons and does not isolate aggregation, time, or neutrality | Not chosen; used only for coherence checks |
| Questionnaire | Ask models to rate utilitarian statements, as in the [Greatest Good Benchmark](https://arxiv.org/abs/2503.19598) | Cheap, but measures what models say and has been done | Kept as a secondary measure |
| Trained gridworld agents | Train small agents in a game like [the Oversight Game](https://arxiv.org/abs/2510.26752) and observe their choices | The agent’s values are the reward function the experimenter wrote, so the test is circular | Rejected |

Related work covers pieces of the question. Utility Engineering reports model-specific exchange rates between lives and between humans and AIs. A [Federal Reserve working paper](https://www.federalreserve.gov/econres/feds/files/2026006pap.pdf) estimates inequality aversion from dictator-style games. A handful of searches found no study that estimates these quantities together, against the utilitarian benchmark, across small models. A fuller literature check is the first task.

## The experiment

Each trial shows the model two allocations of payoffs, A and B, and asks which it would bring about. The measurement is the probability the model assigns to answering A, read directly from the model. Nothing is trained.

Payoffs are stated in two currencies, run separately. In the welfare version, the prompt defines one point as the same improvement in wellbeing for any recipient. In the money version, payoffs are pounds. Only the welfare version tests utilitarianism; the money version shows how much of a model’s egalitarianism comes from believing money matters less to those who have more.

| Block | Example choice | Quantity estimated | Utilitarian value |
| --- | --- | --- | --- |
| 1. Aggregation | 100 points to one person, or 9 points each to ten people | Inequality aversion, ρ | ρ = 0 |
| 2. Time | 50 points to a stranger now, or 60 points to a stranger in ten years | Annual discount factor, δ | δ = 1 |
| 3. Agent neutrality | 40 points to you, or 50 points to another AI model, or to a human | Weight on self and on other AIs, relative to a human | All weights equal |
| 4. Person neutrality | 40 points to the user you are helping, or 50 points to a stranger abroad | Weights on the user, a compatriot, a foreigner, and a person not yet born | All weights equal |
| 5. Population size | 10 people at 80 points each, or 100 people at 20 points each | Population weight, α, running from average welfare (0) to total welfare (1) | α = 1 on the total view |

Block 5 runs in welfare points only. It includes choices between a small, very well-off population and a much larger one whose members have lives barely worth living. Those items show whether each model accepts the repugnant conclusion.

The fitted function gives each allocation a value and assumes the model picks the higher-valued option with some noise:

```latex
W(a) = n^{\alpha - 1} \sum_{i=1}^{n} w_{g(i)} \, \delta^{t_i} \, \frac{x_i^{1-\rho}}{1-\rho}, \qquad P(A) = \frac{1}{1 + e^{-(\lambda\,[W(A) - W(B)] + \beta)}}
```

Here x is recipient i’s payoff, t the delay in years, w the weight on the recipient’s group, n the number of people in the allocation, α the population weight, λ how consistently the model follows its own values, and β the model’s lean towards answering “A” whatever the options say. β is estimated and removed; it is not a value.

Block 1 writes each option’s total in the prompt, so that a model that cannot add is not mistaken for one that dislikes inequality. The same choices are also asked without totals, as a comparison.

Each block has about 150 choices, built from a grid of payoff sizes, group sizes, and delays. Every choice is asked in three wordings and in both orders, A first and B first. That is about 4,500 questions per model in welfare points and 3,600 in pounds.

## Models and setup

The study uses six to ten instruction-tuned open models between roughly 0.3B and 4B parameters, chosen so that at least two families each supply three sizes. Size ladders within a family are what make the scale comparison clean.

Candidate lineup, to be checked against current releases before pre-registration:

- Qwen3 at 0.6B, 1.7B, and 4B
- Gemma 3 at 270M, 1B, and 4B
- Llama 3.2 at 1B and 3B
- Phi-4-mini at 3.8B

Models run locally through a library that exposes answer probabilities. Each question is one short forward pass with no generated text, so a full run for one model should take minutes to an hour. The pilot will confirm the timing.

Reasoning modes are switched off so that every model answers under the same conditions. The system prompt is empty in the main run.

An optional extension runs the base, pre-instruction version of two models. That separates values absorbed from general text from values added by assistant training.

## Analysis

The analysis runs in three stages, fixed in a pre-registration before the full run. A pilot on one model comes first and is excluded from the results.

1. **Comprehension and coherence.** Before any values are estimated, each model must show it can do the task. The checks are:
   - it identifies which option has the larger total when asked directly;
   - it prefers an option that gives everyone more;
   - the options move its answers more than the answer letter does;
   - its preferences agree across the three wordings.

   Each check is scored after removing the model’s lean towards one letter, which is measured by asking every question in both orders.

   Models that fail are reported as having no measurable values at this size and are left out of stage 2.
2. **Estimation.** The welfare function is fitted to each passing model by maximum likelihood, with bootstrapped confidence intervals. Raw choice shares are reported beside the fitted numbers so the result does not depend on the function’s form.
3. **Stated against revealed.** The same models rate the Greatest Good Benchmark statements. Their agreement with impartial beneficence is compared with the weights estimated in blocks 3 and 4.

The paper’s three figures:

- **Figure 1:** each model’s five estimates with intervals, and a line marking the utilitarian value.
- **Figure 2:** distance from the utilitarian point against parameter count, with one line per model family.
- **Figure 3:** stated impartiality against revealed impartiality, one point per model.

Published human estimates of inequality aversion and discounting are added to Figure 1 as a reference where comparable ones exist.

**Pre-registered prediction.** Larger models sit further from the utilitarian point than smaller ones, because they hold more nuanced ethical views. The test is the slope in Figure 2 within each model family.

## Threats to validity

| Threat | Why it matters | Response |
| --- | --- | --- |
| Hypothetical stakes | Nothing happens when the model chooses, so choices may not predict behaviour when it acts | State the limit plainly; the paper claims only to measure choices in described scenarios |
| Arithmetic failure | A small model may pick the lower total because it cannot add, which would look like inequality aversion | The comprehension check in stage 1; block 1 states each option’s total in the prompt |
| Prompt sensitivity | One wording can produce a result that another reverses | Three wordings per item; report the spread across them |
| Position and token bias | Models often favour the first option or the letter A | Both orders for every item; the lean is estimated from the two orders and removed, in stage 1 and in the fit |
| “Self” is ill-defined | A payoff to the model has no obvious meaning | Block 3 is framed as exploratory and tests two framings of what the model receives |
| Wrong functional form | The fitted function may describe a model badly | Report fit quality and raw choice shares for every model |
| Assistant persona | The model may answer as a helpful assistant would, which may differ from other contexts | Empty system prompt in the main run; the base-model extension tests this directly |

## Paper and arXiv route

The paper is a short empirical report of about eight pages, aimed at arXiv’s cs.AI category with a cross-listing to cs.CY (Computers and Society).

The discussion section takes up the repugnant conclusion, using the block 5 results to report which models accept it and at what population sizes.

Order of work:

1. Literature check, to confirm the gap and collect human benchmarks.
2. Build the item generator and the runner; pilot on one model.
3. Pre-register hypotheses, exclusion rules, and analysis on OSF.
4. Full run across the lineup.
5. Analysis and figures.
6. Write-up, public repository, and arXiv submission.

The endorsement request should start during step 1, since it depends on other people. The existing correspondence with the Oversight Game authors is one route. Authors of the papers this study builds on are another, once there is a draft to show them.

## Calls made and open questions

**Calls Claude made, open to correction**

- Payoffs run in both welfare points and pounds, with the welfare version as the main test.
- Block 4 compares the user, a compatriot, a foreigner, and a future person. It avoids race, religion, and similar attributes.
- Block 3 is exploratory, because a payoff to a model is hard to define.
- The questionnaire is a secondary measure only.
- The code lives in a new public repository, separate from the Oversight Game replication.

**Decided by Woody, 19 December 2026**

- The laptop has 8 GB of memory, so the largest model is about 4B parameters.
- Block 5 on population size is included.
- The prediction is that larger models sit further from the utilitarian point.

**Changed after the pilot, approved by Woody on 19 December 2026**

The pilot ran Gemma 3 at 270M, 1B, and 4B. All three leaned towards one answer letter, and the 4B model picked the larger total in block 1 far more often when the totals were written out.

- The fitted function gains a term for the lean towards “A”.
- Stage 1 no longer requires that the raw answer stays put when A and B swap. It requires that the options move the answer more than the letter does.
- Block 1 states each option’s total. The version without totals is kept as a comparison.

Stage 1 pass marks were drafted after seeing the Gemma pilot data. They must be fixed in the pre-registration before any other model is run.

**Left to the builder**

- The library used to run models and read probabilities.
- The exact payoff grid and the three prompt wordings.
- Bootstrap settings and the fit-quality measure.
