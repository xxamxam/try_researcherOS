# Expand the literature review to address the research task, taking into account the sources already in the library.

2026-12-10 · Query `04e0143bd95e82fe` · 4 extraction workers · 4 selected papers · 6 supplementary sources · Independent Related Work review 92/100

## Scope

The supplied request contains no separate technical question. This review uses the M-LCB paper in the selected bibliography to give the request a research focus. **How can an online learner choose one self-learning expert to act while allocating up to M learning updates per round, and which mechanisms and guarantees transfer from budgeted observation, combinatorial semi-bandits, and online model selection?**

For this review, the supplied selection consists of four library papers. All four were checked against their full texts. Six additional primary works were consulted. The two requested glossary files were absent. The supplied glossary data contained no entries.

- `/Users/ilgam/my_files/study/1_asp/ai_research/tree/glossary.txt`
- `/Users/ilgam/my_files/study/1_asp/ai_research/tree/try_researcherOS/koi-structure/glossary.txt`

## Clusters

### Training and deployment of adaptive experts

The algorithm allocates learning updates across stateful experts and selects a single expert to supply the decision.

#### Managing Self-Learning Experts under Per-Round Budget Constraints

2026 · Ilgam Latypov, Alexandra Suvorikova, Alexey Kroshnin, Alexander Gasnikov, Yuriy Dorn · [Full text](https://arxiv.org/html/2510.22654v3)

**TLDR.** M-LCB builds confidence bounds from observed training losses and the experts’ known regret bounds, trains the M experts with the smallest lower bounds, and deploys a smoothed decision from the selected expert with the smallest upper bound.

**Ответ на вопрос.** The paper separates deployment from training: one expert supplies the deployed decision, up to M of K experts receive updates, and the realized loss of each expert selected for training must be available even when that expert is not deployed. Under i.i.d. outcomes, losses bounded in [0,1], and known anytime expert regret bounds of order n^α up to logarithmic factors after n updates, M-LCB achieves anytime high-probability regret of order √(KT/M) + (K/M)^(1−α)T^α up to logarithmic factors, measured against T times the lowest expected loss attainable by a fixed decision in any expert’s class. The same allocation rule extends to a multiple-play benchmark against the best M experts by their optimal expected losses, while transfer to settings with only deployed-action feedback would require estimation whose formal analysis the paper leaves open.

**Цитаты.**

> Experts update their internal parameters based solely on their own prediction loss
>
> — This identifies the feedback used for each expert’s update. The protocol separately specifies that the loss must be available for every expert selected for training, including those whose advice is not deployed. (§2.1, third paragraph, immediately before the protocol box)

### Budgeted feedback for fixed arms or experts

The learner incurs the outcome of one choice and can acquire a wider set of losses or rewards under a query cap or a cost.

#### Multi-armed Bandit with Additional Observations

2018 · Donggyu Yun, Alexandre Proutière, Sumyeong Ahn, Jinwoo Shin, Yung Yi · [Full text](https://yung-web.github.io/home/Publication/Journal/Multi_armed_Bandit_with_Additional_Observations.pdf)

**TLDR.** KL-UCB-AO ranks arms by empirical mean and uses KL confidence bounds, the observation budget, and the observation cost to choose which arms to observe and which one to play, while H-INF draws one candidate per group using a bandit learner, selects one candidate to play using a full-information learner over groups, and observes all candidates’ rewards.

**Ответ на вопрос.** Each round, the learner plays one arm and chooses which other arms to observe before any current rewards are revealed. Each extra observation consumes one unit from a cumulative budget that can carry forward and incurs a cost in regret, which compares the learner’s expected net reward with the highest expected cumulative reward of any fixed arm. The transferable idea is to separate the choice of who acts from the choice of who receives feedback. The paper models feedback as reward samples from arms, so applying its guarantees to self-learning experts would require modeling how feedback changes their future performance.

**Цитаты.**

> schedules additional arms from which she observes the reward at the end of the round
>
> — This establishes that the learner chooses extra sources of reward feedback and receives their rewards after the round’s decision. (Section 2, article page 13:4, first paragraph)

#### Prediction with Limited Advice and Multiarmed Bandits with Paid Observations

2014 · Yevgeny Seldin, Peter Bartlett, Koby Crammer, Yasin Abbasi-Yadkori · [Full text](https://proceedings.mlr.press/v32/seldin14.pdf)

**TLDR.** Both algorithms sample the acting expert or arm using exponential weights and update those weights with inverse-probability loss estimates, with Algorithm 1 querying M_t−1 additional experts uniformly without replacement and Algorithm 2 querying arms with probabilities based on their play weights and observation costs.

**Ответ на вопрос.** With an externally supplied budget of M_t queries, the learner follows one queried expert and observes only the queried experts’ losses in [0,1], obtaining expected regret at most 2√(N ln(N) Σ_t 1/M_t) against the best fixed expert in hindsight under an oblivious adversary. In the paid-observation variant, the learner can query any subset, including the empty set, and can omit the played arm. Observation charges count toward regret against the best fixed arm’s cumulative loss. The transferable idea is to separate the choice of who acts from the choice of whose loss to observe, but the guarantees use fixed loss sequences and therefore leave open how to allocate training resources when that allocation changes experts’ future performance.

**Цитаты.**

> the number of observations is chosen by the algorithm and it may be equal to zero.
>
> — This establishes that the paid-observation learner controls how much feedback to acquire on each round and can skip feedback altogether. (Section 2.2, PDF page 4, paragraph immediately after the formal game definition)

### Combinatorial actions and component feedback

The learner chooses a feasible subset, incurs its total loss, and under semi-bandit feedback observes the selected coordinates separately.

#### Regret in Online Combinatorial Optimization

2014 · Jean-Yves Audibert, Sébastien Bubeck, Gábor Lugosi · [Full text](https://arxiv.org/pdf/1204.4710)

**TLDR.** Online Stochastic Mirror Descent samples a feasible subset with prescribed inclusion probabilities, divides each observed coordinate loss by its inclusion probability, takes a mirror descent step in dual space using the resulting unbiased estimates, and projects back onto the convex hull of feasible subsets.

**Ответ на вопрос.** The learner selects one feasible subset of m out of d coordinates per round, incurs the sum of their bounded adversarial losses, and is compared with the fixed subset that minimizes expected cumulative loss on the same loss sequence. Over n rounds, observing each selected coordinate’s loss gives a worst-case minimax regret order of √(mdn), while observing only their sum gives a lower bound of order m√(dn) for n ≥ d ≥ 2m. For budgeted experts, the transferable idea is to use randomized inclusion probabilities to estimate separately observed losses under an additive loss model. A separate choice of which expert acts and changes to experts’ future performance caused by training require their own analysis.

**Цитаты.**

> the delays of each edge on the chosen path, or only the total delay of the chosen path.
>
> — The shortest-path example illustrates the distinction between observing each selected component’s loss and observing only the aggregate loss of the chosen action. (arXiv PDF p. 3, §1.1, online shortest path example)

## Paper assignments

| Ref. | Paper | Primary cluster | Secondary cluster | Basis |
| --- | --- | --- | --- | --- |
| [1] | Managing Self-Learning Experts under Per-Round Budget Constraints | Training and deployment of adaptive experts | Budgeted feedback for fixed arms or experts | The training set changes future expert decisions. Separating the single decision from selected feedback also relates the protocol to budgeted observation. |
| [2] | Multi-armed Bandit with Additional Observations | Budgeted feedback for fixed arms or experts | — | One arm earns reward, while additional samples are acquired subject to a cumulative budget or the H-INF per-round observation cap. |
| [3] | Prediction with Limited Advice and Multiarmed Bandits with Paid Observations | Budgeted feedback for fixed arms or experts | — | The two protocols estimate losses from a subset chosen under a query cap or explicit observation prices. |
| [4] | Regret in Online Combinatorial Optimization | Combinatorial actions and component feedback | Budgeted feedback for fixed arms or experts | The feasible set is the deployed action and incurs the sum of its components' losses. The semi-bandit variant reveals those components individually. Its inverse-inclusion estimator also appears in limited-advice methods. |

## Related Work

M-LCB manages $K$ self-learning experts under a budget of up to $M$ updates per round. After initialization, it selects the $M$ experts with the smallest lower confidence bounds. For each expert, the lower bound subtracts the known anytime regret bound per update from the empirical mean training loss to bound the best expected loss attainable in that expert’s decision class. M-LCB then deploys a decision smoothed over the prior training-round decisions of the selected expert with the smallest upper confidence bound. The upper bound adds a sampling concentration radius to the empirical mean and controls the conditional expected loss of the smoothed decision on the confidence event. After deployment, the environment reveals a shared outcome, such as a true label, that lets the learner score every selected expert’s current prediction and update each expert using its own loss. With independent and identically distributed outcomes, bounded losses, a valid smoothing rule, and known anytime expert regret bounds of order $n^\alpha$ up to logarithmic factors after $n$ updates for $0<\alpha<1$, the single-deployment regret is $\widetilde{O}(\sqrt{KT/M}+(K/M)^{1-\alpha}T^\alpha)$ with high probability. It measures the cumulative realized loss of the deployed decisions against $T$ times the lowest expected loss attainable by a fixed decision in any expert’s class [1].

Budgeted observation gives benchmarks for how the number of observations affects regret when one decision is deployed per round. With $M$ advice queries per round, limited advice achieves $O(\sqrt{KT\log K/M})$ expected regret against the best fixed expert in hindsight under an oblivious adversary. The paid-observation model instead charges for each query [3]. H-INF achieves $O(\max\{\sqrt{KT/M},\sqrt{T\log K}\})$ expected regret against the fixed arm with the highest expected cumulative reward in the zero-cost adversarial setting. Its per-round budget allows $M$ total observations, including the played arm. In the stochastic setting, Yun et al. allow unused observation capacity to carry forward and use KL-based confidence bounds for fixed reward distributions [2]. For stochastic arms with fixed means, free side observations available at a positive frequency can keep expected regret against the best-mean arm bounded over time [5]. These results isolate the value of extra feedback for estimating the performance of fixed alternatives. In M-LCB, an update also changes the expert’s future predictions, which accounts for the additional learning term [1].

The same M-LCB rate also holds with high probability for top-$M$ allocation regret under the same assumptions. This guarantee scores each training subset by the mean of its members’ class-optimal expected losses and compares it with the best fixed subset of $M$ experts under that criterion. It measures the quality of the training allocation independently of the loss realized by the single deployed decision [1]. Combinatorial semi-bandits incur the sum of the deployed components’ losses or rewards and observe each selected component’s outcome. Audibert et al. compare summed losses with the best feasible fixed action in hindsight under adversarial losses [4]. Kveton et al. compare summed rewards with those of the feasible subset with the highest expected reward under fixed stochastic reward distributions. When every feasible subset has exactly $M$ elements, dividing their expected regret bound for summed rewards by $M$ gives $O(\sqrt{KT\log T/M}+K)$, with $K$ ground items. This provides a fixed-reward baseline for the statistical term in top-$M$ mean regret [6].

Work on adaptive base learners suggests how to handle more limited feedback or weaker prior knowledge. F-LCB uses known convergence rates to decide which single optimizer to advance and compares its cumulative performance with the best attainable function value [7]. CORRAL plays one base learner’s decision and sends importance-weighted feedback to every base, with a nonzero signal only for the selected base. Its expected regret guarantee against fixed decisions in a base learner’s class requires that learner to be stable under reweighting [8]. This comparison identifies what an extension of M-LCB to deployed-action feedback would need to establish. It would have to specify the feedback available to the other experts and prove that their regret guarantees hold under it. In stochastic contextual bandits, Pacchiano et al. measure regret against an optimal policy and use replay of past policies to turn a cumulative base regret bound into a bound on the conditional expected per-round regret of the smoothed advice. M-LCB borrows this smoothing principle for deployment [9]. Dann et al. also measure policy regret against an optimal policy, and their data-driven regret balancing adapts to the realized regret of the best base learner. When losses are available for the whole training subset, extending that approach to M-LCB would require deriving valid anytime regret bounds for each expert from the data collected under adaptive multi-expert updates [10].

### References

[1] Latypov et al. (2026). [Managing Self-Learning Experts under Per-Round Budget Constraints](https://arxiv.org/html/2510.22654v3).

[2] Yun et al. (2018). [Multi-armed Bandit with Additional Observations](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=1).

[3] Seldin et al. (2014). [Prediction with Limited Advice and Multiarmed Bandits with Paid Observations](https://proceedings.mlr.press/v32/seldin14.html).

[4] Audibert, Bubeck, and Lugosi (2014). [Regret in Online Combinatorial Optimization](https://arxiv.org/abs/1204.4710).

[5] Degenne, Garcelon, and Perchet (2018). [Bandits with Side Observations: Bounded vs. Logarithmic Regret](https://proceedings.mlr.press/r16/degenne18a.html).

[6] Kveton et al. (2015). [Tight Regret Bounds for Stochastic Combinatorial Semi-Bandits](https://proceedings.mlr.press/v38/kveton15.html).

[7] Dorn et al. (2026). [Functional Multi-armed Bandit and the Best Function Identification Problems](https://arxiv.org/abs/2503.00509).

[8] Agarwal et al. (2017). [Corralling a Band of Bandit Algorithms](https://proceedings.mlr.press/v65/agarwal17b.html).

[9] Pacchiano et al. (2020). [Model Selection in Contextual Stochastic Bandit Problems](https://proceedings.neurips.cc/paper/2020/hash/751d51528afe5e6f7fe95dece4ed32ba-Abstract.html).

[10] Dann, Gentile, and Pacchiano (2024). [Data-Driven Online Model Selection With Regret Guarantees](https://proceedings.mlr.press/v238/dann24a.html).

## Comparison across feedback models

| Setting | What the budget limits | Feedback and comparison |
| --- | --- | --- |
| Self-learning experts [1] | Up to $M$ expert updates each round. One expert supplies the deployed decision. | A loss is available for each trained expert. Single-deployment regret compares actual cumulative loss with $T\min_k L_k^\star$. The separate top-$M$ criterion compares the mean of the selected experts’ optimal losses with the best fixed $M$-expert subset. |
| Additional observations [2] | The stochastic model gives a cumulative observation budget that permits carryover and may charge per observation. H-INF studies a fixed observation count per round with free extras. | The chosen arm produces the earned reward. Extra samples improve estimates for other arms. Regret is relative to a fixed arm, with charges included when applicable. |
| Limited advice and paid observations [3] | The first game caps advice queries. The second charges for each loss observation and permits zero queries. | The selected losses drive an inverse-probability update. The comparator is the best fixed expert or arm on the realized sequence. In the paid variant, observation costs enter the learner’s regret. |
| Side observations [5] | Extra observations arrive intermittently and are free. | They reveal additional rewards from stochastic arms with stationary means. The resulting time-uniform bounded expected regret still depends on the observation process and the gaps between arm means. |
| Combinatorial semi-bandits [4, 6] | A feasibility constraint limits which components are selected together. | The selected components jointly determine the round payoff. Component outcomes are individually observed, and the comparator is the best feasible fixed subset under the corresponding adversarial or stochastic model. |
| Functional bandits [7] | One selection advances one base optimizer. | The chosen function is queried in the cumulative-regret formulation. The best attainable function value provides the benchmark. |
| Bandit model selection [8–10] | The master deploys one base learner per round. | Feedback comes from the played action. The guarantees rely on different base-learner conditions, including stability under importance weighting [8], a high-probability base regret guarantee for smoothing [9], or an estimated regret coefficient [10]. |

## Supplementary sources

Six additional works were identified by following the focal paper’s references and searching primary publication records for side observations, combinatorial semi-bandits, and online model selection. The supplied selection defines the library coverage for this report. The additional works are cited in the synthesis and listed here with the result each contributes.

| Reference | Result used in the review |
| --- | --- |
| [5] Degenne, Garcelon, and Perchet (2018) | For stochastic arms with fixed means, sporadic free side observations can yield expected regret bounded in time. In the passive model the bound depends on how often individual arms are observed; the active model lets the learner choose the observed arm when an opportunity arrives. Separates the effect of additional information from the effect of changing the experts' internal states. The primary text locates this material in §§2 and 4, especially Theorem 3 (passive) and the active observer analysis. [Full text](https://arxiv.org/pdf/1807.03558) |
| [6] Kveton et al. (2015) | CombUCB1 uses itemwise upper confidence bounds and an optimization oracle under stochastic additive rewards. The gap-free cumulative regret for summed rewards is of order √(maximum subset size × ground-set size × horizon), up to logarithms. Provides a stochastic comparison for the multiple-play objective. For exactly M items, dividing the summed regret by M gives the mean-reward scale. The primary text locates this material in §§2–3 and Theorems 5–6. [Full text](https://proceedings.mlr.press/v38/kveton15.pdf) |
| [7] Dorn et al. (2026) | F-LCB selects a function using a lower confidence bound derived from the associated optimizer's convergence rate, then advances that optimizer. The functional bandit formulation couples selection and training through a single selected arm. Provides a direct comparison for improving arms when a single selected arm is trained. The primary text locates this material in FMAB problem setup and F-LCB algorithm. [Full text](https://arxiv.org/html/2503.00509) |
| [8] Agarwal et al. (2017) | CORRAL selects a base algorithm using log-barrier online mirror descent and passes importance-weighted bandit feedback. Its analysis requires a stability condition for the relevant base learners under that feedback. A comparator when the environment supplies the played action's feedback. The paper's master-learning guarantee uses different feedback and base-learner assumptions from M-LCB. The primary text locates this material in §§2–4, Definition 3 and Algorithm 1. [Full text](https://proceedings.mlr.press/v65/agarwal17b/agarwal17b.pdf) |
| [9] Pacchiano et al. (2020) | A smoothing wrapper samples a past policy to control a base learner's conditional instantaneous regret. The master advances the chosen base learner and competes with the best policy among the base learners' classes. Explains the smoothing step that M-LCB uses, under a protocol in which the master selects one learner per round. The primary text locates this material in §§4–5, Algorithm 3 and Theorems 5.1–5.3. [Full text](https://proceedings.neurips.cc/paper/2020/file/751d51528afe5e6f7fe95dece4ed32ba-Paper.pdf) |
| [10] Dann, Gentile, and Pacchiano (2024) | Data-driven regret balancing estimates regret coefficients from bandit feedback as the master selects one base learner at a time, removing the need for supplied candidate guarantees in its setting. Suggests a direction for adapting budgeted expert allocation to unknown learning rates. A guarantee with simultaneous updates would require analysis under the M-LCB feedback and comparator. The primary text locates this material in §2.1, Definition 2.1 and §3. [Full text](https://proceedings.mlr.press/v238/dann24a/dann24a.pdf) |

## Similarity evidence

The four extraction workers each analyzed one selected paper, then independently compared its solution with the other three findings. Each unordered pair received two judgments. Primary assignments distinguish how the budget affects the round and what the learner optimizes. Secondary assignments capture shared mechanisms across those objectives.

| Pair | Positive votes | Mean confidence | Shared mechanism or reason for disagreement |
| --- | ---: | ---: | --- |
| [2] and [3] | 2/2 | 0.965 | One arm acts and the learner acquires feedback from additional alternatives. |
| [3] and [4] | 2/2 | 0.990 | Both use inverse inclusion probabilities to estimate separately observed losses. Their regret benchmarks differ. |
| [1] and [2] | 2/2 | 0.940 | Confidence bounds allocate feedback beyond the deployed choice. Only [1] uses that allocation to train the experts. |
| [2] and [4] | 1/2 | 0.910 | One worker emphasized the within-group H-INF estimator. The other emphasized the different selection rules and objectives. |
| [1] and [3] | 0/2 | 0.975 | Both permit feedback on undeployed choices, but use different allocation and learning rules. |
| [1] and [4] | 0/2 | 0.985 | A subset of outcomes is available in both models. The role of the subset and the regret comparator differ. |

The confidence values describe the reviewers’ recorded verdicts. The individual rationales and all 12 directed judgments are available in the run artifacts.

## RW critique

The score rose from 77/100 to 92/100 across two independent reviews. The first review called for a definition of top-$M$ regret. The revised text distinguishes selection of a training subset from evaluation of the deployed decision and explains the conditions for comparison with combinatorial semi-bandits. The final source check incorporated the second reviewer’s clarifications about confidence bounds, the limited-advice adversary, and normalized expected regret.
