# Compare the three selected papers in the setting of adversarial prediction with limited advice under a fixed quota \(M\). For each paper, state what the algorithm selects and observes, how the loss and comparator are defined, and what regret bound is proved. Cite the relevant theorem numbers or sections. If the set loss is defined as a sum, show how the bound changes when the loss is averaged over the set. Separately, determine whether any of the papers provides simultaneous regret guarantees for the predictor and the observed set along the same trajectory.

Query hash `aad7243b0cd51aac` · 2026-12-10 · 3 extraction workers · 3 papers · independent Related Work review 96/100

Use \(N\) for the number of experts, arms, or coordinates, and \(T\) for the horizon. The quota \(M\) counts all observations in a round, including the played arm or followed expert when the algorithm designates one. The prediction bounds and the set bounds below refer to different regret objectives.

## Clusters

### Single-action prediction with additional feedback

The learner plays one observed expert or arm and scores that choice against the best fixed individual choice.

#### Multi-armed Bandit with Additional Observations

2018 · Donggyu Yun, Alexandre Proutière, Sumyeong Ahn, Jinwoo Shin, Yung Yi · [Selected record](https://doi.org/10.1145/3179416)

**TLDR.** Layer 1 runs a bandit INF instance in each group and receives feedback for its candidate every round. Layer 2 runs full-information INF over the M groups, using each group’s current candidate reward as its reward. The proof combines the within-group bound for the group containing the best fixed arm with the upper-layer regret against the best fixed group’s sequence of candidates.

**Ответ на вопрос.** H-INF observes one sampled arm from each of M fixed groups and plays one of those M arms. Theorem 4.1 bounds expected regret against the best fixed single arm by O(max{√(NT/M), √(T log N)}). On the same trajectory, the §4.3 analysis also implies an averaged observed-set guarantee against fixed sets with exactly one arm per group, while H-INF can incur linear observed-set regret against an unrestricted size-M comparator.

**Selection and feedback.** H-INF partitions the \(N\) arms into \(M\) nearly equal fixed groups, runs one bandit INF forecaster per group, and samples one candidate \(c_{i,t}\) from each group. A full-information INF forecaster over the groups chooses a group and plays its candidate \(A_t\). The learner earns the reward of \(A_t\) and sees the rewards of all \(M\) candidates. The general model permits saving budget across rounds. H-INF uses exactly \(M\) observations per round, including the played arm, at zero cost with cumulative additional-observation budget \(b(t)=(M-1)t\). The adversary may depend on past decisions and sets current rewards before the round's observations are selected. [§2](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=5), [§§4.1–4.2 and H-INF Step 8](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=11).

**Loss and comparator.** Writing \(\ell_t(a)=1-X_a(t)\) for reward \(X_a(t)\in[0,1]\), the round loss is \(\ell_t(A_t)\). At zero cost, regret is \(\mathbb E\sum_t\ell_t(A_t)-\min_a\mathbb E\sum_t\ell_t(a)\), against the best fixed individual arm in expected cumulative loss. [§2 and §4.3](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=14).

**Bound.** Theorem 4.1, Eq. (19), gives \(O(\max\{\sqrt{(N/M)T},\sqrt{T\log N}\})\). The proof gives \(O(\sqrt{(N/M)T}+\sqrt{T\log M})\) by combining the within-group and across-group bounds. These are predictor bounds, so they do not receive a factor \(1/M\) from normalizing the set loss. Section 4.1, Eqs. (16)–(18), gives the lower bounds used for order optimality. [Theorem 4.1](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=13), [§4.3, Eqs. (21)–(22)](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=14), [§4.1](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=12).

**Цитаты.**

> before the decision maker selects the observed arms
>
> — §2 specifies when the non-oblivious adversary must choose the current rewards. [Primary text](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=5).

> Play the candidate arm of
>
> — H-INF pseudocode, Step 8, identifies the single played arm as the candidate from the sampled group. [Primary text](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=11).

> the reward of the candidate arm
>
> — §4.3 defines the group reward as a single candidate reward, which identifies what the comparator in Eq. (22) earns. [Primary text](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=14).

#### Prediction with Limited Advice and Multiarmed Bandits with Paid Observations

2014 · Yevgeny Seldin, Peter Bartlett, Koby Crammer, Yasin Abbasi-Yadkori · [Selected record](https://proceedings.mlr.press/v32/seldin14.html)

**TLDR.** The observations improve the loss estimates used to update the predictor. Theorem 2 gives a matching predictor-regret lower bound up to a √ln N factor under a more permissive total observation budget.

**Ответ на вопрос.** With a fixed quota M, Algorithm 1 follows one expert drawn from exponential weights, queries M−1 additional experts uniformly without replacement, and observes the losses of all M queried experts. Theorem 1 bounds expected cumulative predictor regret against the best fixed expert in hindsight by 2√(NT ln N/M) against an oblivious adversary. The paper gives no simultaneous observed-set regret guarantee, and Algorithm 1 can incur linear observed-set regret against the best fixed size-M set even after averaging over the M members.

**Selection and feedback.** Algorithm 1 draws \(H_t\) from exponential weights, follows its advice, and queries \(M-1\) distinct experts sampled uniformly from the remaining \(N-1\). The learner receives the \(M\) queried experts' advice and, once the outcome \(y_t\) is revealed, observes their losses. [§2.1, Algorithm 1 and Eq. (1)](https://proceedings.mlr.press/v32/seldin14.pdf#page=3).

**Loss and comparator.** The round loss is \(\ell_t(H_t)=\ell(\xi_t^{H_t},y_t)\in[0,1]\). The criterion is \(\mathbb E\sum_t\ell_t(H_t)-\min_h\sum_t\ell_t(h)\), against the best fixed expert on the obliviously chosen sequence. The query set supplies feedback for updating the weights. The paid-observations problem in §2.2 has a variable observation count and adds query charges to the chosen arm's loss. [§§2.1–2.2](https://proceedings.mlr.press/v32/seldin14.pdf#page=3).

**Bound.** Theorem 1 gives expected predictor regret at most \(2\sqrt{(N/M)T\ln N}\) for the fixed quota, against an oblivious adversary. Theorem 2 gives \(0.03\sqrt{(N/M)T}\) as a minimax lower bound when \(T\ge 3N/(16M)\), allowing the \(MT\) observations to be allocated over time. [Theorem 1](https://proceedings.mlr.press/v32/seldin14.pdf#page=3), [Theorem 2](https://proceedings.mlr.press/v32/seldin14.pdf#page=4).

**Цитаты.**

> additional experts uniformly without replacement
>
> — Algorithm 1 specifies how it fills the observation set after drawing the expert whose advice it plays. [Primary text](https://proceedings.mlr.press/v32/seldin14.pdf#page=3).

> against an oblivious adversary
>
> — Theorem 1 states the adversary hypothesis for the expected regret bound. [Primary text](https://proceedings.mlr.press/v32/seldin14.pdf#page=3).

### Semi-bandit optimization of the selected set

The learner plays a feasible set, sees each selected coordinate loss, and scores the sum against the best fixed feasible set.

#### Regret in Online Combinatorial Optimization

2014 · Jean-Yves Audibert, Sébastien Bubeck, Gábor Lugosi · [Selected record](https://arxiv.org/abs/1204.4710)

**TLDR.** The selected set is both the action charged for loss and the source of feedback. The mirror-descent analysis bounds an internal estimated-loss comparison against the same fixed-set comparator and converts it to the set pseudo-regret.

**Ответ на вопрос.** With quota M, Online Stochastic Mirror Descent samples a feasible M-element set, observes every selected coordinate’s loss, and pays their sum against the best fixed feasible set in expected cumulative loss. Theorem 4 gives summed semi-bandit pseudo-regret at most 2√(2MdT), or at most 2√(2dT/M) when the set loss is averaged. The paper proves observed-set regret only and has no separate prediction decision or single-predictor regret guarantee on the same trajectory.

**Selection and feedback.** In the semi-bandit model, online stochastic mirror descent (OSMD) samples a feasible \(M\)-set \(S_t\) and receives each selected coordinate loss \(z_t(i)\in[0,1]\) at the end of the round. Its importance-weighted estimate divides each observed loss by the coordinate's inclusion probability. Section 1.1's \(m\)-sets example allows all \(\binom NM\) subsets. The theorem also covers constrained families \(\mathcal S\) whose sets all have size \(M\). The adversary may use past decisions. [§§1 and 3, Eq. (6)](https://arxiv.org/pdf/1204.4710#page=10).

**Loss and comparator.** The round loss is \(L_t(S_t)=\sum_{i\in S_t}z_t(i)\). The comparator is the fixed \(S\in\mathcal S\) minimizing \(\mathbb E\sum_t L_t(S)\). The regret is \(\mathbb E\sum_t L_t(S_t)-\min_{S\in\mathcal S}\mathbb E\sum_t L_t(S)\), with the minimum outside the expectation. [§1 and footnote 1](https://arxiv.org/pdf/1204.4710#page=2).

**Bound and normalization.** With the paper's \((m,d,n)=(M,N,T)\), the potential-based OSMD result with \(q=2\) gives
\[
 R^{\mathrm{sum}}_{\mathrm{set}}\le 2\sqrt{2MNT}, \qquad
 R^{\mathrm{avg}}_{\mathrm{set}}=\frac{R^{\mathrm{sum}}_{\mathrm{set}}}{M}
 \le 2\sqrt{2(N/M)T}.
\]
The equality follows on the same run because averaging divides both the learner's and every comparator's cumulative loss by \(M\). The entropy-based result gives \(\sqrt{2MNT\log(N/M)}\) for sums and \(\sqrt{2(N/M)T\log(N/M)}\) for averages when \(M<N\). Section 3 gives a matching-order lower bound \(\Omega(\sqrt{MNT})\) for sums in the worst case over feasible action families, as summarized in §1.3 and Table 1. [Published Theorems 3.1–3.2](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/01/MOR_ABL.pdf#page=8), [Table 1](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/01/MOR_ABL.pdf#page=4), [arXiv Theorems 3–4 and §3](https://arxiv.org/pdf/1204.4710#page=10).

**Цитаты.**

> the player observes only the coordinates
>
> — Section 1 specifies that semi-bandit feedback reveals the losses of the selected coordinates. [Primary text](https://arxiv.org/pdf/1204.4710#page=2).

> any non-negative unbiased loss estimate
>
> — Theorem 4 states the requirements on loss estimates for its general potential-based bound. [Primary text](https://arxiv.org/pdf/1204.4710#page=12).

## Paper assignments

| Paper | Primary cluster | Basis |
| --- | --- | --- |
| Multi-armed Bandit with Additional Observations | Single-action prediction with additional feedback | Theorem 4.1 scores a single arm. The within-group proof also controls observed sets against the fixed partition as a secondary connection. |
| Prediction with Limited Advice and Multiarmed Bandits with Paid Observations | Single-action prediction with additional feedback | Algorithm 1 uses extra feedback to control regret of the followed expert. |
| Regret in Online Combinatorial Optimization | Semi-bandit optimization of the selected set | The observed set is the scored action and the benchmark is a fixed feasible set. |

## Same-run predictor and observed-set regret

For \(1<M<N\), **no selected paper proves both objectives against unrestricted fixed comparators on the same run**. Here the two comparators are the best individual expert or arm and the best of all \(M\)-sets, with set loss averaged over its members. Audibert et al. analyze a set action without designating a single prediction. Seldin et al. bound only the loss of the expert they follow. Yun et al. state a played-arm regret theorem and prove separate regret estimates for the two layers of H-INF. Those estimates have a set-level consequence for the partition used by H-INF. [Seldin et al., §2.1](https://proceedings.mlr.press/v32/seldin14.pdf#page=3), [Audibert et al., §§1 and 3](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/01/MOR_ABL.pdf#page=1), [Yun et al., §§4.2–4.3](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=14).

**Yun et al.'s proof gives both bounds on the same H-INF run when the set comparator respects its partition.** Let \(G_1,\ldots,G_M\) be the fixed groups, \(c_{i,t}\) the observed arm from group \(G_i\), and \(X_a(t)\in[0,1]\) arm \(a\)'s reward. The layer-1 INF estimate used in §4.3, Eq. (21), applies to each group, since each group runs its own bandit forecaster and observes its candidate's reward every round. For \(\mathcal S_G=\{\{a_1,\ldots,a_M\}:a_i\in G_i\}\), this yields
\[
\begin{aligned}
R_{\mathrm{set,avg}}^{G}
&=\max_{S\in\mathcal S_G}\mathbb E\sum_{t=1}^T \frac{1}{M}\sum_{a\in S} X_a(t)
-\mathbb E\sum_{t=1}^T \frac{1}{M}\sum_{i=1}^M X_{c_{i,t}}(t)\\
&=\frac{1}{M}\sum_{i=1}^M\left[
\max_{a\in G_i}\mathbb E\sum_{t=1}^T X_a(t)
-\mathbb E\sum_{t=1}^T X_{c_{i,t}}(t)\right]\\
&\le \frac{C}{M}\sum_{i=1}^M \sqrt{|G_i|T}
= O\!\left(\sqrt{(N/M)T}\right).
\end{aligned}
\]
Here \(C\) is an absolute constant from the bandit regret bound. This average-reward shortfall equals the average-loss regret for \(\ell_t(a)=1-X_a(t)\). The sum version is \(O(\sqrt{MNT})\). These are expected regrets evaluated on the same sequence of choices as Theorem 4.1. Equation (22) separately bounds the played arm's regret against the best fixed group whose time-varying reward is that of its candidate. [Yun et al., §4.3, Eqs. (21)–(22)](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=14).

The partition can change the set regret by a linear amount. Take \(N=4\), \(M=2\), \(G_1=\{1,2\}\) and \(G_2=\{3,4\}\), and give arms \(1,2\) loss \(0\) and arms \(3,4\) loss \(1\) on every round. H-INF observes one arm of each type and its per-round average set loss is \(1/2\). The unrestricted comparator \(\{1,2\}\) has loss zero, so the set regret is \(T/2\) even though the predictor satisfies Theorem 4.1. [Yun et al., §§4.2–4.3](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=13).

Seldin et al.'s uniform extra queries can also give linear observed-set regret. If \(M\) experts have constant loss \(0\) and the other \(N-M\) have constant loss \(1\), each unit-loss expert is queried with probability at least \((M-1)/(N-1)\) per round, regardless of the exponential weights. The best fixed \(M\)-set has zero loss, so the expected average-set regret is at least \(T(M-1)(N-M)/(M(N-1))\). [Seldin et al., Algorithm 1 and Eq. (1)](https://proceedings.mlr.press/v32/seldin14.pdf#page=3).

At \(M=1\), the predictor loss and the singleton set loss coincide for the algorithms that play the observed member. At \(M=N\), the observed-set regret is zero because there is only one possible \(M\)-set.

## Related Work

With a fixed quota \(M\), the single-action methods in [1, 2] play one of the \(M\) observed choices and use the remaining observations to improve future predictions. H-INF selects one candidate from each of \(M\) nearly equal fixed groups using within-group bandit forecasters. It observes every candidate's reward and earns the reward of the candidate chosen by a top-layer expert forecaster [1, §§2 and 4.2]. In [2, §2.1, Algorithm 1], the forecaster uses exponential weights to draw the expert whose advice it follows and queries \(M-1\) other experts uniformly without replacement. The revealed outcome \(y_t\) lets it compute \(\ell(\xi_t^h,y_t)\in[0,1]\) for each queried expert \(h\) with advice \(\xi_t^h\). It incurs this loss for the followed expert. In the semi-bandit problem in [3, §§1 and 3], the observed set is itself the action. Online stochastic mirror descent selects a feasible \(M\)-set, observes each chosen coordinate's loss and incurs their sum.

With zero-cost additional observations and budget \(b(t)=(M-1)t\), [1] gives regret \(O(\max\{\sqrt{(N/M)T},\sqrt{T\log N}\})\) against the fixed arm of minimum expected cumulative loss, where loss equals one minus reward and the adversary can use past decisions. The proof gives \(O(\sqrt{(N/M)T}+\sqrt{T\log M})\) [1, Theorem 4.1 and §4.3]. For an oblivious adversary, [2] bounds expected prediction regret against the best fixed expert in hindsight by \(2\sqrt{(N/M)T\ln N}\) [2, Theorem 1]. The set comparator in [3] minimizes expected cumulative loss over fixed feasible sets, including every \(M\)-set when all are feasible. Its summed-loss regret is \(R_{\mathrm{sum}}\le 2\sqrt{2MNT}\). Dividing both learner and comparator losses by \(M\) preserves the minimizing set and gives \(R_{\mathrm{avg}}=R_{\mathrm{sum}}/M\le 2\sqrt{2(N/M)T}\) [3, journal Theorem 3.2, arXiv Theorem 4].

For \(1<M<N\), none of these results establishes same-run sublinear regret against both the best fixed individual choice and the best unrestricted fixed \(M\)-set. Theorem 1 in [2] bounds predictor regret, and the set itself is the sole action in [3]. The within-group bound in [1, §4.3, Eq. (21)] does imply a same-run guarantee against the best fixed set with one arm per group in expected cumulative loss. Adding the bounds over groups gives set regret \(O(\sqrt{MNT})\) for summed losses, and dividing by \(M\) gives \(O(\sqrt{(N/M)T})\) for averaged losses. Equation (22) separately compares the predictor to the candidate sequence of the best fixed group. At \(M=1\), the observed singleton and the played arm or expert coincide in [1, 2], and [3] reduces to a singleton action. At \(M=N\), the observed set is always the full set and its regret is zero, alongside the predictor bounds in [1, 2].

[1] [Multi-armed Bandit with Additional Observations](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=13)  
[2] [Prediction with Limited Advice and Multiarmed Bandits with Paid Observations](https://proceedings.mlr.press/v32/seldin14.pdf)  
[3] [Regret in Online Combinatorial Optimization](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/01/MOR_ABL.pdf#page=1)

## Similarity evidence

- Yun and Seldin received two similarity votes (mean confidence 0.97). Both use observations beyond the played choice to learn a single-action predictor.
- Yun and Audibert received one similarity vote and one dissimilarity vote. Both adaptively select every observed coordinate, and the within-group H-INF analysis yields the restricted set comparison. Their main theorems score different objects.
- Audibert and Seldin received two dissimilarity votes. They share coordinate-level feedback, while the loss, comparator and allocation of observations differ.

## RW critique

Round 2 scored 96/100. The revision addresses all substantive round 1 comments. Its three paragraphs compare the selection and feedback protocols, the losses and comparators, and the guarantees available on a single run. The cited regret bounds, theorem numbers, and sum-to-average normalization are correct. The simultaneous-regret conclusion correctly covers both quota endpoints and identifies H-INF’s joint expected guarantee for interior quotas as a corollary of the within-group analysis, with the set comparator restricted to one arm per group. [Yun et al., Theorem 4.1 and §4.3](https://alinlab.kaist.ac.kr/resource/Multi_armed_Bandit_with_Additional_Observations.pdf#page=13), [Seldin et al., §2.1 and Theorem 1](https://proceedings.mlr.press/v32/seldin14.pdf#page=3), [Audibert et al., journal Theorem 3.2](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/01/MOR_ABL.pdf#page=9), [arXiv Theorem 4](https://arxiv.org/pdf/1204.4710#page=12).
