# Solving long-run average-cost Markov decision processes

How can a controller optimize cost or reward per time step over an indefinite operating life? We develop the methods from finite-horizon dynamic programming, then change one ingredient at a time: the objective, the normalization of the values, the way expectations are obtained, or the representation used for the value function. A receiver deciding when to request a status update provides a small problem with an independently computable optimum.

**Run the example.** From this folder, run the commands below. The script needs Python 3 and NumPy. Its only output is a text table. The checked-in [results](results.txt) were generated with Python 3.12.16 and NumPy 2.3.5.

~~~sh
python -m pip install numpy==2.3.5
python average_cost.py
~~~

| Part | Method or question | What changes? |
|---|---|---|
| 1 | Average cost, reward, and multi-armed bandits | Decide whether an action affects future opportunities. Start with the one-state case and UCB1. |
| 2 | Stationary evaluation and policy enumeration | Obtain a small exact benchmark. |
| 3 | Gain, bias, and the Bellman equation | Account for the future consequences of an action. |
| 4 | Backward induction and value iteration (VI) | Compare finite-horizon, discounted, and undiscounted backups. |
| 5 | Relative value iteration (RVI) | Remove a common offset and certify the final greedy policy. |
| 6 | Policy iteration (PI), modified PI, LP, and the return-cycle formulation | Solve the same objective by policy improvement, stationary frequencies, or a recurrent-state construction. |
| 7 | Empirical and fitted RVI | Approximate an expectation, a value function, or both. |
| 8 | Temporal-difference learning, RVI Q-learning, Schwartz R-learning, and Differential Q-learning | Learn from individual transitions and distinguish evaluation from control. |
| 9 | Fitted Q-iteration and deep Q-learning | Fit action values from a batch or train a network incrementally. |
| 10 | Results and solver selection | Reproduce the policies and measure their average costs. |

## 1. Define the objective before choosing an algorithm

At slot $t$, the controller observes state $S_t$, selects a feasible action $A_t$, incurs cost $C_t$, and observes $S_{t+1}$. States and feasible action sets are finite. The transition law $P(s'|s,a)$ and expected cost $c(s,a)=\mathbb E[C_t|S_t=s,A_t=a]$ are time invariant. A policy $\pi$ specifies how actions are chosen using the available information. From initial state $s$, define its long-run expected cost per slot by

$$
g^\pi(s)=\limsup_{n\to\infty}\frac{1}{n}\mathbb E^\pi_s
\left[\sum_{t=0}^{n-1} C_t\right].
$$

We minimize this quantity. To maximize average reward, use $R_t=-C_t$ and maximize the corresponding **liminf** expected reward. Then the optimal reward equals the negative of the optimal cost. Equivalently, implement the derivation directly with rewards, maxima, and greedy argmax actions throughout. A mixture of min and max in training and evaluation solves inconsistent problems. See [1, §§8.1.1–8.1.2] and [2, §10.3].

**When can we drop the initial state?** A finite *unichain* model has one recurrent class under each stationary deterministic policy, possibly with transient states. Each such policy has a scalar gain under bounded costs. The recurrent class may differ between policies. An irreducible model under every stationary policy is a stronger sufficient case. In a multichain problem, a policy can have two absorbing states with different per-slot costs, so its gain can depend on the starting state. A scalar policy-evaluation routine can then return a singular system or the wrong answer. See [1, §§8.2–8.4 and §9.1]. Aperiodicity is a separate issue that will matter to value iteration in Part 5.

**Average versus discounted return.** With discount factor $0<\gamma<1$, discounted cost weights slot $t$ by $\gamma^t$. In a finite unichain, for a fixed stationary policy with bounded costs, multiplying its discounted value by $1-\gamma$ recovers the gain in the limit $\gamma\uparrow1$. This motivates the vanishing-discount approach. A chosen value such as 0.99 still assigns specific time weights and by itself gives no error bound for the average-cost policy. Here we optimize the average criterion directly. See [1, §§8.2.1–8.2.2] and [2, §§10.3–10.4].

### When does the problem reduce to a multi-armed bandit?

First consider one physical state. At each slot the agent chooses an arm $a$ and observes only its cost. Each arm has an unknown stationary cost distribution with mean $\mu_a$, with independent draws on successive pulls. The choice changes what the learner knows. It has no effect on future physical opportunities. In the average-cost optimality equation the same future bias appears for every arm and cancels, leaving $g^*=\min_a\mu_a$. The control problem with known means is trivial, but learning the means while incurring costs requires exploration [2, §§2.1–2.2, 2.7].

**A wireless example.** Suppose each slot brings a new, independent delivery opportunity. Waiting for an unsolicited update succeeds with probability 0.15; requesting succeeds with probability 0.75. A request costs 3, and missing this slot's delivery costs 6. The mean costs are $6(1-0.15)=5.1$ for waiting and $3+6(1-0.75)=4.5$ for requesting. The simulator knows these probabilities. The learner sees only the outcome of its chosen action. In Part 2 we restore information age: a successful request also changes tomorrow's age. A learner that charges only today's age and request fee would prefer waiting at **every** age and miss the benefit of refreshing tomorrow's state.

**Upper confidence bound (UCB1), in cost form.** Divide each observed cost by 9, the largest possible cost in this example. After trying each arm once, let $N_a$ be the number of pulls of arm $a$, $\bar L_a$ its mean normalized loss, and $t$ the index of the upcoming pull. Choose the arm with the smallest lower confidence bound,
$$
a_t\in\arg\min_a\left(\bar L_a-\sqrt{2\log(t)/N_a}\right).
$$
Observe its cost and update only that arm's count and mean. The exploration term makes an under-sampled arm attractive. For original cost units, the expected cumulative pseudo-regret at horizon $n$ is $\mathbb E[\sum_a N_a(n)(\mu_a-g^*)]$, where $N_a(n)$ counts pulls through slot $n$. After division by $n$ it equals the learner's expected average excess cost. For bounded i.i.d. outcomes and fixed positive suboptimality gaps, UCB1 has logarithmic expected regret, so this per-slot gap tends to zero [12, §2, Fig. 1 and Theorem 1]. The script reports the realized allocation's pseudo-regret per slot using the known means **for evaluation only**. Exploration cost over training and the quality of a final recommended arm answer different questions.

**Contextual and restless bandits.** If the receiver observes an exogenous channel condition before each choice, a contextual bandit can learn the best arm conditional on that observation when actions have no downstream consequences [2, §2.9]. If several sources have their own ages and only a limited number can be scheduled, each source can instead be a *restless arm*: both scheduling and waiting advance its Markov dynamics. With independent local transitions conditional on actions, additive costs, and a shared activation budget, a restless-bandit formulation captures this coupling. Whittle's relaxation prices activation, yielding a single-source control problem per arm. Those subproblems may themselves be solved by RVI. Indexability requires the set of states where passivity is optimal to grow monotonically as its subsidy increases. Indexability alone does not establish optimality of the resulting index policy for a hard per-slot budget [13, Prop. 1; 14, §§2–4].

## 2. Start with a policy that can be evaluated by hand

Let state $s\in\{1,\ldots,6\}$ be capped information age at the **beginning** of a slot. The controller either waits ($a=0$) or requests an update ($a=1$). The probability of receiving a fresh update in the slot is $p_0=0.15$ while waiting, because unsolicited updates can arrive, and $p_1=0.75$ when requesting. These are total conditional probabilities. Conditional on the chosen action, each slot has a fresh random draw. Let $\lambda=3$ be the cost per request. With $u(s)=\min(s+1,6)$, the cost and transitions are

$$
c(s,a)=s+\lambda a,\qquad P(1|s,a)=p_a,\qquad P(u(s)|s,a)=1-p_a.
$$

A request can improve **next slot's** age. It always costs three units this slot, even if unsuccessful. The cap is part of the specified problem. Every action can reach age 1 in one step and every age can be reached by successive failures. Age 1 has a self-loop. Hence every stationary policy here induces an irreducible, aperiodic chain.

For a deterministic policy $\pi$, let $P_\pi$ contain the transition row selected by $\pi(s)$ in state $s$, and let $c_\pi(s)=c(s,\pi(s))$. The stationary row vector $\mu_\pi$ satisfies $\mu_\pi P_\pi=\mu_\pi$ and $\sum_s\mu_\pi(s)=1$. Its entries give the fraction of slots spent at each age. The average cost is

$$
g^\pi=\sum_s\mu_\pi(s)c_\pi(s).
$$

**Check by hand.** Under always-wait, ages 1 through 5 have stationary probabilities $0.15(0.85)^{s-1}$. Age 6 collects the remaining mass $0.85^5$ because failures keep the age at 6. Multiplication by the respective ages gives $g^{\rm wait}=4.1523365625$. Ignoring the self-loop at the cap would give the wrong answer.

There are only $2^6=64$ deterministic policies. Evaluate each one and retain a minimizer. Existence of a stationary deterministic optimal policy for this finite model makes this enumeration an independent benchmark [1, §§8.2.1, 8.2.3, 8.4.3]. The same approach needs $2^{50}$ evaluations for 50 binary-action states. Dynamic programming exploits the common transition structure shared by these policies.

## 3. Gain, bias, and the average-cost Bellman equation

The gain tells us how much a policy costs per slot. The *bias* $h^\pi(s)$ compares the transient cost of starting in one state with the cost of starting in a reference state. Write $\mathbf 1$ for the all-ones vector and set $h^\pi(1)=0$ to fix its arbitrary additive constant. The policy evaluation (Poisson) equation is

$$
g^\pi\mathbf 1+h^\pi=c_\pi+P_\pi h^\pi.
$$

One interpretation is the expected sum of $C_t-g^\pi$ up to the first visit to state 1, starting from $s$ and assigning zero at 1. In this example that hitting time has finite mean. Computationally, solve for $\mu_\pi$ and $g^\pi$ as in Part 2, replace one redundant row of $(I-P_\pi)h^\pi=c_\pi-g^\pi\mathbf1$ by the reference condition, and solve. See [1, §§8.2.1 and 8.2.3].

For a vector $h$ of state values, define the Bellman operator $T$ by

$$
(Th)(s)=\min_a\left[c(s,a)+\sum_{s'}P(s'|s,a)h(s')\right].
$$

The average-cost optimality equation asks for a scalar $g^*$ and a vector $h^*$ such that $g^*\mathbf1+h^*=Th^*$. A minimizing action in each state defines an optimal stationary policy. To see why, for any action the expected one-step cost plus next bias is at least $g^*+h^*(s)$. Sum the inequalities along a trajectory. The intermediate biases cancel, and the bounded endpoint difference divided by the horizon tends to zero. A greedy policy achieves equality in every slot. See [1, §§8.4.1–8.4.3].

## 4. Backward induction and ordinary value iteration

Let $V_n(s)$ be the minimum expected total cost over the next $n$ slots with zero terminal cost. With $V_0=0$, backward induction gives $V_{n+1}=TV_n$. The first sweep here gives $V_1=(1,2,3,4,5,6)$ because waiting is cheapest when only the current slot matters. Repeating adds further slots of cost. Even a one-state system with unit cost has $V_n=n$, although its optimal gain is simply one.

For a specified terminal date, start from the terminal cost and move backward, minimizing over the current action at each stage. The first action can depend on the number of slots remaining. For a time-invariant model, the same operator is used at every stage, so the sequence can also be generated by repeatedly extending the horizon. At horizon one this is myopic control. At horizon two it is two-step look-ahead [1, §§4.3–4.5].

**Discounted VI.** For a fixed discount factor $\gamma$ from Part 1, use $(T_\gamma v)(s)=\min_a[c(s,a)+\gamma\sum_j P(j|s,a)v(j)]$. Repeated application from any initial vector converges to the optimal discounted value in the finite bounded-cost case: each backup reduces the maximum absolute difference between two inputs by at least the factor $\gamma$ in the sense $\|T_\gamma u-T_\gamma v\|_\infty\le\gamma\|u-v\|_\infty$. This explains the familiar discounted fixed-point algorithm [1, §§6.3.1–6.3.2]. Vanishing discount is a separate route: for discount factors tending to one, study the *scaled* discounted values and the *centered* discounted values to obtain the gain and bias under appropriate hypotheses [1, §§8.2.1–8.2.2, 8.4.2].

**Undiscounted VI.** Use $T$ from Part 3. With zero terminal cost, bounded optimal bias gives a particularly simple bound. Since $h^*-\max h^*\mathbf1\le0\le h^*-\min h^*\mathbf1$, monotonicity and $Th^*=g^*\mathbf1+h^*$ give
$$
ng^*+h^*(s)-\max h^* \ \le\ V_n(s)\ \le\ ng^*+h^*(s)-\min h^* .
$$
Thus $V_n(s)/n$ approaches the optimal gain. The action values can still be compared at each sweep even while the total values grow. In the program, ordinary VI retains those growing values. It stops on the **span of the increment** $V_{n+1}-V_n$, using the certificate derived next [1, §§8.5.1–8.5.3].

## 5. Relative value iteration

To retain differences between states, let $s_0$ be a fixed reference and define $h_n(s)=V_n(s)-V_n(s_0)$. Adding a constant to all input values adds that constant to every Bellman output. Consequently, with $w_n=Th_n$,

$$
h_{n+1}=w_n-w_n(s_0)\mathbf1,\qquad
w_n(s_0)=V_{n+1}(s_0)-V_n(s_0).
$$

Each normalized iterate gives precisely the same greedy decisions as its unnormalized VI counterpart in exact arithmetic, with the same tie rule. This is **relative value iteration**. The subtracted number is the incremental cost of extending the optimum horizon at the reference. Under convergence it tends to $g^*$. With reference age 1 the first two normalized iterates are $(0,1,2,3,4,5)$ and $(0,1.85,3.70,5.55,7.40,8.40)$. See [1, §§8.5.1–8.5.5].

**A sufficient convergence condition you can check.** Suppose some probability distribution $\nu$ and some $\beta>0$ satisfy $P(j|s,a)\ge\beta\nu(j)$ for all $s,a,j$. Define the span $\operatorname{sp}(v)=\max_s v(s)-\min_s v(s)$. Every action's expected change between two inputs $h,v$ contains the identical term $\beta\nu^\top(h-v)$. Its remainder lies between $(1-\beta)\min(h-v)$ and $(1-\beta)\max(h-v)$. Taking minima over actions preserves these bounds on the difference. Thus

$$
\operatorname{sp}(Th-Tv)\le(1-\beta)\operatorname{sp}(h-v).
$$

Subtracting a constant preserves span. On the vectors anchored at $s_0$, span is a norm, so the normalized iteration is a contraction. Here $\nu$ places mass one on age 1 and $\beta=0.15$ works for *every* state and action. This proves convergence for the implemented example. Other models can satisfy a multi-step contraction even when one-step overlap is zero [1, §8.5.2].

**What if the iterates oscillate?** Consider two states with deterministic alternation, costs 0 and 1, and one action. The anchored iterates alternate between $(0,1)$ and $(0,0)$ from zero, although the gain is $1/2$. Centering removes the additive drift but does not remove periodicity. One standard remedy in finite unichain models is a lazy transition model $\widetilde P=(1-\tau)I+\tau P$, $0<\tau<1$, retaining the original expected cost $c$. Stationary distributions and policy gains are preserved. The transformed optimal bias is $h^*/\tau$ and the greedily optimal actions are preserved. The self-loops remove periodicity. Check model class and reachability before applying this argument [1, §§8.5.2 and 8.5.4].

**A certificate for stopping.** For an arbitrary current $h$, compute $d=Th-h$ *before* normalizing. Let $L=\min_s d(s)$ and $U=\max_s d(s)$. For the greedy policy $\pi_h$ used in this same backup,

$$
L\le g^*\le g^{\pi_h}\le U,\qquad g^{\pi_h}-g^*\le U-L.
$$

Indeed $L+h(s)$ is bounded above by the cost plus expected next bias for every action. For a greedy action the latter is at most $U+h(s)$. Sum over time as in Part 3. These bounds use exact expected backups. A minibatch residual does not give the same deterministic certificate. See [1, §8.5.3].

~~~text
Choose reference s0 and a tolerance in cost per slot. Start with h = 0.
Repeat:
    For every state and action, compute c + expected next h.
    Store the minimizing actions; let w contain their scores.
    Set L = min(w − h) and U = max(w − h).
    If U − L ≤ tolerance, return those actions and [L, U].
    Set h = w − w(s0).
~~~

At convergence the bias with reference age 1 is approximately $(0,2.502,4.269,5.581,6.831,7.831)$. At age 3, waiting has score $3+0.85(5.581)=7.744$, while requesting has score $6+0.25(5.581)=7.395$. The extra chance of receiving fresh information pays for the request. At age 2 the corresponding scores are 5.628 and 6.067, so the receiver waits.

## 6. Policy iteration, modified policy iteration, and other exact routes

**Policy iteration (PI).** We can now improve a policy using its own bias.

~~~text
Choose an initial deterministic policy.
Repeat:
    Evaluate its gain and anchored bias.
    In every state, minimize immediate cost plus expected next bias.
    Keep the old action if it is also a minimizer.
    If no action changed, return the policy and its gain.
    Otherwise use the improved policy in the next evaluation.
~~~

In the irreducible running example a strict improvement in at least one state lowers the gain, because the new policy assigns positive stationary mass to that state. There are finitely many policies. Retaining an incumbent minimizer prevents cycling between ties. In floating-point arithmetic the script treats differences up to $10^{-12}$ as ties and verifies its answer against enumeration. General unichain convergence requires the policy-improvement argument for transient states as well [1, §§8.6.1–8.6.3].

**Modified policy iteration (MPI).** Exact PI solves the policy evaluation equations to completion. MPI chooses a greedy policy, evaluates it for a specified number $m$ of sweeps, then improves again. Define $T_\pi h=c_\pi+P_\pi h$. One evaluation sweep with a policy greedy for the current $h$ gives $T_\pi h=Th$, precisely the VI backup. More sweeps propagate the consequences of that same policy before the next minimization. Centering after each sweep gives the relative version below. In this example the common reset makes fixed-policy evaluation contractive in span, so arbitrarily many evaluation sweeps approach that policy's normalized bias. This explains the connection between VI and PI [1, §§8.6.1 and 8.7.1–8.7.2].

~~~text
Initialize h to zero and choose the number of evaluation sweeps m.
Compute the Bellman scores at h and select a greedy policy.
If the full greedy residual span meets the tolerance, return the policy.
Otherwise repeat m times with that same policy:
    w = c_policy + P_policy h
    h = w − w(reference)
Return to the greedy improvement step.
~~~

**Occupation-measure linear programming (LP).** For this recurrent model one may minimize $\sum_{s,a}x(s,a)c(s,a)$ over nonnegative stationary state-action frequencies $x$. Impose total mass one and the flow equations $\sum_a x(j,a)=\sum_{s,a}x(s,a)P(j|s,a)$ for each state $j$. Divide $x(s,a)$ by its state marginal to recover action probabilities at occupied states. This linear program is especially useful when a separate average resource limit must be imposed. A fixed per-request price, as in this tutorial, defines a different input from a hard average request constraint [1, §§8.8.1 and 8.9.2].

**Regenerative or stochastic-shortest-path (SSP) formulation.** Choose a state recurrent under every policy being compared. Between successive visits, a policy's gain equals expected cycle cost divided by expected cycle duration. For a trial rate $b$, charge $C_t-b$ in each slot until the first return. At the reference state, the minimum expected adjusted cost of a return cycle is zero when $b=g^*$, positive below that rate, and negative above it. Redirect transitions returning to the reference into a terminal copy to solve this inner problem as an SSP. Bertsekas derives a value-iteration algorithm from this construction [6, Eqs. (2)–(3)]. The same construction yields an alternative sampled control algorithm, SSP Q-learning [3, §§2.3 and 4].

## 7. Empirical RVI and fitted RVI

Exact RVI asks for a Bellman backup at every state and an expectation for every feasible action. Two different bottlenecks can arise.

**When expectations are expensive: empirical RVI.** For each state and action, generate several independent successors and average the corresponding cost-plus-next-bias samples. Minimize the action-wise averages and center the resulting state values. The minimization must follow averaging within each action: choosing the minimum after seeing each random outcome would allow the controller to use information it never observes before acting. Gupta, Jain, and Glynn analyze a projected empirical RVI scheme, with a specific normalization, in §III, Algorithm 1 [7]. Their probability bounds depend on the sampling budget and structural assumptions. The finite-sample residual by itself is insufficient to certify the true model.

**When representing the bias is expensive: fitted RVI.** Choose representative states, called knots in the interpolation example. At each knot evaluate the Bellman target using the current approximate bias. Subtract the target at the reference knot, then fit a function over the entire state space to the centered targets. Function fitting can use interpolation, regression, or another specified approximation architecture. A known transition model can still supply all the conditional expectations. With a simulator one can instead estimate those expectations at the knots. Sharma, Jafarnia-Jahromi, and Jain give a continuous-state sampled relative-value algorithm with nearest-neighbor fitting [8, Algorithm 1]. The following deterministic interpolation example has its own simple convergence argument.

~~~text
Choose knots including the reference; initialize all knot values to zero.
Interpolate the knot values to obtain a bias at every successor age.
At each knot, minimize immediate cost plus expected interpolated next bias.
Check the span of (new knot targets − old knot values).
If it exceeds tolerance, subtract the reference target and repeat with the new knot values.
Otherwise extract a greedy policy using the interpolated bias at all ages.
Where the full model is available, also report the full residual span and policy gain.
~~~

For this example, interpolate linearly between adjacent knots and include both endpoints. Let $I$ map knot values to the interpolated full vector and let $E$ restrict a full vector to the knots. Each interpolated value is a convex combination of neighboring knot values. Hence $\operatorname{sp}(Iu-Iv)\le\operatorname{sp}(u-v)$, and restriction also cannot increase span. By Part 5, the fitted backup $ETI$ contracts by at most 0.85 in span. The centered knot values therefore converge to their unique projected fixed point. With unrestricted least-squares or neural fits, this nonexpansion property requires a separate argument.

On knots at ages 1 and 6, the greedy policy recovers the optimal cost. Yet the full Bellman residual span is 1.347826 cost units per slot after the knot residual has fallen below $10^{-10}$. Adding age 3 as a knot reduces the full residual span to 0.661702. This illustrates three quantities to report separately: error in solving the fitted equations, residual on the original state space, and the cost of the deployed policy.

## 8. Temporal-difference learning and average-cost Q-learning

Start from **regenerative Monte Carlo evaluation**. For a fixed policy, observe several complete return cycles as in Part 6. Estimate its gain by dividing the sum of all observed cycle costs by the sum of all cycle lengths. Averaging the individual cycle ratios gives different weights and generally estimates a different quantity. This gives a sample-based benchmark when returns to the reference are frequent [6, Eqs. (2)–(3)].

**Temporal-difference prediction** updates after one transition. For a fixed policy, a single transition gives the differential temporal-difference (TD) error $C-\widehat g+h(s')-h(s)$, where $\widehat g$ estimates that policy's gain. With the correct gain, its conditional expectation is the residual of the policy evaluation equation in Part 3. How the successor action is handled determines the control update. Differential Sarsa uses the next action actually drawn from the behavior policy. Off-policy differential control can instead use the minimizing successor action even while exploring [2, §§6.4–6.5 and 10.3; 4, §2].

Suppose we can observe a transition $(s,a,C,s')$ but cannot sum over possible successors with known probabilities. Store an action value $Q(s,a)$ so that action selection only requires a lookup. The optimal differential action values satisfy

$$
g^*+Q(s,a)=c(s,a)+\sum_j P(j|s,a)\min_b Q(j,b).
$$

To derive this equation from Part 3, set $Q(s,a)=c(s,a)+\sum_j P(j|s,a)h^*(j)-g^*$. Taking the minimum over $a$ gives $h^*(s)$, so substituting the next-state minimum back gives the displayed equation. Adding a common constant to all action values preserves it. Fix a reference pair $(s_0,a_0)=(1,0)$ and use $f(Q)=Q(s_0,a_0)$. Select the representative for which $f(Q)=g^*$. This is a different normalization from $h(s_0)=0$ in state-value RVI. The corresponding anchored state bias is $\min_a Q(s,a)-\min_a Q(s_0,a)$.

Now replace the expectation by one observed successor. Given a step size $\alpha$, update the observed entry by

$$
Q(s,a)\gets Q(s,a)+\alpha\,[C+\min_b Q(s',b)-f(Q)-Q(s,a)].
$$

Conditionally on the current estimates and selected pair, the expected bracket is exactly its model-based residual. Averaging successive noisy corrections is what turns a planning backup into a learning rule. The reference accounts for the continuing cost rate. With a one-state, one-action problem of constant cost 2, the expected bracket reduces to $2-Q$ and its zero is 2. Omitting the reference gives a bracket of 2 at every update. See [3, §2.2, Eqs. (2.5)–(2.7)].

**Reproducible simulator version.** The code uses a generative simulator, meaning that the learner can obtain a fresh observation for any selected state-action pair. This avoids relying on the visitation pattern of one trajectory. All right-hand sides use the old table.

~~~text
Initialize Q to zero.
For sweep n = 1, 2, ...:
    Set step size to n^(−0.65). Save the old Q and its reference entry.
    For each state and each action:
        Draw one independent cost and successor conditional on the pair.
        Target = cost + minimum old Q at the successor − old reference.
        New Q(s,a) = old Q(s,a) + step size × (target − old Q(s,a)).
Return the policy that minimizes the final Q in each state.
~~~

**What supports almost-sure convergence here?** For this synchronous tabular algorithm, costs are bounded, the sets are finite, and every policy has one recurrent class containing the common age 1. Each pair gets an independent conditional sample each sweep. The fixed-coordinate reference is Lipschitz, shifts by $k$ when $k$ is added everywhere, and satisfies $|f(Q)|\le\|Q\|_\infty$. The positive steps satisfy $\sum_n\alpha_n=\infty$ and $\sum_n\alpha_n^2<\infty$. These specialize the conditions of [3, Assumptions 2.1–2.2, Eq. (2.6), Theorem 3.5 and Lemma 3.7]. They concern an infinite sequence. The exact cost of the policy returned after 4,000 sweeps is assessed separately.

**If only one trajectory is available.** Update only the visited entry and count visits separately for each pair. The asynchronous theorem has additional step-schedule and relative update-frequency requirements [3, §2.2, Eq. (2.7) and Assumptions 2.3–2.4; §3.2]. For example, the per-visit step size $1/n$ satisfies the additional schedule requirement in Assumption 2.3. The synchronous example’s $n^{-0.65}$ does not satisfy that particular assumption. A stationary randomized behavior policy assigning positive probability to every action in this irreducible example gives each pair positive long-run frequency. Log the smallest pair count and the coverage of the reference. For a new environment first verify reachability, the conditional sample law, and the step-size assumptions for the chosen theorem. Decaying exploration can starve some pairs. A constant step size can aid tracking when dynamics change but does not satisfy the diminishing-step guarantee above.

### Schwartz’s R-learning

R-learning learns a table of differential action costs and a separate scalar gain estimate $\widehat g$. RVI Q-learning above obtains the scalar offset from a reference entry. R-learning instead uses the transitions collected while following the current greedy choice to adjust its gain. We implement the non-exploratory-step version described by Mahadevan [11, §2.7], with signs changed for cost minimization. Schwartz introduced the algorithm in [10].

Let $v(s)=\min_b Q(s,b)$ before an update. After choosing $a$ in $s$, observing cost $C$, and reaching $s'$, compute $z=C-\widehat g+v(s')$. With positive step sizes $\alpha$ for the table and $\beta$ for the gain, the update is

$$
Q(s,a)\gets Q(s,a)+\alpha[z-Q(s,a)],\qquad
\widehat g\gets\widehat g+\beta[z-v(s)]\quad\text{on exploitation steps only}.
$$

~~~text
Initialize Q and the gain estimate to zero. Start in state s.
At each slot choose an exploration or exploitation branch.
On exploration draw a uniformly random action; on exploitation minimize Q(s,·).
Observe the cost and successor. Compute both errors using the old table and gain.
Update the visited table entry on every slot.
Update the gain only if the exploitation branch selected the action.
Move to the successor; after training freeze the greedy policy for evaluation.
~~~

This convention skips the gain update even if a random exploratory draw happens to select a greedy action. The script starts at age one, explores with probability 0.2, and uses constant steps $\alpha=0.02$ and $\beta=0.002$. These specify a reproducible finite-budget experiment. Report the exact stationary gain of the extracted policy separately from the learner's final scalar estimate. Mahadevan examines the sensitivity to exploration and learning rates [11, §3.7].

**Differential Q-learning.** Differential Q-learning jointly estimates the gain. For a sample, form $\delta=C-\widehat g+\min_b Q(s',b)-Q(s,a)$. Update the visited entry by $\alpha\delta$ and the scalar $\widehat g$ by $\eta\alpha\delta$, where $\eta>0$. The scalar estimates the optimal gain off policy. Simply averaging all observed exploratory costs instead estimates the behavior policy's gain. Wan, Naik, and Sutton state a convergence theorem with communication, uniqueness up to a constant, coverage, relative update frequencies, and step-size hypotheses [4, §2, Eqs. (2)–(5), Theorem 1 and Appendix B]. Unlike the R-learning implementation, this rule updates the gain on every sampled transition. The convergence theorem applies to that specified recursion under its hypotheses.

**Other paths into RL.** A learner that estimates transition probabilities and expected costs from data can run a planner such as RVI on that estimated model. Dyna combines real transitions with planning updates from a learned model [2, §8.2]. An alternative control architecture parameterizes the policy and estimates its average-reward gradient with a differential critic. This gives continuing actor–critic methods [2, §§13.5–13.6]. These routes matter when interaction data, state coverage, or the cost of optimizing over actions make a different representation preferable.

## 9. Fitted Q-iteration and deep Q-learning

**Batch fitted Q-iteration (FQI).** Fitted RVI approximated a function of state and used a model to compare actions. In action-value fitting, the regression inputs are state-action pairs. For average cost, one possible fitted backup freezes the old function, constructs sample targets $C+\min_b Q_{\rm old}(s',b)-f(Q_{\rm old})$, fits a new function to those targets, and repeats. Each regression uses fixed targets. The fit, normalization, dataset coverage and dependence between samples all matter to the resulting guarantee. Lee and Ryu give a distinct theoretically analyzed algorithm with normalization and mixing toward the initial iterate [9, §5, Algorithm 2]. Its finite-sample bounds concern their stated update and hypotheses.

**Deep Q-learning.** A neural network can serve as the regressor in a batch fitted method. A DQN-style learner instead takes incremental gradient steps, typically on replay minibatches with a periodically refreshed target. The two can share a target formula while using different fitting schedules. In the implementation below, both learners see the same simulator data; only the neural learner replays samples.

With more state variables, storing every entry may be impractical. A network with parameters $\theta$ can share information across states. The teaching network takes normalized age as a scalar input, uses two fully connected tanh layers of width 16, and outputs a cost for each action. At deployment its policy is $\arg\min_a Q_\theta(s,a)$.

Let $\bar\theta$ denote a frozen copy of the network parameters. For a replayed transition $(s,a,C,s')$ form the target $y$ and the minibatch loss $\mathcal L$, where $B$ is a batch of transitions:

$$
y=C+\min_b Q_{\bar\theta}(s',b)-Q_{\bar\theta}(s_0,a_0),\qquad
\mathcal L(\theta)=\frac{1}{2|B|}\sum_{i\in B}\big(Q_\theta(s_i,a_i)-y_i\big)^2.
$$

Only the online prediction receives a gradient. The minimum over successor actions **and** the reference use the same frozen network. This is the tutorial's discrete-action neural adaptation of [3, §2.2]. Uniform replay and a periodically refreshed target follow Mnih et al. [5, Methods, “Training algorithm for deep Q-networks,” Algorithm 1]. Their original algorithm uses discounted returns. The average-cost target above comes from the differential Bellman equation. The age cap is an ordinary continuing state and bootstrapping continues from it.

~~~text
Collect a replay dataset covering the feasible state-action pairs.
Initialize the online network. Copy it to a frozen target.
For a fixed number of gradient updates:
    Sample transitions uniformly from the dataset with replacement.
    Compute the anchored target with frozen parameters for each transition.
    Fit online predictions at the sampled actions by one gradient step.
    Refresh the frozen copy after each block of 100 updates.
Freeze the online network and evaluate its greedy policy.
~~~

In the script the complete target output at all six ages is cached at the start of each block. This exactly reproduces a frozen network on these states. With large or continuous state spaces, keep the frozen network itself and evaluate it at batch successors and the reference. The example uses stratified simulator data. A real log may miss actions in important states; uniform replay cannot recover those missing outcomes.

**What can we establish?** Shared parameters couple updates across states. Bootstrapping with off-policy samples and function approximation can be unstable [2, §11.3]. Replay, normalized inputs, and a frozen target are implementation choices. The tabular convergence proof does not cover this nonlinear algorithm. A small training loss only describes prediction on the replay distribution. Where the kernel is available, compute the exact gain of the extracted policy as in Part 2. Where it is unavailable, freeze the policy and estimate its average cost on independent continuing runs. For a six-state problem the principal reason to include the network is that we can see exactly when it succeeds or fails.

## 10. Reproduce the results and use the method in a paper

The [Python implementation](average_cost.py) evaluates all 64 deterministic policies, runs VI, PI, modified PI, RVI, and interpolated fitted RVI, and trains three MDP learners. Each seed supplies 4,000 independent transitions **per pair**, or 48,000 transitions. The tabular RVI Q-learner and neural learner receive the same balanced data within each seed. The tabular learner makes one pass. The neural learner samples 4,000 minibatches of size 128 with replacement, uses Adam with learning rate 0.002, and refreshes the target every 100 steps. Thus the comparison controls data acquisition while allowing the two methods different computation. Neural initialization and replay use a random stream distinct from data generation. There is no checkpoint selection. Evaluation solves the stationary equations for the final greedy policy under the true kernel.

| Method | Actions at ages 1 to 6 | Average cost per slot | Gap to optimum |
|---|---|---:|---:|
| Always wait | 0 0 0 0 0 0 | 4.152337 | 1.025763 |
| Always request | 1 1 1 1 1 1 | 4.333008 | 1.206434 |
| Enumerate 64 policies | 0 0 1 1 1 1 | 3.126574 | 0 |
| Ordinary value iteration | 0 0 1 1 1 1 | 3.126574 | 0 |
| Modified policy iteration (3 evaluation sweeps) | 0 0 1 1 1 1 | 3.126574 | 0 |
| Fitted RVI (2 or 3 knots) | 0 0 1 1 1 1 | 3.126574 | 0 |
| Policy iteration | 0 0 1 1 1 1 | 3.126574 | 0 |
| Relative value iteration | 0 0 1 1 1 1 | 3.126574 | 0 |
| Tabular RVI Q-learning | 0 0 1 1 1 1 in 5/5 seeds | 3.126574 | 0 |
| Anchored deep Q-learning | 0 0 1 1 1 1 in 5/5 seeds | 3.126574 | 0 |

Ordinary VI and RVI both needed 73 greedy backups with the same residual-span tolerance. Modified PI made 26 improvement checks with three fixed-policy sweeps between consecutive checks. Those counts quantify different operations. PI needed three policy evaluations starting from always-wait. With zero initial bias, RVI needed 73 backups to bring the residual span below $10^{-10}$. Its final gain interval was $[3.126573607789,3.126573607851]$. Because all five final greedy policies coincide for the balanced tabular and neural runs, their exact evaluated costs have zero observed between-seed variation. Finite trials establish policy recovery on this instance. They do not establish convergence of the networks' parameters or generalization to other models. The raw per-seed output is in [results.txt](results.txt).

**Online R-learning.** We also trained R-learning for 48,000 consecutive slots in each of the same five seeds, using an independent stream for its online interaction. The number of observations matches the balanced experiments, but its choices determine which states and actions it visits. Four final policies requested at age 3 and attained the optimum. Seed 22 requested from age 4 and cost 3.200870 per slot, a gap of 0.074297. Its own final gain estimate was 3.156798. The exact policy evaluation exposes an error that the gain estimate alone cannot measure.

**One-state bandit.** In the separate delivery task from Part 1, the 48,000-pull UCB1 runs had allocation pseudo-regret per slot ranging from 0.0289875 to 0.042950 in original cost units. Here the benchmark is the best fixed arm with expected cost 4.5. The six-state MDP benchmark is the best state-dependent policy under an age-based cost.

**A reproducible short run.** The defaults reproduce the table. To see how a sample budget changes performance, use a smaller fixed budget, for example:

~~~sh
python average_cost.py --seeds 11 --sweeps 100 --steps 100
~~~

In this short run, the table still selects the optimal policy, but the neural policy waits at all six ages. Its exact average cost is 4.152337, a gap of 1.025763 per slot. The two budgets change together in this illustration, so this run alone cannot attribute the gap to data volume or optimization time.

### Choosing and validating a solver for a new problem

| Available information | Start with | What to verify or report |
|---|---|---|
| Small known finite model | Enumerate or solve the occupation-measure LP | Objective timing, transition rows, recurrence, and independently evaluated gain |
| Known finite model where enumeration is expensive | PI or RVI | Reference, convergence assumption, gain interval, tolerance in cost per slot, and number of backups |
| Unknown kernel, enumerable pairs, simulator access | Synchronous tabular RVI Q-learning | Reference, conditional sampling, visits per pair, diminishing steps, and independent policy evaluation |
| Unknown kernel, one continuing trajectory | Asynchronous tabular learning if coverage is adequate | Reachability under behavior, relative visit frequencies, step schedule, data budget, and separate greedy evaluation |
| Large or continuous observed state with finite actions | Deep approximation with the correct average-cost target | Features, coverage, reference, replay, optimizer, budgets, seeds, and final policy performance |

For a new study, define the controller's information, action timing, and cost first. If some state is hidden, determine whether the controller needs a belief state. For a continuous model solved on a grid, the finite-model stopping certificate applies to the discretized model. A claim about the original process requires a separate approximation bound or an evaluation on the original simulator.

Predeclare a tolerance in cost per slot or a training budget. On a tractable instance, evaluate the learned greedy policy exactly and report $g^{\hat\pi}-g^*$. On a larger simulator, give each frozen policy the same independent evaluation scenarios, and estimate uncertainty using independent trajectory-level averages or a justified time-series method. For paired policy comparisons use the differences within each matched scenario. Report initialization, burn-in or stationary initialization, evaluation length, number of independent trajectories and independent training seeds. Slot costs from one correlated trajectory are not independent replicates. If only logged observational data exist and the candidate policy cannot be executed, a new policy's cost requires a justified off-policy evaluation method and appropriate coverage.

**Example wording for a methods section.** “We solved the finite average-cost model using relative value iteration with age 1 as the reference state. We terminated when the span of the Bellman residual fell below $10^{-10}$ cost units per slot [1, §§8.5.3 and 8.5.5]. Every state-action transition assigned at least 0.15 probability to age 1, which ensured contraction in span. We evaluated each learned greedy policy under its stationary distribution and compared its gain with the minimum over all 64 deterministic policies.” These particular numbers and the recurrence argument pertain to this example.

## References and section guide

1. M. L. Puterman, *Markov Decision Processes: Discrete Stochastic Dynamic Programming*, Wiley, 1994. §§8.1–8.4 cover average optimality, gain, bias, model classification and optimality equations. §§8.5.1–8.5.5 cover VI, convergence, gain bounds, the aperiodicity transformation and RVI, respectively. §§4.3–4.5 cover finite-horizon optimality and backward induction, §§6.3.1–6.3.2 cover discounted VI, and §§8.6–8.7 cover PI and modified PI. §§8.8–8.9 treat linear programming and state-action frequencies. §9.1 treats multichain optimality equations. [Publisher and DOI](https://doi.org/10.1002/9780470316887) · [Section and page index](https://digitale-objekte.hbz-nrw.de/storage2/2016/05/21/file_17/6763772.pdf)
2. R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018. §§10.3–10.4 introduce continuing average reward and its relation to discounting. §11.3 discusses instability under function approximation, bootstrapping, and off-policy learning. [Book PDF](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf)
3. J. Abounadi, D. Bertsekas, and V. S. Borkar, “Learning Algorithms for Markov Decision Processes with Average Cost,” *SIAM Journal on Control and Optimization*, vol. 40, no. 3, pp. 681–698, 2001. §§2.1–2.2 give the assumptions and updates. Eqs. (2.5) and (2.7) distinguish synchronous and asynchronous sampling. §3.2 gives boundedness and convergence. [Author PDF](https://faculty.engineering.asu.edu/bertsekas/wp-content/uploads/sites/129/2020/03/q_learn.pdf)
4. Y. Wan, A. Naik, and R. S. Sutton, “Learning and Planning in Average-Reward Markov Decision Processes,” *ICML*, pp. 10653–10662, 2021. §2, Eqs. (2)–(5), Theorem 1, and Appendix B give Differential Q-learning and its convergence conditions. [Paper and supplementary material](https://proceedings.mlr.press/v139/wan21a.html)
5. V. Mnih et al., “Human-level control through deep reinforcement learning,” *Nature*, vol. 518, pp. 529–533, 2015. Methods, “Training algorithm for deep Q-networks,” Algorithm 1, specifies experience replay and the target network for discounted DQN. [Article and Methods](https://doi.org/10.1038/nature14236)
6. D. P. Bertsekas, “A New Value Iteration Method for the Average Cost Dynamic Programming Problem,” *SIAM Journal on Control and Optimization*, 36(2), 1998. Eqs. (2)–(3) give the return-time identities for the parametrized SSP. [Author PDF](https://web.mit.edu/dimitrib/www/valueiter.pdf)
7. A. Gupta, R. Jain, and P. W. Glynn, “An Empirical Algorithm for Relative Value Iteration for Average-Cost MDPs,” *IEEE CDC*, 2015. §II-B develops relative VI; §III, Algorithm 1 specifies empirical RVI with projection. [Author PDF](https://web.stanford.edu/~glynn/papers/2015/GuptaJainG15.pdf)
8. H. Sharma, M. Jafarnia-Jahromi, and R. Jain, “Approximate Relative Value Learning for Average-reward Continuous State MDPs,” *Proceedings of UAI*, PMLR 115, 2020. Algorithm 1 combines sampled backups, normalization, and function fitting. [Paper](https://proceedings.mlr.press/v115/sharma20a/sharma20a.pdf)
9. J. Lee and E. K. Ryu, “Finite-Time Bounds for Average-Reward Fitted Q-Iteration,” *NeurIPS*, 2025. §2, Algorithm 1 develops anchored FQI; §5, Algorithm 2 develops relative anchored FQI. [Paper](https://openreview.net/pdf?id=FxyG5xHjxb)
10. A. Schwartz, “A Reinforcement Learning Method for Maximizing Undiscounted Rewards,” *ICML*, 1993, pp. 298–305. For the comparison with Differential Q-learning see also [4, §§1–2]. [Original paper](https://doi.org/10.1016/B978-1-55860-307-3.50045-9)
11. S. Mahadevan, “Average Reward Reinforcement Learning: Foundations, Algorithms, and Empirical Results,” *Machine Learning*, 22, 1996. §2.7 specifies R-learning and its gain update; §3.7 studies sensitivity. [Paper](https://doi.org/10.1023/A:1018064306595)
12. P. Auer, N. Cesa-Bianchi, and P. Fischer, “Finite-time Analysis of the Multiarmed Bandit Problem,” *Machine Learning*, 47, 2002. §2, Fig. 1 and Theorem 1 specify and bound UCB1. [Paper](https://doi.org/10.1023/A:1013689704352)
13. P. Whittle, “Restless Bandits: Activity Allocation in a Changing World,” *Journal of Applied Probability*, 25A, 1988. Proposition 1 treats the relaxed resource constraint. [Paper](https://doi.org/10.2307/3214163)
14. R. R. Weber and G. Weiss, “On an Index Policy for Restless Bandits,” *Journal of Applied Probability*, 27, 1990. §§2–4 study the relaxation, asymptotic conditions, and a counterexample. [Author PDF](https://www.statslab.cam.ac.uk/~rrw1/publications/Weber%20-%20Weiss%201990%20On%20an%20index%20policy%20for%20restless%20bandits.pdf)
