"""Finite continuing-cost example. Run with Python 3 and NumPy."""
import argparse
from itertools import product

import numpy as np


AGES = np.arange(1, 7)
ACTIONS = np.arange(2)
RESET = np.array([0.15, 0.75])
PRICE = 3.0
STATES = np.arange(len(AGES))
COST = AGES[:, None] + PRICE * ACTIONS
ADVANCE = np.minimum(STATES + 1, STATES[-1])


def transition_model():
    kernel = np.zeros((len(STATES), len(ACTIONS), len(STATES)))
    for state in STATES:
        kernel[state, :, 0] = RESET
        kernel[state, :, ADVANCE[state]] = 1 - RESET
    return kernel


def evaluate(kernel, policy):
    """Solve stationarity, then solve the anchored policy evaluation equations."""
    transition = kernel[STATES, policy]
    cost = COST[STATES, policy]
    identity = np.eye(len(STATES))
    equations = (identity - transition).T.copy()
    equations[-1] = 1
    rhs = np.zeros(len(STATES))
    rhs[-1] = 1
    occupancy = np.linalg.solve(equations, rhs)
    gain = occupancy @ cost
    equations = identity - transition
    equations[0] = identity[0]
    rhs = cost - gain
    rhs[0] = 0
    bias = np.linalg.solve(equations, rhs)
    return gain, bias


def enumerate_policies(kernel):
    best = None
    for choices in product(ACTIONS, repeat=len(STATES)):
        policy = np.array(choices)
        gain, _ = evaluate(kernel, policy)
        if best is None or gain < best[0]:
            best = (gain, policy)
    return best


def policy_iteration(kernel):
    policy = np.zeros(len(STATES), dtype=int)
    for count in range(1, 100):
        _, bias = evaluate(kernel, policy)
        scores = COST + kernel @ bias
        improved = scores.argmin(axis=1)
        keep = scores[STATES, policy] <= scores.min(axis=1) + 1e-12
        improved[keep] = policy[keep]
        if np.array_equal(policy, improved):
            return policy, count
        policy = improved
    raise RuntimeError("Policy iteration exceeded its sweep budget")


def rvi(kernel, tolerance=1e-10):
    bias = np.zeros(len(STATES))
    for count in range(1, 10001):
        scores = COST + kernel @ bias
        update = scores.min(axis=1)
        residual = update - bias
        if np.ptp(residual) <= tolerance:
            return scores.argmin(axis=1), count, residual.min(), residual.max()
        bias = update - update[0]
    raise RuntimeError("RVI exceeded its sweep budget")


def value_iteration(kernel, tolerance=1e-10):
    """Ordinary undiscounted finite-horizon sweeps, without recentering."""
    value = np.zeros(len(STATES))
    for horizon in range(1, 10001):
        scores = COST + kernel @ value
        extended = scores.min(axis=1)
        if np.ptp(extended - value) <= tolerance:
            return scores.argmin(axis=1), horizon
        value = extended
    raise RuntimeError("VI exceeded its horizon budget")


def modified_policy_iteration(kernel, evaluation_sweeps=3, tolerance=1e-10):
    """Choose one greedy policy, then reuse it for several evaluation sweeps."""
    bias = np.zeros(len(STATES))
    for iteration in range(1, 10001):
        scores = COST + kernel @ bias
        policy = scores.argmin(axis=1)
        if np.ptp(scores.min(axis=1) - bias) <= tolerance:
            return policy, iteration
        for _ in range(evaluation_sweeps):
            updated = COST[STATES, policy] + kernel[STATES, policy] @ bias
            bias = updated - updated[0]
    raise RuntimeError("Modified PI exceeded its iteration budget")


def fitted_rvi(kernel, knot_ages, tolerance=1e-10):
    """Fit a piecewise-linear relative value function to targets at fixed knots."""
    knots = np.asarray(knot_ages) - 1
    knot_bias = np.zeros(len(knots))
    for _ in range(10000):
        bias = np.interp(STATES, knots, knot_bias)
        targets = (COST[knots] + kernel[knots] @ bias).min(axis=1)
        if np.ptp(targets - knot_bias) <= tolerance:
            scores = COST + kernel @ bias
            residual = scores.min(axis=1) - bias
            return scores.argmin(axis=1), np.ptp(residual)
        knot_bias = targets - targets[0]
    raise RuntimeError("Fitted RVI exceeded its iteration budget")


def draw_data(rng, sweeps):
    """One independent successor and observed stage cost per pair per sweep."""
    uniforms = rng.random((sweeps, len(STATES), len(ACTIONS)))
    successor = np.where(uniforms < RESET, 0, ADVANCE[None, :, None])
    costs = np.broadcast_to(COST, successor.shape)
    return costs, successor


def tabular(costs, successors):
    q = np.zeros(costs.shape[1:])
    for visit, (cost, successor) in enumerate(zip(costs, successors), start=1):
        target = cost + q.min(axis=1)[successor] - q[0, 0]
        q += visit ** -0.65 * (target - q)
    return q


class QNetwork:
    """Scalar normalized age -> two tanh hidden layers -> two action costs."""
    def __init__(self, rng, width=16):
        self.features = np.linspace(-1, 1, len(STATES))[:, None]
        self.params = []
        for inputs, outputs in [(1, width), (width, width), (width, len(ACTIONS))]:
            self.params.extend([
                rng.normal(0, np.sqrt(2 / (inputs + outputs)), (inputs, outputs)),
                np.zeros(outputs),
            ])
        self.mean = [np.zeros_like(p) for p in self.params]
        self.variance = [np.zeros_like(p) for p in self.params]

    def forward(self, states):
        w1, b1, w2, b2, w3, b3 = self.params
        x = self.features[states]
        h1 = np.tanh(x @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        return x, h1, h2, h2 @ w3 + b3

    def train(self, states, actions, targets, step):
        x, h1, h2, predictions = self.forward(states)
        rows = np.arange(len(states))
        output_grad = np.zeros_like(predictions)
        output_grad[rows, actions] = (predictions[rows, actions] - targets) / len(rows)
        grad2 = (output_grad @ self.params[4].T) * (1 - h2**2)
        grad1 = (grad2 @ self.params[2].T) * (1 - h1**2)
        gradients = [x.T @ grad1, grad1.sum(0), h1.T @ grad2, grad2.sum(0),
                     h2.T @ output_grad, output_grad.sum(0)]
        for p, m, v, grad in zip(self.params, self.mean, self.variance, gradients):
            m *= 0.9
            m += 0.1 * grad
            v *= 0.999
            v += 0.001 * grad**2
            corrected_m = m / (1 - 0.9**step)
            corrected_v = v / (1 - 0.999**step)
            p -= 0.002 * corrected_m / (np.sqrt(corrected_v) + 1e-8)


def deep_q(costs, successors, rng, steps):
    """Uniform replay from a fixed, balanced simulator dataset."""
    network = QNetwork(rng)
    for step in range(1, steps + 1):
        if (step - 1) % 100 == 0:
            # Cache the frozen network outputs because every state fits in memory.
            frozen = network.forward(STATES)[-1]
        visits = rng.integers(len(successors), size=128)
        states = rng.integers(len(STATES), size=128)
        actions = rng.integers(len(ACTIONS), size=128)
        index = (visits, states, actions)
        targets = costs[index] + frozen.min(axis=1)[successors[index]] - frozen[0, 0]
        network.train(states, actions, targets, step)
    return network.forward(STATES)[-1]


def r_learning(rng, slots):
    """Online Schwartz R-learning in cost form, starting at age one."""
    q = np.zeros_like(COST)
    gain = 0.0
    state = 0
    for _ in range(slots):
        explore = rng.random() < 0.2
        action = rng.integers(len(ACTIONS)) if explore else q[state].argmin()
        successor = 0 if rng.random() < RESET[action] else ADVANCE[state]
        target = COST[state, action] - gain + q[successor].min()
        gain_error = target - q[state].min()
        q[state, action] += 0.02 * (target - q[state, action])
        if not explore:
            gain += 0.002 * gain_error
        state = successor
    return q.argmin(axis=1), gain


def bandit_ucb(rng, slots):
    """Independent one-slot delivery task. One observation per chosen arm."""
    counts = np.zeros(len(ACTIONS), dtype=int)
    mean_loss = np.zeros(len(ACTIONS))
    failure_price = 6.0
    loss_bound = failure_price + PRICE
    for slot in range(slots):
        if slot < len(ACTIONS):
            arm = slot
        else:
            bonus = np.sqrt(2 * np.log(slot + 1) / counts)
            arm = (mean_loss - bonus).argmin()
        failure = rng.random() >= RESET[arm]
        loss = (PRICE * arm + failure_price * failure) / loss_bound
        counts[arm] += 1
        mean_loss[arm] += (loss - mean_loss[arm]) / counts[arm]
    expected_costs = PRICE * ACTIONS + failure_price * (1 - RESET)
    allocation_gap = counts @ (expected_costs - expected_costs.min()) / slots
    return counts, allocation_gap


def show(name, kernel, policy, optimum):
    gain, _ = evaluate(kernel, policy)
    choices = "".join(map(str, policy))
    print(f"{name:14s} {choices}  {gain:.9f}  {gain - optimum:+.9f}")
    return gain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    parser.add_argument("--sweeps", type=int, default=4000)
    parser.add_argument("--steps", type=int, default=4000)
    args = parser.parse_args()
    if min(args.sweeps, args.steps) < 1:
        parser.error("Training budgets must be positive")
    kernel = transition_model()
    optimum, exact_policy = enumerate_policies(kernel)
    pi_policy, pi_count = policy_iteration(kernel)
    rvi_policy, rvi_count, low, high = rvi(kernel)
    print(f"PI evaluations={pi_count}, RVI backups={rvi_count}, gain interval=[{low:.12f}, {high:.12f}]")
    vi_policy, vi_count = value_iteration(kernel)
    mpi_policy, mpi_count = modified_policy_iteration(kernel)
    print(f"VI backups={vi_count}, modified PI improvement checks={mpi_count}")
    print("method         policy  average cost  gap")
    for name, policy in [("Idle", np.zeros_like(STATES)), ("Request", np.ones_like(STATES)),
                         ("Enumeration", exact_policy), ("VI", vi_policy), ("PI", pi_policy),
                         ("Modified PI", mpi_policy), ("RVI", rvi_policy)]:
        gain = show(name, kernel, policy, optimum)
        if name in ("VI", "PI", "Modified PI", "RVI"):
            assert abs(gain - optimum) < 1e-9
    assert low - 1e-12 <= optimum <= high + 1e-12
    for knots in ([1, 6], [1, 3, 6]):
        policy, full_span = fitted_rvi(kernel, knots)
        show(f"Fit {len(knots)} knots", kernel, policy, optimum)
        print(f"  ages={knots}, full Bellman residual span={full_span:.9f}")
    for seed in args.seeds:
        data_seed, learner_seed, online_seed, bandit_seed = np.random.SeedSequence(seed).spawn(4)
        costs, successors = draw_data(np.random.default_rng(data_seed), args.sweeps)
        table = tabular(costs, successors)
        neural = deep_q(costs, successors, np.random.default_rng(learner_seed), args.steps)
        for name, q in [("Table", table), ("Neural", neural)]:
            if not np.isfinite(q).all():
                raise RuntimeError(f"Nonfinite {name} estimates for seed {seed}")
            show(f"{name} {seed}", kernel, q.argmin(axis=1), optimum)
        slots = successors.size
        policy, gain_estimate = r_learning(np.random.default_rng(online_seed), slots)
        show(f"R-learning {seed}", kernel, policy, optimum)
        print(f"  online slots={slots}, final gain estimate={gain_estimate:.6f}")
        counts, gap = bandit_ucb(np.random.default_rng(bandit_seed), slots)
        print(f"  separate bandit: pulls={counts.tolist()}, pseudo-regret/slot={gap:.6f}")


if __name__ == "__main__":
    main()
