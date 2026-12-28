"""Active discovery of a synthetic, partially ordered linear Gaussian film DAG."""

from copy import deepcopy
from itertools import combinations, permutations

import numpy as np

NODES = ("조성", "습도", "열처리 온도", "코팅 속도", "결정화율", "박막 두께", "결함 밀도", "수명")
POLICIES = {"random": "무작위", "balanced": "균등 교차", "info": "정보 이득"}
N = len(NODES)
OUTCOME = N - 1
MIDDLE = (4, 5, 6)
ORDERS = tuple(permutations(MIDDLE))
ACTIONS = tuple((i, v) for i in range(OUTCOME) for v in (-2, 2))
WARM, BATCH = 24, 4


def _world(seed):
    """Rows are causes, columns are effects. Only the simulator sees this DAG."""
    rng = np.random.default_rng([seed, 1])
    weights = np.zeros((N, N))
    # Inputs affect different intermediate measurements in each simulated lab.
    order = rng.permutation(MIDDLE)
    for rank, child in enumerate(order):
        parents = list(rng.choice(4, size=rng.integers(1, 3), replace=False))
        if rank and (rank == 1 or rng.random() < 0.7):
            parents.append(rng.choice(order[:rank]))
        weights[parents, child] = rng.uniform(0.35, 0.95, len(parents)) * rng.choice(
            [-1, 1], len(parents)
        )
    parents = list(rng.choice(MIDDLE, size=rng.integers(1, 3), replace=False))
    if rng.random() < 0.5:
        parents.append(rng.integers(4))
    weights[parents, OUTCOME] = rng.uniform(0.35, 0.95, len(parents)) * rng.choice(
        [-1, 1], len(parents)
    )
    return weights, rng.uniform(0.5, 1.0, N)


def _sample(weights, noise_sd, rng, count, action=None):
    noise = rng.normal(size=(count, N)) * noise_sd
    if action is not None:
        node, value = action
        weights = weights.copy()
        weights[:, node] = 0  # do(X=value) removes its incoming mechanism.
        noise[:, node] = value
    return np.linalg.solve((np.eye(N) - weights).T, noise.T).T


def _families(child):
    """All allowed parent subsets and compatibility with each middle-node order."""
    candidates = [i for i in range(OUTCOME) if i != child]
    subsets = [s for k in range(4) for s in combinations(candidates, k)]
    mask = np.array([[i in s for i in range(N)] for s in subsets])
    compatible = []
    for order in ORDERS:
        earlier = set(range(4)) | set(order[: order.index(child)] if child in order else order)
        compatible.append([earlier.issuperset(s) for s in subsets])
    return mask, np.array(compatible)


FAMILIES = {j: _families(j) for j in (*MIDDLE, OUTCOME)}


def _softmax(scores):
    shift = scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores - shift)
    total = weights.sum(axis=-1, keepdims=True)
    return weights / total, (shift + np.log(total)).squeeze(-1)


def _fit(grams, counts):
    """Infer the joint MAP order and parent sets from observed sufficient statistics.

    Local models have beta | s² ~ N(0, s² I), s² ~ InvGamma(2, 0.5).
    Inactive columns have zero data and unit prior precision, contributing
    exactly zero to the log determinant. No latent coefficients enter this fit.
    """
    # The product of parent-prior normalizers is the same under all six orders.
    evidence = np.zeros(len(ORDERS))
    joint = np.zeros(len(ORDERS))
    local = {}
    for j, (mask, valid) in FAMILIES.items():
        gram = grams[j]
        precision = np.eye(N) + gram * mask[:, None, :] * mask[:, :, None]
        cross = gram[:, j] * mask
        beta = np.linalg.solve(precision, cross[..., None])[..., 0]
        shape = 2 + counts[j] / 2
        scale = 0.5 + 0.5 * (gram[j, j] - (cross * beta).sum(axis=1))
        score = -0.5 * np.linalg.slogdet(precision)[1] - shape * np.log(scale)
        score += mask.sum(axis=1) * np.log(0.4)
        scores = np.where(valid, score, -np.inf)
        prob, log_z = _softmax(scores)
        evidence += log_z
        joint += scores.max(axis=1)
        local[j] = beta, scale / (shape - 1), prob

    best = joint.argmax()
    order_prob, _ = _softmax(evidence)
    weights = np.zeros((N, N))
    variance = np.zeros((N, N, N))
    nodes = np.arange(N)
    noise_var = (grams[nodes, nodes, nodes] + 1) / (counts + 2)
    for j, (beta, residual, prob) in local.items():
        weights[:, j] = beta[prob[best].argmax()]
        # Disagreement among plausible direct mechanisms, marginalized over orders.
        p = order_prob @ prob
        noise_var[j] = p @ residual
        centered = beta - p @ beta
        variance[j] = (centered.T * p) @ centered
    return weights, variance, noise_var


def _information(weights, variance, noise_var):
    """Approximate local information for a ±2 intervention on each input or mediator."""
    # Compute E[XXᵀ | do(i)] under the fitted DAG, including propagated noise.
    system = np.tile(np.eye(N) - weights, (OUTCOME, 1, 1))
    idx = np.arange(OUTCOME)
    system[idx, :, idx] = np.eye(N)[:OUTCOME]
    transform = np.linalg.inv(system)
    second = np.tile(noise_var, (OUTCOME, 1))
    second[idx, idx] = 2.0**2
    moments = (transform.transpose(0, 2, 1) * second[:, None, :]) @ transform
    disagreement = np.einsum("iab,jab->ij", moments, variance)
    disagreement[idx, idx] = 0  # A clamped node yields no data about its own parents.
    return 0.5 * np.log1p(np.maximum(disagreement, 0) / noise_var).sum(axis=1)


def _edges(weights):
    return {tuple(pair) for pair in np.argwhere(weights != 0).tolist()}


def _pairs(edges):
    return [list(pair) for pair in sorted(edges)]


def _metrics(edges, truth):
    matched = len(edges & truth)
    return (
        matched / max(1, len(edges)),
        matched / len(truth),
        2 * matched / (len(edges) + len(truth)),
    )


def _grade(edges, truth, predicted, actual):
    precision, recall, f1 = _metrics(edges, truth)
    with np.errstate(over="raise", invalid="raise"):
        rmse = float(np.sqrt(np.mean((predicted - actual) ** 2)))
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "rmse": rmse,
        "null_rmse": float(np.sqrt(np.mean(actual**2))),
    }


class CausalLab:
    """One intervention costs one unit and produces four independent films."""

    def __init__(self, seed=0, budget=12):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if type(budget) is not int or not 1 <= budget <= 64:
            raise ValueError("budget must be an integer in [1, 64]")
        self._seed, self._budget = seed, budget
        self._truth, self._noise_sd = _world(seed)
        initial = _sample(self._truth, self._noise_sd, np.random.default_rng([seed, 2]), WARM)
        self._observations = initial.tolist()
        self._history = []
        self._grams = np.tile(initial.T @ initial, (N, 1, 1))
        self._counts = np.full(N, WARM)
        self._model = _fit(self._grams, self._counts)
        self._graphs = [_edges(self._model[0])]
        self._closed = False

    @property
    def done(self):
        return self._closed or len(self._history) >= self._budget

    def public(self):
        spent = len(self._history)
        return {
            "nodes": list(NODES),
            "actions": [] if self.done else [{"node": i, "value": v} for i, v in ACTIONS],
            "observations": deepcopy(self._observations),
            "history": deepcopy(self._history),
            "weights": self._model[0].tolist(),
            "edges": _pairs(self._graphs[-1]),
            "spent": spent,
            "remaining": self._budget - spent,
            "done": self.done,
        }

    def choose(self, policy):
        if self.done or policy not in POLICIES:
            raise ValueError("Closed lab or unknown policy")
        step = len(self._history)
        if policy == "random":
            rng = np.random.default_rng([self._seed, 4, step])
            node, value = ACTIONS[rng.integers(len(ACTIONS))]
        elif policy == "balanced":
            node = step % OUTCOME
            value = -2 if (step // OUTCOME) % 2 == 0 else 2
        else:
            node = int(_information(*self._model).argmax())
            # Symmetric model means both signs have the same expected information.
            value = -2 if sum(r["value"] for r in self._history if r["node"] == node) >= 0 else 2
        return {"node": node, "value": value}

    def step(self, action):
        if self.done or not isinstance(action, dict) or action.keys() != {"node", "value"}:
            raise ValueError("Expected one intervention in an open lab")
        node, value = action["node"], action["value"]
        if type(node) is not int or type(value) not in (int, float) or (node, value) not in ACTIONS:
            raise ValueError("Select a node 0–6 and a value of -2 or 2")
        value = int(value)
        trial = sum(r["node"] == node and r["value"] == value for r in self._history)
        # Same action and repeat index share noise across policies, even in different order.
        rng = np.random.default_rng([self._seed, 3, node, int(value > 0), trial])
        samples = _sample(self._truth, self._noise_sd, rng, BATCH, (node, value))
        eligible = np.arange(N) != node
        self._grams[eligible] += samples.T @ samples
        self._counts[eligible] += BATCH
        self._model = _fit(self._grams, self._counts)
        old, new = self._graphs[-1], _edges(self._model[0])
        self._graphs.append(new)
        self._history.append(
            {
                "node": node,
                "value": value,
                "samples": samples.tolist(),
                "mean": samples.mean(0).tolist(),
                "added": _pairs(new - old),
                "removed": _pairs(old - new),
            }
        )

    def evaluate(self):
        """Close first. Score held-out population means, never noisy training outcomes."""
        self._closed = True
        truth = _edges(self._truth)
        curve = [_metrics(g, truth)[2] for g in self._graphs]
        # In a DAG, the sum of all directed path products is the total causal effect.
        actual = np.linalg.inv(np.eye(N) - self._truth)[:-1, OUTCOME]
        predicted = np.linalg.inv(np.eye(N) - self._model[0])[:-1, OUTCOME]
        effects = [
            {
                "node": i,
                "value": sign,
                "predicted": float(sign * predicted[i]),
                "actual": float(sign * actual[i]),
            }
            for i in range(OUTCOME)
            for sign in (-1, 1)
        ]
        return {
            **_grade(self._graphs[-1], truth, predicted, actual),
            "curve": curve,
            "first_hit": next((i for i, score in enumerate(curve) if score >= 0.8), None),
            "truth": _pairs(truth),
            "effects": effects,
            "revisions": sum(bool(row["added"] or row["removed"]) for row in self._history),
        }

    def grade_submission(self, answer):
        """Score an independently submitted DAG and +1 effects after closing."""
        if not self._closed:
            raise ValueError("Evaluate the lab before grading submissions")
        if not isinstance(answer, dict) or answer.keys() != {"edges", "effects"}:
            raise ValueError("Submit edges and effects")
        pairs, effects = answer["edges"], answer["effects"]
        if not isinstance(pairs, list) or len(pairs) > 12:
            raise ValueError("Expected up to 12 edges")
        graph = np.zeros((N, N), dtype=int)
        for edge in pairs:
            if (
                not isinstance(edge, list)
                or len(edge) != 2
                or any(type(i) is not int for i in edge)
            ):
                raise ValueError("Expected two node indices per edge")
            i, j = edge
            if not 0 <= i < OUTCOME or not 4 <= j < N or i == j or graph[i, j]:
                raise ValueError("Invalid or duplicate edge")
            graph[i, j] = 1
        if graph.sum(axis=0).max() > 3 or np.linalg.matrix_power(graph, N).any():
            raise ValueError("Expected a DAG with at most three parents per node")
        if (
            not isinstance(effects, list)
            or len(effects) != OUTCOME
            or any(type(x) not in (int, float) for x in effects)
        ):
            raise ValueError("Expected seven numeric effects at +1")
        try:
            predicted = np.array(effects, dtype=float)
            if not np.isfinite(predicted).all():
                raise ValueError("Expected finite effects")
            actual = np.linalg.inv(np.eye(N) - self._truth)[:-1, OUTCOME]
            return _grade(_edges(graph), _edges(self._truth), predicted, actual)
        except (OverflowError, FloatingPointError) as error:
            raise ValueError("Effect magnitude exceeds the scoring range") from error
