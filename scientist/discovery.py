"""Blinded, sequential discrimination of noisy synthetic response laws."""

from itertools import product

import numpy as np

POLICIES = {"random": "무작위", "balanced": "균등 배치", "info": "정보 이득"}
K = np.array([0.3, 0.5, 0.7])
NOISE = 0.12
PRIOR = np.array([0.0, 1.0])
PRIOR_PRECISION = np.diag([0.3**-2, 0.2**-2])


def _grid(level, held_out=False):
    # Interleaved grids keep every validation point outside the action space.
    xs = range(-9, 10, 2) if held_out else range(-10, 11, 2)
    zs = range(-5, 6, 2) if held_out else range(-6, 7, 2)
    branches = (1, -1) if level == 5 else (1,)
    return np.array([(x / 10, 3 * z / 20, d) for d, z, x in product(branches, zs, xs)])


def _catalog(level, grid):
    """Four public shapes per level, each evaluated at all three candidate k values."""
    x, z, d = grid.T
    k = K[:, None]
    u = x / (1 + 0.3 * x)
    if level == 1:
        base = x + k * z
        laws = [
            ("선형", "x + kz", base),
            ("이차 곡률", "x + kz + 0.45x²", base + 0.45 * x**2),
            ("상호작용", "x + kz + 0.65xz", base + 0.65 * x * z),
            ("포화", "tanh(1.8x) + kz", np.tanh(1.8 * x) + k * z),
        ]
    elif level == 2:
        laws = [
            ("아레니우스", "u + kz", u + k * z),
            ("온도 지수", "x + kz", x + k * z),
            ("온도 거듭제곱", "ln(1 + 0.3x)/0.3 + kz", np.log1p(0.3 * x) / 0.3 + k * z),
            ("활성화 장벽 변화", "u + kz/(1 + 0.3x)", u + k * z / (1 + 0.3 * x)),
        ]
    elif level == 3:
        r, t = u + k * z, 0.4 * u - k * z
        laws = [
            ("병렬 반응", "ln((exp(r) + exp(t))/2)", np.logaddexp(r, t) - np.log(2)),
            ("직렬 반응", "−ln((exp(−r) + exp(−t))/2)", np.log(2) - np.logaddexp(-r, -t)),
            ("빠른 경로 지배", "max(r, t)", np.maximum(r, t)),
            ("느린 경로 지배", "min(r, t)", np.minimum(r, t)),
        ]
    elif level == 4:
        laws = [
            ("순위 유지", "x + kz", x + k * z),
            ("중앙 역전", "x + kxz", x + k * x * z),
            ("임계점 이동", "x + k(x − 0.45)z", x + k * (x - 0.45) * z),
            ("포화 역전", "x + k tanh(3x)z", x + k * np.tanh(3 * x) * z),
        ]
    else:
        v = x + k * z
        laws = [
            ("단일 전이", "tanh(4v)", np.tanh(4 * v)),
            ("전이점 이력", "tanh(4(v − 0.25d))", np.tanh(4 * (v - 0.25 * d))),
            ("기준선 이력", "tanh(4v) + 0.3d", np.tanh(4 * v) + 0.3 * d),
            ("구간 선형 이력", "clip(2(v − 0.25d), −1, 1)", np.clip(2 * (v - 0.25 * d), -1, 1)),
        ]
    names, equations, shapes = zip(*laws)
    return names, equations, np.array(shapes)


def _legend(level):
    expressions = {
        1: "상대 응답",
        2: "로그 속도, u=x/(1+0.3x)",
        3: "로그 속도, u=x/(1+0.3x), r=u+kz, t=0.4u−kz",
        4: "상대 안정성",
        5: "상태 응답, v=x+kz",
    }
    return {
        "x": "제어 변수" if level == 1 else "상대 온도 편차",
        "z": "조성 편차",
        "branch": "방향 d (+1 가열, −1 냉각)" if level == 5 else "방향 고정 (+1)",
        "y": expressions[level],
        "parameters": "y=a+s·f+ε, k ∈ {0.3,0.5,0.7}, ε 표준편차 0.12",
    }


def _fit(shapes, observations):
    """Posterior over (law, k), integrating out the intercept and scale analytically."""
    ids = [row["id"] - 1 for row in observations]
    y = np.array([row["y"] for row in observations])
    values = shapes[..., ids]
    design = np.stack((np.ones_like(values), values), axis=-1)
    transposed = np.swapaxes(design, -2, -1)
    precision = PRIOR_PRECISION + transposed @ design / NOISE**2
    covariance = np.linalg.inv(precision)
    residual = y - design @ PRIOR
    rhs = (transposed @ residual[..., None]) / NOISE**2
    delta = (covariance @ rhs)[..., 0]
    deviation = (residual**2).sum(axis=-1) / NOISE**2 - (delta * rhs[..., 0]).sum(axis=-1)
    evidence = -0.5 * (np.linalg.slogdet(precision)[1] + deviation)
    posterior = np.exp(evidence - evidence.max())
    return posterior / posterior.sum(), PRIOR + delta, covariance


def _information(shapes, posterior, parameters, covariance):
    """Gaussian moment approximation to I(law; next response | observations)."""
    design = np.stack((np.ones_like(shapes), shapes), axis=-1)
    means = (design @ parameters[..., None])[..., 0]
    variances = NOISE**2 + (design * (design @ covariance)).sum(axis=-1)
    mass = posterior.sum(axis=1, keepdims=True)
    conditional = posterior / np.where(mass > 0, mass, 1)
    within_mean = (conditional[..., None] * means).sum(axis=1)
    within_var = (
        conditional[..., None] * (variances + (means - within_mean[:, None, :]) ** 2)
    ).sum(axis=1)
    grand_mean = (mass * within_mean).sum(axis=0)
    grand_var = (mass * (within_var + (within_mean - grand_mean) ** 2)).sum(axis=0)
    return 0.5 * (np.log(grand_var) - (mass * np.log(np.maximum(NOISE**2, within_var))).sum(axis=0))


class DiscoveryLab:
    """The same warm observations and per-grid measurement errors for every planner."""

    def __init__(self, seed=0, budget=8):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if type(budget) is not int or not 1 <= budget <= 40:
            raise ValueError("budget must be an integer in [1, 40]")
        self.level = seed % 5 + 1
        self._seed, self._budget = seed, budget
        self._grid = _grid(self.level)
        self._names, self._equations, self._shapes = _catalog(self.level, self._grid)
        world = np.random.default_rng([seed, 21])
        self._truth = (int(world.integers(4)), int(world.integers(len(K))))
        self._params = world.normal(PRIOR, [0.3, 0.2])
        a, s = self._params
        errors = np.random.default_rng([seed, 22]).normal(0, NOISE, len(self._grid))
        self._values = a + s * self._shapes[self._truth] + errors
        warm = [
            i
            for i, (x, z, d) in enumerate(self._grid)
            if abs(x) == 0.2 and abs(z) == 0.3 and d == 1
        ]
        self._initial = [{"id": i + 1, "y": float(self._values[i])} for i in warm]
        self._history = []
        self._open = np.ones(len(self._grid), dtype=bool)
        self._open[warm] = False
        self._closed = False
        self._update()

    def _update(self):
        self._fit = _fit(self._shapes, self._initial + self._history)
        prob, coefficients, _ = self._fit
        self._models = []
        for i, name in enumerate(self._names):
            j = int(prob[i].argmax())
            a, s = coefficients[i, j]
            self._models.append(
                {
                    "name": name,
                    "probability": float(prob[i].sum()),
                    "equation": f"y = a + s·({self._equations[i]})",
                    "k": float(K[j]),
                    "a": float(a),
                    "s": float(s),
                }
            )
        self._models.sort(key=lambda model: -model["probability"])

    @property
    def done(self):
        return self._closed or len(self._history) >= self._budget

    def public(self):
        spent = len(self._history)
        return {
            "level": self.level,
            "legend": _legend(self.level),
            "grid": [
                {"id": i + 1, "x": float(x), "z": float(z), "branch": int(d)}
                for i, (x, z, d) in enumerate(self._grid)
            ],
            "actions": []
            if self.done
            else [{"id": i + 1} for i in np.flatnonzero(self._open).tolist()],
            "observations": [r.copy() for r in self._initial],
            "history": [r.copy() for r in self._history],
            "models": [m.copy() for m in self._models],
            "hypothesis": self._models[0]["name"],
            "spent": spent,
            "remaining": self._budget - spent,
            "done": self.done,
        }

    def choose(self, policy):
        if self.done or policy not in POLICIES:
            raise ValueError("Closed lab or unknown policy")
        candidates = np.flatnonzero(self._open)
        if policy == "random":
            rng = np.random.default_rng([self._seed, 23, len(self._history)])
            i = rng.choice(candidates)
        elif policy == "balanced":
            diff = self._grid[candidates, None] - self._grid[None, ~self._open]
            distance = np.square(diff).sum(axis=2).min(axis=1)
            i = candidates[distance.argmax()]
        else:
            gain = _information(self._shapes, *self._fit)
            i = candidates[gain[candidates].argmax()]
        return {"id": int(i) + 1}

    def step(self, action):
        if self.done or not isinstance(action, dict) or action.keys() != {"id"}:
            raise ValueError("Expected one measurement in an open lab")
        number = action["id"]
        if (
            type(number) is not int
            or not 1 <= number <= len(self._grid)
            or not self._open[number - 1]
        ):
            raise ValueError("Select an unmeasured grid ID")
        self._open[number - 1] = False
        row = {
            "id": number,
            "y": float(self._values[number - 1]),
            "before": self._models[0]["name"],
        }
        self._history.append(row)
        self._update()
        row["after"] = self._models[0]["name"]

    def _validation(self, model):
        grid = _grid(self.level, held_out=True)
        _, _, shapes = _catalog(self.level, grid)
        actual = self._params[0] + self._params[1] * shapes[self._truth]
        law = self._names.index(model["name"])
        estimated_shape = shapes[law, K.tolist().index(model["k"])]
        with np.errstate(over="raise", invalid="raise"):
            predicted = float(model["a"]) + float(model["s"]) * estimated_shape
            rmse = float(np.sqrt(np.mean((predicted - actual) ** 2)))
        return (
            {
                "correct": law == self._truth[0],
                "rmse": rmse,
                "nrmse": rmse / float(actual.std()),
            },
            grid,
            predicted,
            actual,
        )

    def evaluate(self):
        self._closed = True
        winner = self._models[0]
        score, grid, predicted, actual = self._validation(winner)
        return {
            **score,
            "truth": self._names[self._truth[0]],
            "hypothesis": winner["name"],
            "revisions": sum(r["before"] != r["after"] for r in self._history),
            "test": [
                {
                    "x": float(x),
                    "z": float(z),
                    "branch": int(d),
                    "predicted": float(estimate),
                    "actual": float(target),
                }
                for (x, z, d), estimate, target in zip(grid, predicted, actual)
            ],
        }

    def grade_submission(self, answer):
        """Score a separate law and coefficients without changing the shared fit."""
        if not self._closed:
            raise ValueError("Evaluate the lab before grading submissions")
        if not isinstance(answer, dict) or answer.keys() != {"name", "k", "a", "s"}:
            raise ValueError("Submit name, k, a and s")
        if type(answer["name"]) is not str or answer["name"] not in self._names:
            raise ValueError("Select a law offered at this level")
        if any(type(answer[key]) not in (int, float) for key in ("k", "a", "s")):
            raise ValueError("Expected numeric coefficients")
        if answer["k"] not in K.tolist():
            raise ValueError("k must be 0.3, 0.5 or 0.7")
        try:
            if not np.isfinite([float(answer["a"]), float(answer["s"])]).all():
                raise ValueError("Expected finite coefficients")
            score, _, _, _ = self._validation(answer)
            return score
        except (OverflowError, FloatingPointError) as error:
            raise ValueError("Coefficient magnitude exceeds the scoring range") from error
