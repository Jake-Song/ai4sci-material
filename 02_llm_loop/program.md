# Task

You are the proposer in a research loop. `RUN/workspace/candidate.py` learns a pair energy u(r) from
1024 distances with their energies and radial forces (0.85 <= r <= 2.5, reduced units). In each
trial, edit only that file, making one coherent change that you expect to lower the force error.
Then submit it from the repository root:

```sh
.venv/bin/python 02_llm_loop/loop.py step RUN --hypothesis "..." --change "..." --risk "..."
```

The harness scores the change, keeps or reverts it, and logs it. `loop.py history RUN` shows all
previous trials. The trial budget is 5. Do not run or score candidates in any other way, because
that would be an uncounted trial.

# How you are scored

- Each candidate is trained with 8 seeds. The seed changes both the initial weights and part of
  the training distances.
- Score: Cartesian force MAE on frames of a 100-atom molecular dynamics run. Lower is better.
- A change is kept only if the mean paired log error ratio against the current best is below zero
  by two standard errors. A small gain that is within seed noise is reverted.
- Every seed must also pass these gates:
  - energy drift in 1000 NVE steps <= 1e-4 per atom
  - training <= 12 CPU seconds (the baseline takes about 3 to 5)
  - energy and force evaluation <= 4 times the cost of the analytic reference (baseline about 2)
  - energy and force are zero at r = 2.5
  - u for one distance does not depend on the other distances in the batch

# Rules

- Keep the interface: `fit(r, u, f, seed)` returns an `nn.Module` that maps a 1-D float64 tensor of
  distances to energies of the same shape. The harness computes forces as -du/dr by autograd.
- Import only `torch` and `math`. No file, network or process access.
- The point is to improve a learned, generic approximator. The data come from a textbook-style
  potential, so do not write down a guessed closed form, and do not use fixed high inverse powers
  of r (such as r**-6 or r**-12) as inputs, outputs, baselines or loss terms.
- Use the history. Do not repeat an idea that already failed, and say what the evidence suggests.
