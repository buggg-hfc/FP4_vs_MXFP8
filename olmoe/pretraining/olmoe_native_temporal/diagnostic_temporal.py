"""Integrate rank-local accumulator I/O with the native trainer's collective boundaries."""


def _check_all_ranks(error, world):
    if world > 1:
        import torch.distributed as dist

        errors = [None] * world
        dist.all_gather_object(errors, error)
    else:
        errors = [error]
    errors = [msg for msg in errors if msg]
    if errors:
        raise RuntimeError("Temporal tensor capture failed: " + " | ".join(errors))


class TrainingCapture:
    def __init__(self, state, rank, world):
        self.state, self.rank, self.world = state, rank, world
        self.error = None

    def _run_local(self, operation, *args):
        # Expert hooks do not run in the same order or number on every rank.
        # Record a local disk/capture failure and report it collectively only
        # after all ranks leave the original model's forward/backward collectives.
        if self.error is None:
            try:
                operation(*args)
            except Exception as exc:
                self.error = f"rank {self.rank}: {type(exc).__name__}: {exc}"

    def begin(self, step):
        self._run_local(self.state.begin, step)

    def observe(self, scheme, name, direction, reference, estimate):
        self._run_local(self.state.observe, scheme, name, direction, reference, estimate)

    def finish(self):
        self._run_local(self.state.finish)
        _check_all_ranks(self.error, self.world)

    def snapshot(self, folder, step):
        # save_state already gathers failures on every rank before commit.
        self.state.snapshot(folder, step)


def open_capture(output, rank, world, committed, step, plan):
    from temporal_state import TemporalState

    error = None
    state = None
    try:
        state = TemporalState(output, rank, dtype=plan["temporal"]["dtype"],
                              chunk_elements=plan.get("tensor_chunk_elements", 262144))
        state.restore(committed, step)
        if step:
            from diagnostic_plan import sample_operators
            # The model and the accumulator must span exactly the same observed schedule.
            # The last update of the whole schedule may be off the regular grid.
            import json
            total = json.loads((output / "run.json").read_text(encoding="utf-8"))["steps"]
            expected = [s for s in range(1, step + 1) if sample_operators(plan, s, total)]
            if state.steps != expected:
                raise ValueError(f"recorded temporal samples {state.steps} differ from expected {expected}")
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    _check_all_ranks(error, world)
    return TrainingCapture(state, rank, world)
