"""Reduce BF16 common-input tensor observations, one committed sample at a time."""
from collections import defaultdict
from dataclasses import dataclass
import math


ROLES = {"fwd": ("A", "W", "Y"), "dgrad": ("dY", "W", "dA/dX"), "wgrad": ("dY", "A", "dW")}
DIRECTIONS = {"fwd": "前向", "dgrad": "反向dX", "wgrad": "反向dW"}
POPULATIONS = ("全部坐标", "BF16参考值非零")
DIMS = ("层号", "专家号", "模块族", "GEMM", "张量组件", "样本范围")
FINAL = ("首次覆盖步", "末次观测步", "累计坐标数", "样本加权累计E[Δ]", "累计β",
         "负值步数", "有效步数", "负值步占比", "累计正交误差", "累计总误差")
STEP = ("本步坐标数", "本步参考能量", "本步E[Δ]", "逐步β", "逐步正交误差", "逐步总误差")


def checked_moments(pair):
    if len(pair) != 2:
        raise ValueError("expected all and reference-nonzero tensor populations")
    for vector in pair:
        if len(vector) != 5 or any(not math.isfinite(v) for v in vector):
            raise ValueError("invalid tensor moments")
        n, total, energy, cross, err = vector
        if n < 0 or int(n) != n or energy < 0 or err < 0 or (n == 0 and any(vector[1:])):
            raise ValueError("invalid tensor count or energy")
    # Removing zero references leaves their energy and inner product unchanged.
    # Masked and unmasked FP64 reductions can round their sums differently.
    all_vals, nz_vals = pair
    dot_tolerance = 1e-13 * math.sqrt(all_vals[2]) * math.sqrt(all_vals[4])
    if (nz_vals[0] > all_vals[0] or not math.isclose(all_vals[2], nz_vals[2], rel_tol=1e-10)
            or not math.isclose(all_vals[3], nz_vals[3], rel_tol=1e-10, abs_tol=dot_tolerance)):
        raise ValueError("inconsistent nonzero population")


@dataclass
class Prefix:
    first: int = 0
    last: int = 0
    count: int = 0
    total: float = 0.
    energy: float = 0.
    cross: float = 0.
    perpendicular: float = 0.
    error_energy: float = 0.
    negative: int = 0
    valid: int = 0

    def update(self, step, moments):
        n, total, energy, cross, err = moments
        n = int(n)
        if n:
            if not self.count:
                self.first = step
            self.count += n
            self.total += total
            self.last = step
        beta = orth = relative = None
        if energy:
            beta = cross / energy
            parallel_energy = beta * cross
            remaining = err - parallel_energy
            if remaining < -1e-10 * max(err, parallel_energy):
                raise ValueError("inconsistent tensor inner product and energies")
            orth_energy = max(0., remaining)
            orth, relative = orth_energy / energy, err / energy
            self.negative += int(beta < 0)
            self.valid += 1
            self.energy += energy
            self.cross += cross
            self.perpendicular += orth_energy
            self.error_energy += err
        return n, energy, total / n if n else None, beta, orth, relative

    def final(self):
        energy = self.energy
        return (self.first if self.count else None, self.last or None, self.count,
                self.total/self.count if self.count else None, self.cross/energy if energy else None,
                self.negative, self.valid, self.negative/self.valid if self.valid else None,
                self.perpendicular/energy if energy else None, self.error_energy/energy if energy else None)


def add_tensor_step(rows, step, prefixes, add):
    """Pool raw pairs within each scope before the per-step projection."""
    groups = defaultdict(list)
    for row in rows:
        if row["band"] != "all":
            continue
        proj, direction = row["module"], row["operation"]
        seen = set()
        sampled = [0, 0]
        for point in row["tensor_points"]:
            layer, expert = point["layer"], point["expert"]
            key = layer, expert
            if key in seen or type(layer) is not int or layer < 0 or (expert is not None and
                    (type(expert) is not int or expert < 0)):
                raise ValueError("invalid or duplicate tensor point")
            seen.add(key)
            scopes = [(layer, None, proj), (None, None, proj), (layer, None, "全部"), (None, None, "全部")]
            if expert is not None:
                scopes.append((layer, expert, proj))
            for role, pair in zip(ROLES[direction], point["moments"], strict=True):
                checked_moments(pair)
                if role == ROLES[direction][-1]:
                    for i in range(2):
                        sampled[i] += int(pair[i][0])
                uses = [DIRECTIONS[direction]]
                if role in ("A", "W", "dY"):
                    uses.append("跨用途合并")
                for scope in scopes:
                    for use in uses:
                        for pop, vector in zip(POPULATIONS, pair):
                            groups[scope + (use, role, pop)].append(vector)
        if sampled != [row["raw"]["n"], row["nonzero_raw"]["n"]]:
            raise ValueError(f"tensor output counts differ from GEMM at step {step}: {proj}/{direction}")
    for dims in prefixes:
        if dims in groups:
            continue
        state = prefixes[dims]
        add("张量指标_逐步", step, dims + (0, 0., None, None, None, None) + state.final())
    for dims, vectors in groups.items():
        moments = tuple(math.fsum(column) for column in zip(*vectors))
        if dims not in prefixes:
            prefixes[dims] = Prefix()
        state = prefixes[dims]
        current = state.update(step, moments)
        add("张量指标_逐步", step, dims + current + state.final())


def finish_tensors(prefixes, step, add):
    for dims, state in prefixes.items():
        add("张量指标_汇总", step, dims + state.final())
