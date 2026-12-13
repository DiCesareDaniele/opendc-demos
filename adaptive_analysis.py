"""Check, run and analyse the adaptive-checkpointing experiments.

Usage, from a notebook in the repository root:

    import adaptive_analysis as aa
    e = aa.Experiment("experiments/report/E1_facebook.json")
    e.check()              # unknown keys, merged entries, units, tracker limits
    e.run(parallelism=4)   # opendc --strict run; raises if OpenDC fails
    r = e.results()        # one row per (failure model, policy): mean and sd over seeds
    aa.table(r)
    aa.plot_waste(r)
    aa.plot_windows(r)

Labels come from the JSON itself, so they always match the scenario ids:
S[15m] = static every 15 min; Y[12h] / D[12h] = adaptive Young / Daly with a 12 h window;
"max 1h", "min 5m", "M0 24h" = non-default maxInterval, minInterval, priorMtbf.

Metrics, in minutes per task unless noted. They are computed over the tasks that completed under
every policy and seed of the same failure model (the "common set"), so every policy is scored on
the same tasks:

    waste      failure_delay + checkpoint_delay (lost work + time spent writing snapshots)
    waste_pct  sum(waste) / sum(task duration) * 100
    total      scheduling_delay + failure_delay + checkpoint_delay
    sla_pct    % of tasks whose total delay exceeds 120 min
    vs_best    (waste - waste of the best static policy) / that, in %
    terminated tasks killed after maxNumFailures failures (counted over all tasks)
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

OPENDC = "OpenDCExperimentRunner/bin/opendc"
OUTPUT = Path("output")
MAX_WINDOW_MS = 7 * 86_400_000  # HostFailureTracker limit since opendc a8ab2d72
SLA_MIN = 120

# --------------------------------------------------------------------------------------------
# Durations, parsed the way OpenDC parses TimeDelta strings ("15 minutes", "1h", "7 days").
# --------------------------------------------------------------------------------------------

_NUM = r"\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
_TIME_UNITS = [
    (r"\s*(?:n|nano)\s*(?:s|sec|second)s?\s*", 1e-6, re.I),
    (r"\s*(?:u|micro)\s*(?:s|sec|second)s?\s*", 1e-3, re.I),
    (r"\s*(?:m|milli)\s*(?:s|sec|second)s?\s*", 1.0, re.I),
    (r"\s*(?:s|sec|second)s?\s*", 1e3, re.I),
    (r"\s*(?:m|min|Min|minute|Minute)s?\s*", 6e4, 0),
    (r"\s*(?:h|hour|Hour)s?\s*", 3.6e6, 0),
    (r"\s*(?:d|day|Day)s?\s*", 8.64e7, 0),
    (r"\s*(?:w|week|Week)s?\s*", 6.048e8, 0),
]


def parse_time(value) -> float:
    """Milliseconds. A bare number is milliseconds, as in OpenDC."""
    if isinstance(value, bool):
        raise ValueError(f"not a duration: {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value)
    for unit, ms, flags in _TIME_UNITS:
        m = re.fullmatch(_NUM + unit, text, flags)
        if m:
            return float(m.group(1)) * ms
    raise ValueError(f"not a duration OpenDC understands: {value!r}")


def fmt_time(ms: float) -> str:
    """15m, 90m, 12h, 48h, 3d, 7d."""
    for unit, size in (("d", 86_400_000), ("h", 3_600_000), ("m", 60_000), ("s", 1_000)):
        if unit == "d" and ms < 3 * 86_400_000:
            continue
        q = ms / size
        if q >= 1 and abs(q - round(q)) < 1e-9:
            return f"{round(q)}{unit}"
    return f"{ms / 60_000:g}m"


# --------------------------------------------------------------------------------------------
# What OpenDC accepts (opendc-sdk-model), with its defaults. OpenDC ignores unknown keys unless
# --strict is given, and stores failure and checkpoint models in a Set: two entries that are equal
# after defaults are filled in become one scenario, and every later scenario id shifts.
# --------------------------------------------------------------------------------------------

_EXPERIMENT_KEYS = {
    "name", "topologies", "workloads", "allocationPolicies", "failureModels", "maxNumFailures",
    "checkpointModels", "exportModels", "runs", "initialSeed",
}
_CHECKPOINT_KEYS = {
    "none": set(),
    "static": {"interval", "duration", "intervalScaling"},
    "adaptive": {"model", "duration", "windowSize", "priorMtbf", "minInterval", "maxInterval"},
}
_FAILURE_KEYS = {
    "none": set(),
    "trace": {"source", "startPoint", "repeat"},
    "inline-trace": {"failures", "startPoint", "repeat"},
    "prefab": {"prefabName"},
    "custom": {"interArrival", "duration", "hostFraction"},
    "phased": {"phases", "repeat"},
}
_CUSTOM_KEYS = {"interArrival", "duration", "hostFraction"}
_DIST_KEYS = {
    "constant": {"value"}, "exponential": {"mean"}, "gamma": {"shape", "scale"},
    "log-normal": {"scale", "shape"}, "normal": {"mean", "std"}, "pareto": {"scale", "shape"},
    "uniform": {"upper", "lower"}, "weibull": {"alpha", "beta"},
}
_EXPORT_KEYS = {"exportInterval", "printFrequency", "columns", "filesToExport"}

_STATIC_DEFAULTS = {"interval": "1 hour", "duration": "5 min", "intervalScaling": 1.0}
_ADAPTIVE_DEFAULTS = {
    "model": "young", "duration": "5 min", "windowSize": "12 hours", "priorMtbf": "6 hours",
    "minInterval": "1 min", "maxInterval": "12 hours",
}


def _norm_checkpoint(c: dict) -> tuple:
    t = c.get("type")
    if t == "none":
        return ("none",)
    if t == "static":
        v = {**_STATIC_DEFAULTS, **c}
        return ("static", parse_time(v["interval"]), parse_time(v["duration"]), float(v["intervalScaling"]))
    if t == "adaptive":
        v = {**_ADAPTIVE_DEFAULTS, **c}
        return ("adaptive", v["model"], parse_time(v["duration"]), parse_time(v["windowSize"]),
                parse_time(v["priorMtbf"]), parse_time(v["minInterval"]), parse_time(v["maxInterval"]))
    raise ValueError(f"unknown checkpoint model type {t!r}")


def _norm_dist(d: dict) -> tuple:
    return (d["type"],) + tuple(sorted((k, float(v)) for k, v in d.items() if k != "type"))


def _norm_custom(f: dict) -> tuple:
    return tuple(_norm_dist(f[k]) for k in ("interArrival", "duration", "hostFraction"))


def _norm_failure(f: dict) -> tuple:
    t = f.get("type")
    if t == "none":
        return ("none",)
    if t == "trace":
        return ("trace", json.dumps(f["source"], sort_keys=True), float(f.get("startPoint", 0.0)),
                bool(f.get("repeat", True)))
    if t == "custom":
        return ("custom",) + _norm_custom(f)
    if t == "phased":
        return ("phased", bool(f.get("repeat", True))) + tuple(
            (parse_time(p.get("duration", "1 hour")),) + _norm_custom(p["failures"]) for p in f["phases"])
    return (t, json.dumps(f, sort_keys=True))


# --------------------------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------------------------

def _dist_label(d: dict) -> str:
    t = d.get("type")
    if t == "exponential":
        return f"Exp({d['mean']:g}h)"
    if t == "weibull":
        return f"Wbl(k={d['alpha']:g})"
    if t == "constant":
        return f"{d['value']:g}"
    return t or "?"


def _failure_label(f: dict) -> str:
    t = f.get("type")
    if t == "trace":
        stem = Path(str(f["source"].get("name", f["source"].get("path", "trace")))).stem
        return re.sub(r"_(user|operator)_reported$", "", stem)
    if t == "custom":
        frac = f["hostFraction"]
        share = f" {frac['value'] * 100:g}%" if frac.get("type") == "constant" else ""
        return _dist_label(f["interArrival"]) + share
    if t == "phased":
        parts = "/".join(fmt_time(parse_time(p.get("duration", "1 hour"))) for p in f["phases"])
        return f"phased {parts}" + ("" if f.get("repeat", True) else " once")
    return t or "?"


def _policy_info(c: dict, common_delta: float) -> dict:
    n = _norm_checkpoint(c)
    info = {"kind": n[0], "model": None, "window_h": np.nan, "interval_min": np.nan, "extras": ""}
    if n[0] == "none":
        info["label"] = "none"
        return info
    extras = []
    if n[0] == "static":
        _, interval, delta, scaling = n
        info["interval_min"] = interval / 60_000
        label = f"S[{fmt_time(interval)}]"
        if scaling != 1.0:
            extras.append(f"x{scaling:g}")
    else:
        _, model, delta, window, prior, tmin, tmax = n
        info["model"] = model
        info["window_h"] = window / 3_600_000
        label = f"{'D' if model == 'daly' else 'Y'}[{fmt_time(window)}]"
        if tmax != parse_time(_ADAPTIVE_DEFAULTS["maxInterval"]):
            extras.append(f"max {fmt_time(tmax)}")
        if tmin != parse_time(_ADAPTIVE_DEFAULTS["minInterval"]):
            extras.append(f"min {fmt_time(tmin)}")
        if prior != parse_time(_ADAPTIVE_DEFAULTS["priorMtbf"]):
            extras.append(f"M0 {fmt_time(prior)}")
    if delta != common_delta:
        extras.append(f"δ {fmt_time(delta)}")
    info["extras"] = ", ".join(extras)
    info["label"] = label[:-1] + (", " + info["extras"] if extras else "") + "]"
    return info


# --------------------------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------------------------

class Experiment:
    """One experiment JSON: its scenarios, labels, outputs and results."""

    def __init__(self, path, failure_labels: list[str] | None = None):
        self.path = Path(path)
        self.spec = json.loads(self.path.read_text())
        self.name = self.spec.get("name", "")
        self.runs = int(self.spec.get("runs", 1))
        self.seeds = [int(self.spec.get("initialSeed", 0)) + i for i in range(self.runs)]
        self.issues: list[tuple[str, str]] = []

        self.failures = self._dedupe("failureModels", _norm_failure, [{"type": "none"}])
        self.checkpoints = self._dedupe("checkpointModels", _norm_checkpoint, [{"type": "none"}])
        self.max_failures = list(dict.fromkeys(self.spec.get("maxNumFailures", [10])))
        for axis in ("topologies", "workloads", "allocationPolicies", "exportModels"):
            if len(self.spec.get(axis, [None])) != 1:
                raise NotImplementedError(f"{self.path}: more than one entry in {axis!r} is not supported here")

        deltas = [_norm_checkpoint(c)[2] for c in self.checkpoints if c.get("type") != "none"]
        self.delta_ms = Counter(deltas).most_common(1)[0][0] if deltas else np.nan

        auto = [_failure_label(f) for f in self.failures]
        if failure_labels is not None:
            if len(failure_labels) != len(self.failures):
                raise ValueError(f"{self.path}: {len(failure_labels)} failure labels for {len(self.failures)} failure models")
            auto = list(failure_labels)
        self.failure_labels = auto
        self.policies = [_policy_info(c, self.delta_ms) for c in self.checkpoints]
        if len({p["label"] for p in self.policies}) != len(self.policies):
            raise ValueError(f"{self.path}: two checkpoint models get the same label")

        rows = []
        n_c, n_m = len(self.checkpoints), len(self.max_failures)
        for fi in range(len(self.failures)):
            for ci, pol in enumerate(self.policies):
                for mi, mf in enumerate(self.max_failures):
                    label = pol["label"] + (f" nf{mf}" if n_m > 1 else "")
                    rows.append({"id": mi + n_m * (ci + n_c * fi), "failure_index": fi,
                                 "failure": self.failure_labels[fi], "policy_index": ci, "policy": label,
                                 "max_failures": mf, **{k: v for k, v in pol.items() if k != "label"}})
        self.scenarios = pd.DataFrame(rows).sort_values("id", ignore_index=True)
        self._tasks = None

    # ---- static checks -----------------------------------------------------------------

    def _issue(self, level: str, message: str):
        self.issues.append((level, message))

    def _dedupe(self, axis: str, norm, default: list) -> list[dict]:
        entries = self.spec.get(axis, default)
        kept, seen = [], {}
        for i, entry in enumerate(entries):
            try:
                key = norm(entry)
            except Exception as exc:  # reported again, in detail, by check()
                self._issue("error", f"{axis}[{i}]: {exc}")
                continue
            if key in seen:
                self._issue("error", f"{axis}[{i}] equals {axis}[{seen[key]}] once defaults are filled in: "
                                     f"OpenDC keeps one, and every later scenario id shifts")
                continue
            seen[key] = i
            kept.append(entry)
        return kept

    def check(self, raise_on_error: bool = True, quiet: bool = False) -> list[tuple[str, str]]:
        """Report what OpenDC would silently ignore, merge or reject. Errors raise by default."""
        spec = self.spec

        def unknown(where, obj, allowed):
            extra = set(obj) - set(allowed)
            if extra:
                self._issue("error", f"{where}: unknown key(s) {sorted(extra)}: OpenDC ignores them without --strict")

        def duration(where, value):
            try:
                return parse_time(value)
            except ValueError as exc:
                self._issue("error", f"{where}: {exc}")
                return None

        def dist(where, d):
            if not isinstance(d, dict) or d.get("type") not in _DIST_KEYS:
                self._issue("error", f"{where}: unknown distribution {d!r}")
                return
            unknown(where, d, _DIST_KEYS[d["type"]] | {"type"})
            missing = _DIST_KEYS[d["type"]] - set(d)
            if missing:
                self._issue("error", f"{where}: missing {sorted(missing)}")
            if d["type"] == "weibull" and not (d.get("alpha", 0) > 0 and d.get("beta", 0) > 0):
                self._issue("error", f"{where}: Weibull alpha (shape) and beta (scale) must be > 0")

        def custom(where, f, typed):
            unknown(where, f, _CUSTOM_KEYS | ({"type"} if typed else set()))
            for k in _CUSTOM_KEYS:
                if k not in f:
                    self._issue("error", f"{where}: missing {k!r}")
                else:
                    dist(f"{where}.{k}", f[k])
            frac = f.get("hostFraction", {})
            if frac.get("type") == "constant" and not 0 < frac.get("value", 0) <= 1:
                self._issue("error", f"{where}.hostFraction must be in (0, 1]")

        unknown("experiment", spec, _EXPERIMENT_KEYS)
        if not self.name:
            self._issue("error", "experiment: no 'name'; outputs would land in output/")
        if "runs" not in spec:
            self._issue("warning", "experiment: no 'runs', so one seed per scenario")
        for i, e in enumerate(spec.get("exportModels", [])):
            unknown(f"exportModels[{i}]", e, _EXPORT_KEYS)
            files = e.get("filesToExport")
            if files is not None and "task" not in files:
                self._issue("error", f"exportModels[{i}]: 'task' must be exported for the analysis")

        for i, f in enumerate(spec.get("failureModels", [])):
            where = f"failureModels[{i}]"
            t = f.get("type") if isinstance(f, dict) else None
            if t not in _FAILURE_KEYS:
                self._issue("error", f"{where}: unknown type {t!r}")
                continue
            unknown(where, f, _FAILURE_KEYS[t] | {"type"})
            if t == "custom":
                custom(where, f, typed=True)
            if t == "phased":
                for j, p in enumerate(f.get("phases", [])):
                    unknown(f"{where}.phases[{j}]", p, {"duration", "failures"})
                    duration(f"{where}.phases[{j}].duration", p.get("duration", "1 hour"))
                    # PhaseSpec.failures is a plain CustomFailureSpec: a "type" key is unknown there
                    custom(f"{where}.phases[{j}].failures", p.get("failures", {}), typed=False)
            if t == "trace":
                src = f.get("source", {})
                name = src.get("name") or src.get("path")
                if name and not Path(name).exists():
                    self._issue("warning", f"{where}: {name} not found from {Path.cwd()} (run from the repo root)")

        deltas = set()
        for i, c in enumerate(spec.get("checkpointModels", [])):
            where = f"checkpointModels[{i}]"
            t = c.get("type") if isinstance(c, dict) else None
            if t not in _CHECKPOINT_KEYS:
                self._issue("error", f"{where}: unknown or missing type {t!r}")
                continue
            unknown(where, c, _CHECKPOINT_KEYS[t] | {"type"})
            if t == "none":
                continue
            if "duration" not in c:
                self._issue("warning", f"{where}: no 'duration', so OpenDC uses 5 min")
            times = {k: duration(f"{where}.{k}", c[k]) for k in _CHECKPOINT_KEYS[t] & set(c) if k not in ("model", "intervalScaling")}
            if any(v is None for v in times.values()):
                continue
            deltas.add(times.get("duration", 300_000))
            if t == "adaptive":
                if c.get("model", "young") not in ("young", "daly"):
                    self._issue("error", f"{where}: model must be 'young' or 'daly'")
                if times.get("windowSize", 43_200_000) > MAX_WINDOW_MS:
                    self._issue("error", f"{where}: windowSize above 7 days (the tracker keeps 7 days)")
                tmin = times.get("minInterval", 60_000)
                tmax = times.get("maxInterval", 43_200_000)
                if tmin > tmax:
                    self._issue("error", f"{where}: minInterval > maxInterval")
        if len(deltas) > 1:
            self._issue("warning", f"checkpoint durations differ: {sorted(fmt_time(d) for d in deltas)}")

        issues = list(dict.fromkeys(self.issues))
        self.issues = issues
        if not quiet:
            for level, msg in issues:
                print(f"{self.path.name}: {level}: {msg}")
            if not issues:
                print(f"{self.path.name}: ok ({len(self.scenarios)} scenarios x {self.runs} seeds = {self.n_runs} runs)")
        if raise_on_error and any(level == "error" for level, _ in issues):
            raise ValueError(f"{self.path}: fix the errors above before running")
        return issues

    # ---- running -----------------------------------------------------------------------

    @property
    def n_runs(self) -> int:
        return len(self.scenarios) * self.runs

    def task_file(self, scenario_id: int, seed: int, out: str = "task") -> Path:
        return OUTPUT / self.name / "raw-output" / str(scenario_id) / f"seed={seed}" / f"{out}.parquet"

    def outputs_exist(self) -> bool:
        return all(self.task_file(i, s).exists() for i in self.scenarios["id"] for s in self.seeds)

    def run(self, parallelism: int = 4, fresh: bool = True, strict: bool = True, opendc: str = OPENDC) -> float:
        """Run every scenario and seed. Raises with the end of OpenDC's log if anything fails."""
        self.check(raise_on_error=True, quiet=True)
        out = OUTPUT / self.name
        if fresh and out.exists():
            shutil.rmtree(out)  # no stale results from an earlier version of this JSON
        OUTPUT.mkdir(exist_ok=True)
        log = OUTPUT / f"{self.name}.log"
        cmd = [opendc] + (["--strict"] if strict else []) + ["run", "-p", str(parallelism), "--no-progress", str(self.path)]
        start = time.time()
        with open(log, "w") as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
        seconds = time.time() - start
        if proc.returncode != 0:
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-40:])
            raise RuntimeError(f"OpenDC failed on {self.path} (exit {proc.returncode}). End of {log}:\n{tail}")
        if not self.outputs_exist():
            raise RuntimeError(f"OpenDC finished but some outputs of {self.name} are missing; see {log}")
        self._tasks = None
        print(f"{self.name}: {self.n_runs} runs in {seconds / 60:.1f} min (log: {log})")
        return seconds

    # ---- loading -----------------------------------------------------------------------

    def workload(self) -> pd.DataFrame:
        """Task id -> duration (min) and submission time (h after the first task)."""
        name = self.spec["workloads"][0]["source"]["name"]
        wl = pd.read_parquet(Path(name) / "tasks.parquet", columns=["id", "duration", "submission_time"])
        wl = wl.set_index("id")
        return pd.DataFrame({
            "duration_min": wl["duration"] / 60_000,
            "submit_h": (wl["submission_time"] - wl["submission_time"].min()) / 3_600_000,
        })

    @staticmethod
    def _final(path: Path) -> pd.DataFrame:
        cols = ["task_id", "timestamp", "task_state", "num_failures",
                "scheduling_delay", "failure_delay", "checkpoint_delay"]
        df = pd.read_parquet(path, columns=cols).sort_values(["task_id", "timestamp"], kind="stable")
        g = df.groupby("task_id", sort=True)
        out = g[["scheduling_delay", "failure_delay", "checkpoint_delay", "num_failures"]].max()
        out[["scheduling_delay", "failure_delay", "checkpoint_delay"]] /= 60_000
        out["state"] = g["task_state"].last().astype(str)
        return out.reset_index()

    def tasks(self) -> pd.DataFrame:
        """Final state and delays of every task, for every scenario and seed (cached on disk)."""
        if self._tasks is not None:
            return self._tasks
        cache = OUTPUT / self.name / "final_tasks.parquet"
        files = [self.task_file(i, s) for i in self.scenarios["id"] for s in self.seeds]
        missing = [f for f in files if not f.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} of {len(files)} outputs missing (e.g. {missing[0]}); run the experiment first")
        if cache.exists() and cache.stat().st_mtime >= max(f.stat().st_mtime for f in files):
            self._tasks = pd.read_parquet(cache)
            return self._tasks
        parts = []
        for sid in self.scenarios["id"]:
            for seed in self.seeds:
                t = self._final(self.task_file(sid, seed))
                t["scenario"], t["seed"] = sid, seed
                parts.append(t)
        self._tasks = pd.concat(parts, ignore_index=True)
        self._tasks.to_parquet(cache)
        return self._tasks

    # ---- results -----------------------------------------------------------------------

    def results(self, submitted_within_h: float | None = None) -> pd.DataFrame:
        """Mean and sd over seeds per (failure model, policy).

        submitted_within_h: only score tasks submitted in the first N hours (e.g. 24 for the prior's
        cold start).
        """
        tasks = self.tasks().merge(self.scenarios[["id", "failure_index", "policy_index"]],
                                   left_on="scenario", right_on="id")
        wl = self.workload()
        rows = []
        for fi, flabel in enumerate(self.failure_labels):
            sub = tasks[tasks["failure_index"] == fi]
            n_runs = sub.groupby(["scenario", "seed"]).ngroups
            done = sub[sub["state"] == "COMPLETED"].groupby("task_id").size()
            common = pd.Index(done.index[done == n_runs])
            if submitted_within_h is not None:
                ids = common.intersection(wl.index)
                common = ids[wl.loc[ids, "submit_h"].to_numpy() <= submitted_within_h]
            dur = wl["duration_min"].reindex(common)
            per_run = []
            for (sid, seed), r in sub.groupby(["scenario", "seed"]):
                c = r[r["task_id"].isin(common)]
                waste = c["failure_delay"] + c["checkpoint_delay"]
                total = waste + c["scheduling_delay"]
                cdur = dur.reindex(c["task_id"]).to_numpy()
                per_run.append({
                    "scenario": sid, "seed": seed, "policy_index": int(r["policy_index"].iloc[0]),
                    "waste": waste.mean(), "failure_delay": c["failure_delay"].mean(),
                    "checkpoint_delay": c["checkpoint_delay"].mean(),
                    "scheduling_delay": c["scheduling_delay"].mean(), "total": total.mean(),
                    "sla_pct": (total > SLA_MIN).mean() * 100,
                    "waste_pct": waste.sum() / np.nansum(cdur) * 100 if np.isfinite(cdur).any() else np.nan,
                    "terminated": (r["state"] == "TERMINATED").sum(),
                    "completed": (r["state"] == "COMPLETED").sum(),
                    "tasks": len(r),
                })
            per_run = pd.DataFrame(per_run)
            agg = per_run.groupby("scenario").agg(
                policy_index=("policy_index", "first"), seeds=("seed", "nunique"),
                waste=("waste", "mean"), waste_sd=("waste", "std"), waste_pct=("waste_pct", "mean"),
                failure_delay=("failure_delay", "mean"), checkpoint_delay=("checkpoint_delay", "mean"),
                scheduling_delay=("scheduling_delay", "mean"), total=("total", "mean"),
                total_sd=("total", "std"), sla_pct=("sla_pct", "mean"),
                terminated=("terminated", "mean"), completed=("completed", "mean"), tasks=("tasks", "first"),
            ).reset_index()
            agg = agg.merge(self.scenarios.drop(columns=["failure_index", "policy_index"]),
                            left_on="scenario", right_on="id").drop(columns="id")
            agg["common_tasks"] = len(common)
            static = agg[agg["kind"] == "static"]
            if len(static):
                best = static.loc[static["waste"].idxmin()]
                agg["best_static"] = best["policy"]
                agg["vs_best"] = (agg["waste"] / best["waste"] - 1) * 100
                agg["vs_best_sd"] = agg["waste_sd"] / best["waste"] * 100
                best_total = static["total"].min()
                agg["total_vs_best"] = (agg["total"] / best_total - 1) * 100
            agg["experiment"] = self.name
            rows.append(agg.sort_values("policy_index"))
        cols = ["experiment", "failure", "policy", "kind", "model", "window_h", "interval_min", "extras",
                "seeds", "waste", "waste_sd", "vs_best", "vs_best_sd", "best_static", "waste_pct",
                "failure_delay", "checkpoint_delay", "scheduling_delay", "total", "total_sd",
                "total_vs_best", "sla_pct", "terminated", "completed", "tasks", "common_tasks", "scenario"]
        res = pd.concat(rows, ignore_index=True)
        return res[[c for c in cols if c in res.columns]]

    # ---- timeline (no code change needed: hourly task samples) ---------------------------

    def timeline(self, policies: list[str], failure: int = 0, seed: int | None = None,
                 smooth: int = 6) -> pd.DataFrame:
        """Per export interval: hosts down, and each policy's effective checkpoint interval.

        Effective interval = task-hours run / snapshots written, over a rolling window of `smooth`
        export intervals. Task-hours in (t - step, t] = tasks RUNNING at t - step, times step;
        snapshots = growth of checkpoint_delay over (t - step, t], divided by the checkpoint duration.
        """
        seed = self.seeds[0] if seed is None else seed
        sc = self.scenarios[(self.scenarios["failure_index"] == failure) & self.scenarios["policy"].isin(policies)]
        frames = []
        for _, row in sc.iterrows():
            if row["kind"] == "none":
                continue
            delta_min = _norm_checkpoint(self.checkpoints[row["policy_index"]])[2] / 60_000
            t = pd.read_parquet(self.task_file(row["id"], seed),
                                columns=["task_id", "timestamp", "task_state", "checkpoint_delay"])
            t = t.sort_values(["task_id", "timestamp"])
            # growth since the task's previous sample; a task's first sample has no known start, so it is skipped
            t["snapshots"] = t.groupby("task_id")["checkpoint_delay"].diff().clip(lower=0) / 60_000 / delta_min
            stamps = np.unique(t["timestamp"])
            step_h = float(np.median(np.diff(stamps))) / 3_600_000 if len(stamps) > 1 else 1.0
            g = t.groupby("timestamp")
            f = pd.DataFrame({"running": g["task_state"].apply(lambda s: int((s == "RUNNING").sum())),
                              "snapshots": g["snapshots"].sum(min_count=1)}).reindex(stamps)
            f["task_hours"] = f["running"].shift(1) * step_h
            hours = f["task_hours"].rolling(smooth, min_periods=1).sum()
            snaps = f["snapshots"].rolling(smooth, min_periods=1).sum()
            f["effective_interval_h"] = hours / snaps.where(snaps > 0)
            f["policy"] = row["policy"]
            frames.append(f.rename_axis("timestamp").reset_index())
        out = pd.concat(frames, ignore_index=True)
        first = sc.iloc[0]["id"]
        svc = self.task_file(first, seed, "service")
        if svc.exists():
            s = pd.read_parquet(svc, columns=["timestamp", "hosts_down"])
            out = out.merge(s, on="timestamp", how="left")
        t0 = out["timestamp"].min()
        out["hour"] = (out["timestamp"] - t0) / 3_600_000
        return out

    # ---- simulation cost (NFR2) --------------------------------------------------------

    def time_policies(self, policies: list[str], failure: int = 0, runs: int = 1, opendc: str = OPENDC) -> pd.DataFrame:
        """Wall-clock seconds of one scenario per policy, run alone (-p 1)."""
        rows = []
        tmp = OUTPUT / "_timing"
        tmp.mkdir(parents=True, exist_ok=True)
        for label in policies:
            row = self.scenarios[(self.scenarios["failure_index"] == failure) & (self.scenarios["policy"] == label)].iloc[0]
            spec = {**self.spec, "name": f"_timing.{self.name}.{row['policy_index']}",
                    "failureModels": [self.failures[failure]],
                    "checkpointModels": [self.checkpoints[row["policy_index"]]], "runs": runs}
            path = tmp / f"{row['policy_index']}.json"
            path.write_text(json.dumps(spec, indent=2))
            e = Experiment(path)
            seconds = e.run(parallelism=1, opendc=opendc)
            rows.append({"policy": label, "seconds_per_run": seconds / runs})
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Many files at once
# --------------------------------------------------------------------------------------------

def check_all(folder: str = "experiments/report") -> pd.DataFrame:
    """Static checks of every JSON in a folder; one row per file."""
    rows = []
    for path in sorted(Path(folder).glob("*.json")):
        try:
            e = Experiment(path)
            issues = e.check(raise_on_error=False, quiet=True)
            rows.append({"file": path.name, "name": e.name, "failure models": len(e.failures),
                         "policies": len(e.policies), "seeds": e.runs, "runs": e.n_runs,
                         "errors": sum(l == "error" for l, _ in issues),
                         "warnings": sum(l == "warning" for l, _ in issues),
                         "outputs": "yes" if e.outputs_exist() else "no"})
            for level, msg in issues:
                print(f"{path.name}: {level}: {msg}")
        except Exception as exc:
            rows.append({"file": path.name, "errors": 1, "name": f"cannot read: {exc}"})
            print(f"{path.name}: error: {exc}")
    return pd.DataFrame(rows)


def table(res: pd.DataFrame, metric: str = "waste", digits: int = 2) -> pd.DataFrame:
    """Policies x failure models: 'mean ± sd (vs best static)'."""
    def cell(r):
        sd = r.get(f"{metric}_sd", np.nan)
        text = f"{r[metric]:.{digits}f}" + (f" ± {sd:.{digits}f}" if np.isfinite(sd) else "")
        if metric == "waste" and np.isfinite(r.get("vs_best", np.nan)) and r["kind"] != "static":
            text += f" ({r['vs_best']:+.0f}%)"
        return text
    res = res.copy()
    res["cell"] = res.apply(cell, axis=1)
    order = list(dict.fromkeys(res["policy"]))
    out = res.pivot_table(index="policy", columns="failure", values="cell", aggfunc="first", sort=False)
    return out.reindex(order)[list(dict.fromkeys(res["failure"]))]


# --------------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------------

_FAILURE_C, _CHECKPOINT_C = "#eb6834", "#1baf7a"


def plot_waste(res: pd.DataFrame, title: str | None = None):
    """Stacked failure + checkpoint delay per policy, one panel per failure model."""
    import matplotlib.pyplot as plt

    fails = list(dict.fromkeys(res["failure"]))
    fig, axes = plt.subplots(1, len(fails), figsize=(max(5.0, 0.42 * res["policy"].nunique()) * len(fails), 4.6),
                             squeeze=False)
    for ax, fl in zip(axes[0], fails):
        r = res[res["failure"] == fl].reset_index(drop=True)
        x = np.arange(len(r))
        ax.bar(x, r["failure_delay"], color=_FAILURE_C, label="Failure delay")
        ax.bar(x, r["checkpoint_delay"], bottom=r["failure_delay"], color=_CHECKPOINT_C, label="Checkpoint delay")
        ax.errorbar(x, r["waste"], yerr=r["waste_sd"].fillna(0), fmt="none", ecolor="black", capsize=2, lw=0.8)
        if "best_static" in r:
            best = r.loc[r["policy"] == r["best_static"].iloc[0], "waste"].iloc[0]
            ax.axhline(best, color="grey", ls="--", lw=0.8)
            for xi, (_, row) in zip(x, r.iterrows()):
                if row["kind"] != "static":
                    ax.text(xi, row["waste"] + (row["waste_sd"] if np.isfinite(row["waste_sd"]) else 0),
                            f"{row['vs_best']:+.0f}%", ha="center", va="bottom", fontsize=7)
        for xi, kind in zip(x, r["kind"]):
            if kind == "static":
                ax.axvspan(xi - 0.5, xi + 0.5, color="0.94", zorder=0)
        ax.set_xticks(x, r["policy"], rotation=60, ha="right", fontsize=8)
        ax.set_title(fl)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.08)
    axes[0][0].set_ylabel("Wasted time per task (min)")
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper left")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_windows(res: pd.DataFrame, title: str | None = None):
    """Waste vs window size (adaptive with default limits), relative to the best static policy."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    plain = res[(res["kind"] == "adaptive") & (res["extras"] == "")]
    for (fl, model), r in plain.groupby(["failure", "model"], sort=False):
        r = r.sort_values("window_h")
        style = "-o" if model == "young" else ":s"
        ax.errorbar(r["window_h"], r["vs_best"], yerr=r["vs_best_sd"].fillna(0), fmt=style, capsize=2,
                    ms=4, label=f"{fl} ({'Young' if model == 'young' else 'Daly'})")
    ax.axhline(0, color="grey", ls="--", lw=0.8)
    ax.set_xscale("log")
    ticks = sorted(plain["window_h"].dropna().unique())
    ax.set_xticks(ticks, [fmt_time(t * 3_600_000) for t in ticks])
    ax.set_xlabel("Window size W")
    ax.set_ylabel("Wasted time vs best static (%)")
    ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_timeline(tl: pd.DataFrame, title: str | None = None):
    """Hosts down per interval (top) and each policy's effective checkpoint interval (bottom)."""
    import matplotlib.pyplot as plt

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    if "hosts_down" in tl:
        h = tl.drop_duplicates("timestamp").sort_values("hour")
        top.fill_between(h["hour"], h["hosts_down"], step="post", color=_FAILURE_C, lw=0)
        top.set_ylabel("Hosts down")
    for pol, r in tl.groupby("policy", sort=False):
        bottom.step(r["hour"], r["effective_interval_h"] * 60, where="post", lw=1, label=pol)
    bottom.set_yscale("log")
    bottom.set_ylabel("Effective interval (min)")
    bottom.set_xlabel("Hours since start")
    bottom.legend(frameon=False, fontsize=8)
    if title:
        top.set_title(title)
    fig.tight_layout()
    return fig
