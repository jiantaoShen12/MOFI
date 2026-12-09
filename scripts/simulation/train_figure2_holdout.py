"""Refit either MOFI arm of the Figure 2 simulation holdout benchmark."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from CytoBridge.tl.analysis import simulate_trajectory
from CytoBridge.tl.losses import calc_ot_loss
from CytoBridge.tl.methods import MongeMap_simu, ODEFunc, neural_ode_step
from CytoBridge.tl.models import DynamicalModel
from CytoBridge.tl.simulation_training import SimulationTrainer
from CytoBridge.utils.utils import sample, sample_sec, set_seed

from figure2_benchmark_map import FrozenFigure2Map, fit_map
from replay_figure2_benchmark import ARCHIVE, OPTIMIZER_SEEDS, READOUTS, ROOT, development_targets, wasserstein_1


def mass_loss(x, target, log_weights, relative_mass, global_mass):
    """Count target assignments using the nearest hard match in primary space."""
    nearest = torch.cdist(target.detach(), x.detach()).argmin(dim=1)
    counts = torch.bincount(nearest, minlength=len(x)).to(log_weights.dtype)
    mass = log_weights.exp()
    loss = (mass.flatten() - relative_mass * counts.div(len(target))).norm().square()
    if global_mass:
        loss = (mass.sum() - relative_mass).norm().square() + loss
    return loss


class Figure2HoldoutTrainer(SimulationTrainer):
    """Reuse the staged optimization loop with losses masked by assay and time."""

    def __init__(self, model, config, batch_size, device, secondary, mapper):
        self.model = model.to(device)
        self.config = config
        self.batch_size = batch_size
        self.device = device
        self.secondary = secondary
        self.mapper = mapper
        multi = config["model"]["multi"]
        analytic = mapper if isinstance(mapper, MongeMap_simu) else None
        self.ode = ODEFunc(
            model=self.model,
            tranmap_simu=analytic,
            tranmap=mapper if analytic is None else None,
            sigma=config["training"]["defaults"].get("sigma", .05),
            multi_alpha=multi.get("multi_alpha", 1),
            use_mass=True,
        )

    def epoch(self, stage, data, times, optimizer):
        self.ode.use_mass = stage.get("use_growth_in_ode_inter", True)
        x = sample(data[0], self.batch_size).to(self.device)
        log_mass = torch.log(torch.ones(self.batch_size, 1, device=self.device) / self.batch_size)
        initial_count = len(data[0])
        secondary_weight = stage["lambda_ot_sec"]
        total_loss = 0.0
        for i, time in enumerate(times[1:], start=1):
            optimizer.zero_grad()
            primary = data[i]
            secondary = self.secondary[i] if secondary_weight > 0 else None
            if primary is not None and secondary is not None:
                primary_sample, secondary_sample = sample_sec(primary, secondary, self.batch_size)
            else:
                primary_sample = sample(primary, self.batch_size) if primary is not None else None
                secondary_sample = sample(secondary, self.batch_size) if secondary is not None else None
            if primary_sample is None and secondary_sample is None:
                raise ValueError(f"No active observation at model time {time}")
            x, log_mass, energy = neural_ode_step(self.ode, x, log_mass, times[i-1], time, self.device)
            primary_ot = torch.zeros((), dtype=x.dtype, device=x.device)
            secondary_ot = torch.zeros((), dtype=x.dtype, device=x.device)
            if primary_sample is not None:
                primary_ot = calc_ot_loss(x, primary_sample, log_mass, stage["OT_loss"])
            if secondary_sample is not None:
                if isinstance(self.mapper, MongeMap_simu):
                    mapped = self.mapper.map(x.double()).float()
                else:
                    mapped = self.mapper.T(x).float()
                secondary_ot = calc_ot_loss(mapped, secondary_sample, log_mass, stage["OT_loss"])
            target = primary_sample if primary_sample is not None else secondary_sample[:, :2]
            target_count = len(primary) if primary is not None else len(secondary)
            mass = mass_loss(x, target, log_mass, target_count / initial_count, stage.get("global_mass", False))
            loss = (stage["lambda_ot"] * primary_ot + secondary_weight * secondary_ot
                    + stage["lambda_mass"] * mass + stage["lambda_energy"] * energy.mean())
            loss.backward()
            optimizer.step()
            x, log_mass = x.detach().clone(), log_mass.detach().clone()
            total_loss += float(loss.item())
        return total_loss / (len(times) - 1)


def train_case(readout, plans, fold, seed, arm, device, output, smoke):
    metadata = plans[f"{fold}/{seed}"]
    config = deepcopy(metadata["configuration"])
    case = output / arm / fold / f"seed_{seed}"
    case.mkdir(parents=True, exist_ok=False)
    config["ckpt_dir"] = str(case)
    if smoke:
        for stage in config["training"]["plan"]:
            stage["epochs"] = 1
    xyz = {t: np.asarray(values, dtype=np.float32) for t, values in readout.items()}
    if arm == "learned":
        all_times = np.concatenate([np.full(len(xyz[t]), t) for t in range(5)])
        paired = np.concatenate([xyz[t] for t in range(5)])
        path = case / "map.pt"
        fit_map((paired[:, :2], paired, all_times), metadata["mapper_times"], seed, path, smoke)
        mapper = FrozenFigure2Map(path, device)
        config["model"]["multi"].update(simu_multi_use=False, mapper_type="learned_observed_pairs")
    else:
        mapper = MongeMap_simu(**config["model"]["multi"]["simu_map_params"])
    primary_times = set(metadata["primary_times"])
    secondary_times = set(metadata["secondary_times"])
    times = sorted(primary_times | secondary_times)
    primary = [torch.as_tensor(xyz[t][:, :2], device=device) if t in primary_times else None for t in times]
    secondary = [torch.as_tensor(xyz[t], device=device) if t in secondary_times else None for t in times]
    set_seed(seed)
    model = DynamicalModel(2, config["model"])
    trainer = Figure2HoldoutTrainer(model, config, metadata["batch_size"], device, secondary, mapper)
    trainer.train(primary, times)
    with torch.no_grad():
        initial = torch.as_tensor(xyz[0][:, :2], dtype=torch.float32, device=device)
        positions, masses = simulate_trajectory(None, model.eval(), initial, 0.0, list(range(5)), 0.05, device)
        rows = []
        for key, time, dimensions in READOUTS:
            if key != fold:
                continue
            xy = positions[time].astype(np.float64)
            prediction = xy
            if dimensions == 3:
                if arm == "analytic":
                    prediction = mapper.map(torch.as_tensor(xy, device=device)).cpu().numpy()
                else:
                    prediction = mapper.T(torch.as_tensor(xy, device=device, dtype=torch.float32)).cpu().numpy()
            score = wasserstein_1(readout[time][:, :dimensions], prediction, masses[time])
            rows.append((fold, time, dimensions, arm, seed, score))
    (case / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=sorted({entry[0] for entry in READOUTS}), action="append")
    parser.add_argument("--seed", choices=OPTIMIZER_SEEDS, type=int, action="append")
    parser.add_argument("--arm", choices=("learned", "analytic"), action="append")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Use one epoch per stage for a wiring check")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "figure2_holdout_training")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    plans = json.loads((ARCHIVE / "holdout_training_plans.json").read_text(encoding="utf-8"))
    targets = development_targets()
    rows = []
    for arm in args.arm or ("analytic", "learned"):
        for fold in args.fold or list(dict.fromkeys(item[0] for item in READOUTS)):
            for seed in args.seed or OPTIMIZER_SEEDS:
                rows.extend(train_case(targets, plans, fold, seed, arm, device, args.output_dir, args.smoke))
    scores = pd.DataFrame(rows, columns=["fold", "time", "dimensions", "method", "seed", "refit_W1"])
    reference = pd.read_csv(ARCHIVE / "holdout_cases.csv").query("panel == 'table1'")
    keys = ["fold", "time", "dimensions", "method", "seed"]
    scores = scores.merge(reference[keys + ["reference_W1"]], on=keys, validate="one_to_one")
    scores["difference"] = (scores.refit_W1 - scores.reference_W1).abs()
    scores.to_csv(args.output_dir / "refit_comparison.csv", index=False)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
