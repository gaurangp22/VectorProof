"""Command-line interface.

    vectorproof env                       # print hardware / library versions
    vectorproof capabilities              # update-support table of the backends
    vectorproof run e1_tradeoff           # run one experiment (configs/e1_tradeoff.yaml)
    vectorproof run e4_adaptive --config configs/e4_adaptive_quick.yaml
    vectorproof run-all [--quick]         # every experiment in order
    vectorproof figures                   # regenerate figures/ from results/
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import typer
import yaml

from vectorproof.utils import ROOT

app = typer.Typer(add_completion=False, help="VectorProof experiment runner")

ORDER = ["e0_groundtruth", "e1_tradeoff", "e2_hardness", "e3_scaling", "e4_adaptive", "e5_dynamic", "e6_novel", "e6b_dense_fixed", "e6c_faiss_variants"]


def _load_experiment(name: str):
    exp_dir = ROOT / "experiments"
    if str(exp_dir) not in sys.path:
        sys.path.insert(0, str(exp_dir))
    return importlib.import_module(name)


@app.command()
def env():
    """Print the execution environment."""
    from vectorproof.utils import environment

    typer.echo(json.dumps(environment(), indent=2))


@app.command()
def capabilities():
    """Print which update operations each backend supports natively."""
    from vectorproof.indexes import capability_table

    for r in capability_table():
        typer.echo(
            f"{r['backend']:<14} insert={r['incremental_insert']!s:<5} delete={r['native_delete']!s:<5} "
            f"train={r['requires_training']!s:<5} exact_dist={r['exact_distances']!s:<5} {r['notes']}"
        )


@app.command()
def run(name: str, config: Path = typer.Option(None, help="YAML config (default configs/<name>.yaml)")):
    """Run one experiment."""
    cfg_path = config or ROOT / "configs" / f"{name}.yaml"
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    typer.echo(f"== {name} ({cfg_path})")
    _load_experiment(name).run(cfg)


@app.command("run-all")
def run_all(quick: bool = typer.Option(False, help="use configs/quick/*.yaml (minutes, synthetic only)")):
    """Run all experiments, then generate figures."""
    for name in ORDER:
        p = ROOT / "configs" / ("quick" if quick else "") / f"{name}.yaml"
        if not p.exists():
            typer.echo(f"skip {name}: no config {p}")
            continue
        run(name, p)
    figures()


@app.command()
def figures():
    """Regenerate all figures from results/."""
    from vectorproof import plotting

    plotting.make_all()


if __name__ == "__main__":  # pragma: no cover
    app()
