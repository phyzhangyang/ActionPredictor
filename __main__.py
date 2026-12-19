"""Fit and train action curves or predict thermal actions and transition observables."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import Quartic, AbelianHiggs, SSM_HT, SSM_OS, Custom, Curves, Model, errors, fit, summarize, train


def _prediction_commands(commands):
    for model, description in ((Quartic, "one-field quartic potential"),
                               (AbelianHiggs, "Abelian Higgs model at LO + NLO (M, g squared, lambda)"),
                               (SSM_HT, "high-temperature singlet model"),
                               (SSM_OS, "OS-like singlet with supplied bounds"),
                               (Custom, "use a network produced by train")):
        cmd = commands.add_parser(model.__name__, help=description)
        cmd.set_defaults(factory=model)
        if model is Custom:
            cmd.add_argument("network", type=Path, help="network file produced by train")
            cmd.add_argument("--params", type=float, nargs="+", required=True)
            cmd.add_argument("--scale", type=float, nargs="+", help="training-time coefficient factors")
        else:
            for key in model.parameters:
                cmd.add_argument(key, type=float)
        if model is SSM_OS:
            cmd.add_argument("--method", choices=SSM_OS.methods, default="bernstein",
                             help="SSM_OS predictor (default bernstein, experimental plus6 or pointwise)")
        if model in (SSM_OS, Custom):
            source = " from PhaseTracer xSM_OSlike (Parwani)" if model is SSM_OS else ""
            cmd.add_argument("--bounds", required=True, nargs=2, type=float, metavar=("Tc", "Tmin"),
                             help="Tc and Tmin in GeV" + source)
            cmd.add_argument("--rho-vac", type=float, help="zero-temperature energy gap in GeV^4")
            cmd.add_argument("--delta-v", type=Path, help="text table with T and V_false - V_true")
        cmd.add_argument("-T", type=float, nargs="+", help="query temperatures in GeV")
        cmd.add_argument("--vw", type=float, default=1.)
        cmd.add_argument("--gstar", type=float, default=106.75)
        cmd.add_argument("--pf-p", type=float, default=.70)
        cmd.add_argument("--pf-f", type=float, default=.01)
        cmd.add_argument("--no-vacuum", action="store_true", help="radiation only")
        cmd.add_argument("--save", metavar="FILE")
        cmd.add_argument("--plot", nargs="?", const="", metavar="FILE")


def _training_commands(commands):
    for name, helptext in (("fit", "fit numerical curves independently"),
                           ("train", "train a neural network for Custom"),
                           ("score", "score a trained network on all supplied curves")):
        cmd = commands.add_parser(name, help=helptext)
        cmd.add_argument("data", type=Path, help="curve archive (.npz)")
        cmd.add_argument("--quantity", choices=("S3/T", "S3"), default="S3/T")
        if name == "score":
            cmd.add_argument("network", type=Path)
            continue
        cmd.add_argument("-o", "--output", type=Path, required=True)
        cmd.add_argument("--power", type=float, default=0., help="lower endpoint exponent")
        if name == "train":
            cmd.add_argument("--epochs", type=int, default=500)
            cmd.add_argument("--width", type=int, default=96)
            cmd.add_argument("--batch-size", type=int, default=256)
            cmd.add_argument("--seed", type=int, default=1701)
            cmd.add_argument("--features-only", action="store_true",
                             help="use params as the complete feature matrix")


def _process_data(args):
    if args.command != "score" and args.data.resolve() == args.output.resolve():
        raise ValueError("Choose a different output file to preserve the input curves")
    data = Curves.load(args.data, quantity=args.quantity)
    if args.command == "score":
        return {"prediction": Model.load(args.network).score(data)}
    if args.command == "fit":
        c = fit(data, power=args.power)
        err = errors(data, c, power=args.power)
        result = dict(params=data.params, tc=data.tc, tmin=data.tmin, power=args.power,
                      coefficients=c, relative_l2=err)
        if data.split is not None:
            result["split"] = data.split
        with args.output.open("wb") as f:
            np.savez_compressed(f, **result)
        return {"fit": summarize(err)}
    network = train(data, epochs=args.epochs, width=args.width, batch_size=args.batch_size,
                    seed=args.seed, power=args.power, features_only=args.features_only, verbose=True)
    network.save(args.output)
    return network.report


def _predict(args):
    options = dict(vw=args.vw, gstar=args.gstar, pf_p=args.pf_p, pf_f=args.pf_f)
    if args.no_vacuum:
        options["vacuum"] = False
    if args.factory is SSM_OS:
        options["method"] = args.method
    if args.factory in (SSM_OS, Custom):
        options["Tc"], options["Tmin"] = args.bounds
        if args.rho_vac is not None:
            if args.no_vacuum:
                raise ValueError("--rho-vac and --no-vacuum are mutually exclusive")
            options["rho_vac"] = args.rho_vac
        if args.delta_v is not None:
            options["delta_v"] = np.loadtxt(args.delta_v)
    if args.factory is Custom:
        if any(path and Path(path).resolve() == args.network.resolve() for path in (args.save, args.plot)):
            raise ValueError("Choose output files different from the network file")
        model = Custom(args.network, args.params, scale=args.scale, **options)
    else:
        params = [getattr(args, key) for key in args.factory.parameters]
        model = args.factory(*params, **options)
    if args.T:
        if args.factory in (SSM_OS, Custom) and not model.vacuum:
            print("# H includes radiation only")
        separate = args.factory is AbelianHiggs
        print("T_GeV  S3_GeV  S3/T  beta/H  beta_GeV  alpha" + ("  B0  B1" if separate else ""))
        for t in args.T:
            alpha = model.alpha(t) if model.has_alpha else "n/a"
            extra = (model.B0(t), model.B1(t)) if separate else ()
            print(t, model.S3(t), model.S3_over_T(t), model.beta_over_H(t), model.beta(t), alpha, *extra)
    else:
        model.summary()
    if args.save:
        model.save(args.save)
    if args.plot is not None:
        model.plot(args.plot or None)


def main():
    parser = argparse.ArgumentParser(prog="python -m ActionPredictor", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    _prediction_commands(commands)
    _training_commands(commands)
    args = parser.parse_args()
    try:
        if hasattr(args, "factory"):
            _predict(args)
        else:
            print(json.dumps(_process_data(args), indent=2, allow_nan=False))
    except (ArithmeticError, ValueError, OSError, RuntimeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
