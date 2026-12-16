"""Predict thermal actions and transition observables."""
import argparse
from . import Quartic, SSM_HT, SSM_OS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_subparsers(dest="model",required=True)
    for model in (Quartic, SSM_HT, SSM_OS):
        cmd = models.add_parser(model.__name__)
        cmd.set_defaults(factory=model)
        for key in model.parameters:
            cmd.add_argument(key,type=float)
        if model is SSM_OS:
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--bounds", nargs=2, type=float, metavar=("Tc","Tmin"),
                                help="unshifted PhaseTracer temperatures in GeV")
            source.add_argument("--phase-tracer", metavar="EXECUTABLE",
                                help="run the compiled phase_endpoints driver")
            cmd.add_argument("--rho-vac", type=float, help="zero-temperature OS gap in GeV^4")
        cmd.add_argument("-T",type=float,nargs="+",help="query temperatures in GeV")
        cmd.add_argument("--vw",type=float,default=1.)
        cmd.add_argument("--gstar",type=float,default=106.75)
        cmd.add_argument("--pf-p",type=float,default=.70)
        cmd.add_argument("--pf-f",type=float,default=.01)
        cmd.add_argument("--no-vacuum",action="store_true",help="radiation only")
        cmd.add_argument("--save",metavar="FILE")
        cmd.add_argument("--plot",nargs="?",const="",metavar="FILE")
    args = parser.parse_args()
    try:
        params = [getattr(args,k) for k in args.factory.parameters]
        options = dict(vw=args.vw, gstar=args.gstar, pf_p=args.pf_p, pf_f=args.pf_f)
        if args.no_vacuum:
            options["vacuum"] = False
        if args.factory is SSM_OS:
            if args.rho_vac is not None:
                if args.no_vacuum:
                    parser.error("--rho-vac and --no-vacuum are mutually exclusive")
                options["rho_vac"] = args.rho_vac
            if args.phase_tracer:
                model = SSM_OS.from_phasetracer(*params, args.phase_tracer, **options)
            else:
                model = SSM_OS(*params, *args.bounds, **options)
        else:
            model = args.factory(*params, **options)
        if args.T:
            if args.factory is SSM_OS and not model.vacuum:
                print("# H includes radiation only")
            print("T_GeV  S3_GeV  S3/T  beta/H  beta_GeV  alpha")
            for t in args.T:
                alpha = model.alpha(t) if model.has_alpha else "n/a"
                print(t,model.S3(t),model.S3_over_T(t),model.beta_over_H(t),model.beta(t),alpha)
        else:
            model.summary()
        if args.save:
            model.save(args.save)
        if args.plot is not None:
            model.plot(args.plot or None)
    except (ArithmeticError,ValueError,OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
