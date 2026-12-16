"""Predict thermal actions and transition observables."""
import argparse
from . import Quartic, SSM_HT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_subparsers(dest="model",required=True)
    for model in (Quartic, SSM_HT):
        cmd = models.add_parser(model.__name__)
        cmd.set_defaults(factory=model)
        for key in model.parameters:
            cmd.add_argument(key,type=float)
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
        model = args.factory(*(getattr(args,k) for k in args.factory.parameters),
                             vw=args.vw,gstar=args.gstar,vacuum=not args.no_vacuum,
                             pf_p=args.pf_p,pf_f=args.pf_f)
        if args.T:
            print("T_GeV  S3_GeV  S3/T  beta/H  beta_GeV  alpha")
            for t in args.T:
                print(t,model.S3(t),model.S3_over_T(t),model.beta_over_H(t),model.beta(t),model.alpha(t))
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
