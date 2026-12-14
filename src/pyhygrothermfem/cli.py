"""Command line: ``pyhygrothermfem run model.thmz`` solves a THERM file and writes the
results into it, as THERM's own "Calculate" does."""
from __future__ import annotations

import argparse
import sys
import warnings

from . import __version__


def _run(args):
    from .therm import run_thmz
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = run_thmz(args.thmz, output=args.output, remesh=args.remesh,
                          mesh_parameter=args.mesh_parameter, max_error=args.max_error,
                          max_mesh_iterations=args.max_mesh_iterations,
                          verbose=not args.quiet)
    for w in caught:
        print('Warning: {}'.format(w.message), file=sys.stderr)
    if not args.quiet:
        print(result.summary())
        print('Results written to {}'.format(result.path))
    return 0 if all(case.converged for case in result.cases) else 2


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='pyhygrothermfem',
        description='Run THERM .thmz models with the open-source HygroThermFEM engine.')
    parser.add_argument('--version', action='version', version=__version__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run', help='solve a .thmz file and write the results into it')
    run.add_argument('thmz', help='the .thmz file')
    run.add_argument('-o', '--output', help='write the solved file here instead')
    run.add_argument('--remesh', action='store_true',
                     help='mesh the geometry even when the file holds a mesh')
    run.add_argument('--mesh-parameter', type=int,
                     help="THERM's mesh parameter (default: the file's)")
    run.add_argument('--max-error', type=float,
                     help='target error energy norm, %% (default: the file\'s)')
    run.add_argument('--max-mesh-iterations', type=int,
                     help='most mesh refinement passes (default: the file\'s)')
    run.add_argument('-q', '--quiet', action='store_true', help='print nothing')
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (OSError, ImportError, ValueError, KeyError, NotImplementedError) as exc:
        print('Error: {}'.format(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
