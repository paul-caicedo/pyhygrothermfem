"""Python wrapper for LBNL's open-source THERM engine, HygroThermFEM.

Two levels:

* :mod:`pyhygrothermfem._engine` -- the engine itself (``MultiDomain``: nodes,
  elements, materials, boundary conditions, steady and transient solves).
* :func:`run_thmz` -- run a THERM ``.thmz`` model (as THERM 8 or Fairyfly writes it)
  and write the results back into the file the way THERM does, so any THERM result
  reader, Fairyfly's included, can read them.
"""
from ._engine import (  # noqa: F401
    CavityStandard,
    EnclosureRadiationSegment,
    EnclosureSurfaceKind,
    EnclosureSurfaceTemperature,
    Gas,
    GasCavityState,
    GasData,
    GasDef,
    MultiDomain,
    PhysicsOptions,
    Solution,
    SolverSettings,
    Variable,
    WindDirection,
    engine_tag,
    engine_version,
)

__version__ = "0.1.0"

__all__ = [
    'CavityStandard', 'EnclosureRadiationSegment', 'EnclosureSurfaceKind',
    'EnclosureSurfaceTemperature', 'Gas', 'GasCavityState', 'GasData', 'GasDef',
    'MultiDomain', 'PhysicsOptions', 'Solution', 'SolverSettings', 'Variable',
    'WindDirection', 'engine_tag', 'engine_version', 'run_thmz', '__version__',
]


def run_thmz(*args, **kwargs):
    """Run a .thmz file through the engine. See :func:`pyhygrothermfem.therm.run_thmz`."""
    from .therm import run_thmz as _run
    return _run(*args, **kwargs)
