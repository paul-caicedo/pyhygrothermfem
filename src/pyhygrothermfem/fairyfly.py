"""Run Fairyfly's THERM models with HygroThermFEM instead of the THERM 8 application.

``fairyfly_therm.run.run_model`` writes the model to a .thmz file and hands it to
``fairyfly_therm.run.run_thmz``, which calls ``THERM8.exe`` and leaves a ``therm.log`` next
to the file; ``run_model`` then looks for "Calculation complete." in that log, and
``fairyfly_therm.result.THMZResult`` reads the results from the file. :func:`run_thmz`
below does the same job with the open-source engine: same arguments, same return value,
same log line, results written into the .thmz the way THERM writes them. So there are
three ways to use it:

* ``pyhygrothermfem.fairyfly.install()`` once in a session (a Grasshopper component, a
  script): every later ``fairyfly_therm.run.run_model`` runs here;
* call :func:`run_model` or :func:`run_thmz` from this module directly;
* in fairyfly-therm itself, let ``run_thmz`` fall back to this module when no THERM
  executable is found (the change Chris Mackey describes in the Ladybug Tools forum).

fairyfly-therm is only imported when it is needed, so this module works without it.
"""
from __future__ import annotations

import os
import warnings

from .therm import run_thmz as _run_thmz

LOG_NAME = 'therm.log'
COMPLETE = 'Calculation complete.'


def run_thmz(thmz_file, silent=False):
    """Run a .thmz file through HygroThermFEM, in place, as ``fairyfly_therm.run.run_thmz``
    runs it through THERM 8.

    Args:
        thmz_file: Path to the THMZ file to run.
        silent: True to print nothing (the log is written either way).

    Returns:
        The path to the input thmz_file with results inside of it.
    """
    thmz_file = os.path.abspath(thmz_file)
    assert os.path.isfile(thmz_file), 'No THMZ file found at {}.'.format(thmz_file)
    log_file = os.path.join(os.path.dirname(thmz_file), LOG_NAME)
    lines = ['pyhygrothermfem (HygroThermFEM) run of {}'.format(thmz_file)]
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = _run_thmz(thmz_file)
        lines += ['Warning: {}'.format(w.message) for w in caught]
        lines.append(result.summary())
        if not all(case.converged for case in result.cases):
            lines.append('The solution did not converge.')
        else:
            lines.append(COMPLETE)
    except Exception as exc:  # the log is how Fairyfly learns about a failure
        lines.append('Calculation failed: {}: {}'.format(type(exc).__name__, exc))
    text = '\n'.join(lines) + '\n'
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(text)
    if not silent:
        print(text, end='')
    return thmz_file


def run_model(model, directory=None, silent=False, simulation_par=None):
    """``fairyfly_therm.run.run_model`` with HygroThermFEM doing the calculation.

    Args:
        model: A Fairyfly Model.
        directory: Folder for the simulation files (default: Fairyfly's simulation folder).
        silent: True to print nothing.
        simulation_par: A fairyfly-therm SimulationParameter (default: its defaults).

    Returns:
        The path to the .thmz file with results inside of it.
    """
    import fairyfly_therm.run as ff_run
    original = ff_run.run_thmz
    ff_run.run_thmz = run_thmz
    try:
        return ff_run.run_model(model, directory, silent, simulation_par)
    finally:
        ff_run.run_thmz = original


def install():
    """Make fairyfly-therm run every model through HygroThermFEM for the rest of this
    Python session, with or without THERM 8 on the machine."""
    import fairyfly_therm.run as ff_run
    ff_run.run_thmz = run_thmz
