"""ISO 10211:2017 Annex C, the two-dimensional validation cases. Each model is written as a
geometry-only THERM .thmz (``thmz_builder``), meshed and solved here, and compared with
the standard's reference values."""
import numpy as np
import pytest

from pyhygrothermfem import run_thmz
from pyhygrothermfem.thmz import read_results
from thmz_builder import write_thmz

pytest.importorskip('scipy')     # geometry-only files are meshed here: the "mesh" extra

FIXED = 1e6                      # W/m2-K: a film this stiff fixes the surface temperature


def test_iso_10211_case_1(tmp_path):
    """Half a square column, 1 m x 2 m, k 1; top 20 C, outer side and bottom 0 C, inner side
    a symmetry plane. ISO 10211 Annex C: 28 analytical temperatures, each within 0.1 K."""
    path = write_thmz(
        tmp_path / 'iso1.thmz',
        materials={'k = 1': 1.0},
        polygons=[('k = 1', [(0, 0), (1000, 0), (1000, 2000), (0, 2000)])],
        conditions={'20 C': (20.0, FIXED), '0 C': (0.0, FIXED), 'Adiabatic': (0.0, 0.0)},
        boundaries=[('20 C', (1000, 2000), (0, 2000), 'Top'),
                    ('0 C', (0, 2000), (0, 0), None),
                    ('0 C', (0, 0), (1000, 0), None),
                    ('Adiabatic', (1000, 0), (1000, 2000), None)])
    run_thmz(path)
    ref = [[9.7, 13.4, 14.7, 15.1], [5.3, 8.6, 10.3, 10.8], [3.2, 5.6, 7.0, 7.5],
           [2.0, 3.6, 4.7, 5.0], [1.3, 2.3, 3.0, 3.2], [0.7, 1.4, 1.8, 1.9], [0.3, 0.6, 0.8, 0.9]]
    pts = [(250.0 * (j + 1), 2000.0 - 250.0 * (i + 1)) for i in range(7) for j in range(4)]
    T = read_results(path)[0].temperature_at(pts)
    assert np.abs(T - np.ravel(ref)).max() <= 0.1


def test_iso_10211_case_2(tmp_path):
    """Aluminium-framed insulated section between 20 C (R 0.11) and 0 C (R 0.06).
    ISO 10211 Annex C: temperatures at A-I within 0.1 K, heat flow 9.5 W/m within 0.1."""
    path = write_thmz(
        tmp_path / 'iso2.thmz',
        materials={'Aluminium': 230.0, 'Wood': 0.12, 'Insulation': 0.029, 'Concrete': 1.15},
        polygons=[
            ('Aluminium', [(0, 0), (500, 0), (500, 1.5), (0, 1.5)]),
            ('Aluminium', [(0, 1.5), (1.5, 1.5), (1.5, 35), (15, 35), (15, 36.5), (0, 36.5)]),
            ('Wood', [(0, 36.5), (15, 36.5), (15, 41.5), (0, 41.5)]),
            ('Concrete', [(0, 41.5), (500, 41.5), (500, 47.5), (0, 47.5)]),
            ('Insulation', [(1.5, 1.5), (500, 1.5), (500, 41.5), (15, 41.5), (15, 35),
                            (1.5, 35)]),
        ],
        conditions={'Interior': (20.0, 1 / 0.11), 'Exterior': (0.0, 1 / 0.06),
                    'Adiabatic': (0.0, 0.0)},
        boundaries=[('Interior', (500, 0), (0, 0), 'Interior'),
                    ('Exterior', (0, 47.5), (500, 47.5), None),
                    ('Adiabatic', (0, 0), (0, 47.5), None),
                    ('Adiabatic', (500, 47.5), (500, 0), None)])
    run_thmz(path)
    res = read_results(path)[0]
    pts = {'A': (0, 47.5), 'B': (500, 47.5), 'C': (0, 41.5), 'D': (15, 41.5), 'E': (500, 41.5),
           'F': (0, 36.5), 'G': (15, 36.5), 'H': (0, 0), 'I': (500, 0)}
    ref = [7.1, 0.8, 7.9, 6.3, 0.8, 16.4, 16.3, 16.8, 18.3]
    T = res.temperature_at(list(pts.values()))
    assert np.abs(T - ref).max() <= 0.1
    assert abs(res.u_factors['Interior']['heat_flux']) == pytest.approx(9.5, abs=0.1)
