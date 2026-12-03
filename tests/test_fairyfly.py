"""Fairyfly end to end (skipped when fairyfly-therm is not installed): models written by
Fairyfly, meshed and solved here, read back with Fairyfly's own result reader. The
ISO 10211:2017 Annex C two-dimensional cases come in this way too."""
import os

import numpy as np
import pytest

pytest.importorskip('fairyfly_therm')

from ladybug_geometry.geometry3d import Face3D, LineSegment3D, Point3D  # noqa: E402
from fairyfly.boundary import Boundary  # noqa: E402
from fairyfly.model import Model  # noqa: E402
from fairyfly.shape import Shape  # noqa: E402
from fairyfly_therm.condition import SteadyState  # noqa: E402
from fairyfly_therm.material import SolidMaterial  # noqa: E402
from fairyfly_therm.result import THMZResult  # noqa: E402

from pyhygrothermfem import fairyfly as hf  # noqa: E402
from pyhygrothermfem.thmz import read_results  # noqa: E402


def face(points):
    return Face3D([Point3D(x, y) for x, y in points])


def segment(p, q):
    return LineSegment3D.from_end_points(Point3D(*p), Point3D(*q))


def solid(name, k):
    m = SolidMaterial(k, emissivity=0.9)
    m.display_name = name
    return m


def film(name, t, h):
    c = SteadyState(t, h, emissivity=0.0)       # a combined film: no radiation
    c.display_name = name
    return c


def shape(points, material):
    s = Shape(face(points))
    s.properties.therm.material = material
    return s


def boundary(segments, condition, tag=None):
    b = Boundary(tuple(segment(p, q) for p, q in segments))
    b.properties.therm.condition = condition
    if tag:
        b.properties.therm.u_factor_tag = tag
    return b


def to_therm(points, model_points):
    """Fairyfly moves a model so its box starts at x = 100 mm and tops out at y = -100 mm."""
    xs = [p[0] for p in model_points]
    ys = [p[1] for p in model_points]
    return [(x - min(xs) + 100.0, y - max(ys) - 100.0) for x, y in points]


def test_run_model_layers(tmp_path):
    from fairyfly_therm.lib.conditions import exterior
    from fairyfly_therm.lib.materials import air_cavity, concrete
    model = Model.from_layers([100, 200, 100], height=200)
    warm = SteadyState(26, 3.2)
    warm.display_name = 'Warm Interior'
    for s, m in zip(model.shapes, (concrete, air_cavity, concrete)):
        s.properties.therm.material = m
    model.boundaries[0].properties.therm.condition = exterior
    model.boundaries[1].properties.therm.condition = warm
    model.boundaries[1].properties.therm.u_factor_tag = 'Wall Assembly'
    thmz = hf.run_model(model, str(tmp_path / 'sim'), silent=True)
    with open(os.path.join(os.path.dirname(thmz), 'therm.log')) as f:
        assert 'Calculation complete.' in f.read()
    result = THMZResult(thmz)
    assert result.mesh is not None and len(result.temperatures) == len(result.mesh.vertices)
    (u,) = result.u_factors
    # 1D check: films 26 + 0.45 x 4 sigma T^3 and 3.2 + 0.45 x 4 sigma T^3 (view factor 0.5),
    # 2 x 100 mm concrete at 1.95, 200 mm ISO 15099 jamb cavity (about 0.95 W/mK): ~1.92
    assert 1.85 < u.total_u_factor < 2.0


def test_install_patches_fairyfly(tmp_path):
    import fairyfly_therm.run as ff_run
    original = ff_run.run_thmz
    try:
        hf.install()
        assert ff_run.run_thmz is hf.run_thmz
    finally:
        ff_run.run_thmz = original


def test_failure_is_reported_in_the_log(tmp_path):
    bad = tmp_path / 'bad.thmz'
    bad.write_bytes(b'not a zip file')
    hf.run_thmz(str(bad), silent=True)
    log = (tmp_path / 'therm.log').read_text()
    assert 'Calculation complete.' not in log and 'failed' in log


def test_iso_10211_case_1(tmp_path):
    """Half a square column, 1 m x 2 m, k 1; top 20 C, outer side and bottom 0 C, inner side
    a symmetry plane. ISO 10211 Annex C: 28 analytical temperatures, each within 0.1 K."""
    k1 = solid('k = 1', 1.0)
    box = [(0, 0), (1000, 0), (1000, 2000), (0, 2000)]
    model = Model([shape(box, k1)], [
        boundary([((1000, 2000, 0), (0, 2000, 0))], film('20 C', 20.0, 1e6), 'Top'),
        boundary([((0, 2000, 0), (0, 0, 0)), ((0, 0, 0), (1000, 0, 0))], film('0 C', 0.0, 1e6)),
    ])
    model.display_name = 'ISO 10211 case 1'
    thmz = hf.run_model(model, str(tmp_path / 'iso1'), silent=True)
    ref = [[9.7, 13.4, 14.7, 15.1], [5.3, 8.6, 10.3, 10.8], [3.2, 5.6, 7.0, 7.5],
           [2.0, 3.6, 4.7, 5.0], [1.3, 2.3, 3.0, 3.2], [0.7, 1.4, 1.8, 1.9], [0.3, 0.6, 0.8, 0.9]]
    pts = [(250.0 * (j + 1), 2000.0 - 250.0 * (i + 1)) for i in range(7) for j in range(4)]
    T = read_results(thmz)[0].temperature_at(to_therm(pts, box))
    assert np.abs(T - np.ravel(ref)).max() <= 0.1


def test_iso_10211_case_2(tmp_path):
    """Aluminium-framed insulated section between 20 C (R 0.11) and 0 C (R 0.06).
    ISO 10211 Annex C: temperatures at A-I within 0.1 K, heat flow 9.5 W/m within 0.1."""
    al, wood = solid('Aluminium', 230.0), solid('Wood', 0.12)
    ins, conc = solid('Insulation', 0.029), solid('Concrete', 1.15)
    shapes = [
        shape([(0, 0), (500, 0), (500, 1.5), (0, 1.5)], al),
        shape([(0, 1.5), (1.5, 1.5), (1.5, 35), (15, 35), (15, 36.5), (0, 36.5)], al),
        shape([(0, 36.5), (15, 36.5), (15, 41.5), (0, 41.5)], wood),
        shape([(0, 41.5), (500, 41.5), (500, 47.5), (0, 47.5)], conc),
        shape([(1.5, 1.5), (500, 1.5), (500, 41.5), (15, 41.5), (15, 35), (1.5, 35)], ins),
    ]
    model = Model(shapes, [
        boundary([((500, 0, 0), (0, 0, 0))], film('Interior', 20.0, 1 / 0.11), 'Interior'),
        boundary([((0, 47.5, 0), (500, 47.5, 0))], film('Exterior', 0.0, 1 / 0.06)),
    ])
    model.display_name = 'ISO 10211 case 2'
    thmz = hf.run_model(model, str(tmp_path / 'iso2'), silent=True)
    res = read_results(thmz)[0]
    pts = {'A': (0, 47.5), 'B': (500, 47.5), 'C': (0, 41.5), 'D': (15, 41.5), 'E': (500, 41.5),
           'F': (0, 36.5), 'G': (15, 36.5), 'H': (0, 0), 'I': (500, 0)}
    ref = [7.1, 0.8, 7.9, 6.3, 0.8, 16.4, 16.3, 16.8, 18.3]
    T = res.temperature_at(to_therm(list(pts.values()), [(0, 0), (500, 47.5)]))
    assert np.abs(T - ref).max() <= 0.1
    assert abs(res.u_factors['Interior']['heat_flux']) == pytest.approx(9.5, abs=0.1)
