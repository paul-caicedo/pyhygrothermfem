"""The engine binding on its own: problems with known answers."""
import numpy as np
import pytest

from pyhygrothermfem import MultiDomain, engine_version


def strip(xs, ys, material_of):
    """Structured quad mesh over xs x ys; returns nodes (m), elements (1-based), materials."""
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    nid = lambda i, j: i * len(ys) + j + 1
    conn, mats = [], []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            conn.append([nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)])
            mats.append(material_of(0.5 * (xs[i] + xs[i + 1])))
    return nodes, np.array(conn), mats, nid


def test_version():
    assert isinstance(engine_version, str) and engine_version


def test_two_layer_wall_matches_series_resistances():
    # 50 mm k 1.0 | 100 mm k 0.04, films 25 and 8 W/m2K, -20 / 20 C
    xs = np.concatenate([np.linspace(0, 0.05, 6), np.linspace(0.05, 0.15, 11)[1:]])
    ys = np.linspace(0, 0.1, 3)
    nodes, conn, mats, nid = strip(xs, ys, lambda x: 'dense' if x < 0.05 else 'insulation')
    d = MultiDomain()
    d.add_solid_material('dense', 1.0)
    d.add_solid_material('insulation', 0.04)
    d.add_nodes(nodes, temperature=0.0)
    d.add_elements(conn, mats)
    n = len(xs) - 1
    for j in range(len(ys) - 1):
        d.add_bc_convection(nid(0, j + 1), nid(0, j), -20.0, 25.0)
        d.add_bc_convection(nid(n, j), nid(n, j + 1), 20.0, 8.0)
    s = d.steady_state()
    assert s.converged
    q = 40.0 / (1 / 25 + 0.05 / 1.0 + 0.10 / 0.04 + 1 / 8)          # W/m2
    _, _, rates = d.boundary_heat_rates()
    assert abs(rates[rates > 0].sum() / 0.1 - q) / q < 1e-6
    T = np.asarray(s.temperature)
    assert T[nid(0, 0) - 1] == pytest.approx(-20 + q / 25, abs=1e-6)
    assert T[nid(n, 0) - 1] == pytest.approx(20 - q / 8, abs=1e-6)


def test_gas_cavity_conserves_heat():
    # solid | 20 mm air | solid: what enters must leave (thermal-only physics options)
    xs = np.concatenate([np.linspace(0, 0.01, 3), np.linspace(0.01, 0.03, 5)[1:],
                         np.linspace(0.03, 0.04, 3)[1:]])
    ys = np.linspace(0, 0.02, 5)
    nodes, conn, mats, nid = strip(xs, ys, lambda x: 'cav' if 0.01 < x < 0.03 else 'wall')
    d = MultiDomain()
    d.add_solid_material('wall', 0.5, emissivity=0.9)
    d.add_gas_material('cav')
    d.add_nodes(nodes, temperature=0.0)
    d.add_elements(conn, mats)
    n = len(xs) - 1
    for j in range(len(ys) - 1):
        d.add_bc_convection(nid(0, j + 1), nid(0, j), -18.0, 25.0)
        d.add_bc_convection(nid(n, j), nid(n, j + 1), 21.0, 25.0)
    d.steady_state()
    _, _, q = d.boundary_heat_rates()
    gain, loss = q[q < 0].sum(), q[q > 0].sum()
    assert abs(gain + loss) < 1e-6 * abs(loss)
    (cav,) = d.gas_cavity_states()
    assert cav.heat_flow in ('Left', 'Right')
    assert 0.02 < cav.conductivity < 0.5
