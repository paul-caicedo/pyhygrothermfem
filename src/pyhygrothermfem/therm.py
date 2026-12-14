"""Run THERM .thmz models through HygroThermFEM.

``run_thmz`` reads a THERM 8 file (as THERM or Fairyfly writes it), builds the
finite-element problem, solves the steady state, works out the U-factor of every
U-factor tag the way THERM reports it, and writes ``Mesh.xml``,
``SteadyStateMeshResults.xml`` and ``SteadyStateResults.xml`` back into the file.

Two ways in:

* the file already holds a mesh with boundary segments (THERM wrote it, or another tool
  did, as Fairyfly plans to with Rhino meshes): that mesh is solved as it is;
* the file holds only geometry (what Fairyfly writes today): it is meshed here
  (:mod:`pyhygrothermfem.mesher`, which needs scipy: the ``mesh`` extra) and refined
  with the error estimator, as THERM does.
"""
from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import _engine
from .thmz import SIGMA, read_thmz, write_results

GRAVITY = {
    'down': (0.0, -1.0, 0.0), 'up': (0.0, 1.0, 0.0),
    'left': (-1.0, 0.0, 0.0), 'right': (1.0, 0.0, 0.0),
    'into screen': (0.0, 0.0, -1.0), 'out of screen': (0.0, 0.0, 1.0),
}
GLASS_TYPES = ('glass', 'glass out', 'glass in', 'glazing')
NO_RADIATION = 1e-6     # cavity wall emissivity that switches cavity radiation off
CLOSING_TOLERANCE = 1e-4  # m: a closing surface whose ends lie this close to a chain's closes it


# --------------------------------------------------------------------------- problem
@dataclass
class Problem:
    """A 2D steady-state thermal problem in the engine's terms (metres, 1-based nodes)."""
    model_type: str
    nodes: np.ndarray                       # (n, 2) metres
    elements: np.ndarray                    # (m, 4) 1-based, CCW, triangles repeat node 3
    element_material: list                  # engine material name per element
    material_ids: np.ndarray                # THERM-style material id per element (output)
    solids: dict = field(default_factory=dict)      # name -> (conductivity, emissivity)
    gases: dict = field(default_factory=dict)       # name -> (standard, [(fraction, PureGas|name)])
    convections: list = field(default_factory=list)  # (n1, n2, h, T, rh)
    temperatures: list = field(default_factory=list)  # (n1, n2, T)
    fluxes: list = field(default_factory=list)       # (n1, n2, q)
    radiations: list = field(default_factory=list)   # (n1, n2, emissivity, T)
    enclosure_segments: list = field(default_factory=list)  # (n1, n2, emissivity, id)
    open_enclosures: dict = field(default_factory=dict)      # id -> T
    closing_ids: list = field(default_factory=list)          # enclosure of each closing surface
    cavity_emissivity: dict = field(default_factory=dict)    # (n1, n2) -> emissivity
    segment_tags: dict = field(default_factory=dict)         # (n1, n2) -> U-factor tag
    gravity: tuple = (0.0, -1.0, 0.0)
    view_factor_smoothing: bool = True
    tolerance: float = 1e-5
    relaxation: float = 1.0
    max_iterations: int = 50
    initial_temperature: float = 20.0


def _gas(name, mixtures, pure):
    """An engine Gas for a THERM gas name (a mixture in Gases.xml, or a standard gas)."""
    comps = mixtures.get(name)
    if comps:
        items = []
        for fraction, pure_name in comps:
            pg = pure.get(pure_name)
            if pg is not None:
                data = _engine.GasData(pg.name, pg.molecular_weight, pg.specific_heat_ratio,
                                       pg.specific_heat, pg.conductivity, pg.viscosity)
            else:
                data = _engine.GasData.standard(_standard_gas(pure_name))
            items.append((fraction, data))
        return _engine.Gas(items)
    return _engine.Gas([(1.0, _engine.GasData.standard(_standard_gas(name)))])


def _standard_gas(name):
    key = (name or 'Air').strip().lower()
    for gd in (_engine.GasDef.Air, _engine.GasDef.Argon, _engine.GasDef.Krypton,
               _engine.GasDef.Xenon):
        if gd.name.lower() == key:
            return gd
    raise ValueError('Gas "{}" is neither in the file\'s Gases.xml nor a standard gas '
                     '(Air, Argon, Krypton, Xenon).'.format(name))


def build_domain(problem, gas_lookup):
    """The engine model for a Problem. ``gas_lookup(name) -> (standard, Gas)``."""
    d = _engine.MultiDomain(thermal=True, moisture=False)
    settings = _engine.SolverSettings()
    settings.error_tolerance = problem.tolerance
    settings.relaxation_parameter = problem.relaxation
    settings.max_iterations = max(int(problem.max_iterations), 1)
    d.set_solver_settings(settings)
    d.set_gravity(*problem.gravity)
    for name, (k, eps) in problem.solids.items():
        d.add_solid_material(name, k, emissivity=eps)
    for name in problem.gases:
        standard, gas = gas_lookup(name)
        d.add_gas_material(name, standard, gas)
    d.add_nodes(problem.nodes, temperature=problem.initial_temperature)
    d.add_elements(problem.elements, problem.element_material)
    for n1, n2, h, t, rh in problem.convections:
        if h > 0:
            d.add_bc_convection(n1, n2, t, h, rh)
    for n1, n2, t in problem.temperatures:
        d.add_bc_temperature(n1, n2, t)
    for n1, n2, q in problem.fluxes:
        if q != 0:
            d.add_bc_heat_flux(n1, n2, q)
    for n1, n2, eps, t in problem.radiations:
        if eps > 0:
            d.add_bc_blackbody_radiation(n1, n2, eps, t)
    if problem.enclosure_segments:
        segs = [_engine.EnclosureRadiationSegment(n1, n2, eps, enc)
                for n1, n2, eps, enc in problem.enclosure_segments]
        d.add_enclosure_radiation(segs, dict(problem.open_enclosures),
                                  problem.view_factor_smoothing)
    for (n1, n2), eps in problem.cavity_emissivity.items():
        d.set_cavity_surface_emissivity(n1, n2, eps)
    return d


# --------------------------------------------------------------------------- geometry
def points_in_polygon(points, polygon):
    """Even-odd test of many points against one polygon (both (n, 2))."""
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    x1, y1 = polygon[:, 0][None, :], polygon[:, 1][None, :]
    x2, y2 = np.roll(polygon[:, 0], -1)[None, :], np.roll(polygon[:, 1], -1)[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        crosses = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return (np.count_nonzero(crosses, axis=1) % 2) == 1


def polygon_area(points):
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _on_segment(p, a, b, tol):
    """Distance test of point(s) p (n, 2) to segment a-b."""
    ab = np.subtract(b, a)
    L2 = float(np.dot(ab, ab))
    if L2 == 0:
        return np.hypot(*(p - a).T) <= tol
    t = np.clip(((p - a) @ ab) / L2, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.hypot(*(p - proj).T) <= tol


def segments_on_boundaries(seg_mm, boundaries, tol):
    """For each mesh segment (n, 2, 2) in mm, the index of the model boundary it lies on
    (both ends within ``tol``), or -1."""
    owner = np.full(len(seg_mm), -1, dtype=np.int64)
    if len(seg_mm) == 0:
        return owner
    p1, p2 = seg_mm[:, 0, :], seg_mm[:, 1, :]
    for i, b in enumerate(boundaries):
        a, c = np.asarray(b.start, float), np.asarray(b.end, float)
        hit = (owner < 0) & _on_segment(p1, a, c, tol) & _on_segment(p2, a, c, tol)
        owner[hit] = i
    return owner


# --------------------------------------------------------------------------- materials
class MaterialMap:
    """Turns model polygons into engine materials. Each frame-cavity polygon gets its own
    gas material, so the engine treats every cavity on its own as THERM does."""

    def __init__(self, model):
        self.model = model
        self.solids, self.gases = {}, {}
        self._gas_defs = {}

    def for_polygon(self, poly):
        model = self.model
        ptype = (poly.type or '').lower()
        if poly.glazing_system is not None or ptype in GLASS_TYPES or ptype == 'gap':
            gs = model.glazing_systems.get(poly.glazing_system)
            if gs is None and len(model.glazing_systems) == 1:
                gs = next(iter(model.glazing_systems.values()))
            if gs is None:
                raise ValueError('Polygon {} belongs to a glazing system the file does not '
                                 'define.'.format(poly.id))
            idx = poly.glazing_index or 0
            if ptype == 'gap':
                k = gs.gap_conductivities[idx]
                name = 'IGU {} gap {}'.format(gs.id, idx + 1)
                self.solids[name] = (k, 0.9)
            else:
                layer = gs.layers[idx]
                name = 'IGU {} glass {}'.format(gs.id, idx + 1)
                eps = layer.emissivity2 if idx == len(gs.layers) - 1 else layer.emissivity1
                self.solids[name] = (layer.conductivity, eps)
            return name
        if poly.cavity_gas is not None and model.material_for(poly) is None:
            # THERM 8.1 draws a frame cavity as a polygon that names its gas
            if poly.ventilated:
                warnings.warn('Frame cavity {} is ventilated; it is solved as an unventilated '
                              'cavity.'.format(poly.id))
            name = 'Frame cavity #{}'.format(poly.id)
            self.gases[name] = (model.options.frame_cavity_model, poly.cavity_gas)
            return name
        mat = model.material_for(poly)
        if mat is None:
            raise ValueError('Polygon {} uses material "{}", which Materials.xml does not '
                             'define.'.format(poly.id, poly.material_name))
        if mat.kind == 'solid':
            self.solids[mat.name] = (mat.conductivity, mat.emissivity_front)
            return mat.name
        if mat.kind == 'cavity':
            name = '{} #{}'.format(mat.name, poly.id)
            self.gases[name] = (mat.cavity_standard, mat.gas)
            return name
        raise NotImplementedError('Material "{}" is neither a solid nor a frame cavity; '
                                  'this kind of material is not supported yet.'.format(mat.name))

    def gas_lookup(self, name):
        if name not in self._gas_defs:
            standard_name, gas_name = self.gases[name]
            standard = (_engine.CavityStandard.CEN if 'cen' in (standard_name or '').lower()
                        else _engine.CavityStandard.ISO15099)
            self._gas_defs[name] = (standard, _gas(gas_name, self.model.gases,
                                                   self.model.pure_gases))
        return self._gas_defs[name]

    def is_gas(self, name):
        return name in self.gases


def mesh_to_model_mm(model, xy_m):
    return np.asarray(xy_m) * 1000.0 + np.asarray(model.mesh_origin)


def model_mm_to_mesh(model, xy_mm):
    return (np.asarray(xy_mm, float) - np.asarray(model.mesh_origin)) / 1000.0


# --------------------------------------------------------------------------- model conditions
def _surface_emissivity(boundary, poly, mm):
    if boundary is not None and not boundary.use_global_emissivity and boundary.emissivity >= 0:
        return boundary.emissivity
    name = mm.for_polygon(poly)
    if name in mm.solids:
        return mm.solids[name][1]
    return 0.9


def apply_model_conditions(model, p, P_mm, rings, polys, mm, tol):
    """Boundary segments of a mesh that has none: its free edges (oriented with the solid on
    their left, as THERM writes them), each with the condition of the model boundary it lies
    on. ``P_mm`` are the node coordinates in model millimetres (node i at row i - 1),
    ``rings`` each element's nodes counter-clockwise and ``polys`` each element's polygon."""
    directed = {}
    for ring, poly in zip(rings, polys):
        for i in range(len(ring)):
            directed[(int(ring[i]), int(ring[(i + 1) % len(ring)]))] = poly
    free = [(a, b, poly) for (a, b), poly in directed.items() if (b, a) not in directed]
    if not free:
        return
    seg_mm = np.array([[P_mm[a - 1], P_mm[b - 1]] for a, b, _ in free])
    # Outer boundaries first: where a frame cavity opens to the room (a slot between two
    # extrusions) THERM puts both a cavity surface and the room's condition on the opening,
    # and the room's one is what the free edge sees. Taking the cavity surface there would
    # cut the room's radiation enclosure in two.
    bounds = sorted(model.boundaries, key=lambda b: (b.type or '').lower()
                    not in ('boundary condition', 'enclosure'))
    on = segments_on_boundaries(seg_mm, bounds, tol)
    unmatched = 0
    enclosure, grey = [], set()
    for (a, b, poly), bi in zip(free, on):
        if bi < 0:
            unmatched += 1
            continue
        bnd = bounds[bi]
        cond = model.conditions.get(bnd.name)
        if cond is None:
            if (bnd.type or '').lower() in ('boundary condition', 'enclosure'):
                raise ValueError('Boundary condition "{}" is not defined in SteadyStateBC.xml.'
                                 .format(bnd.name))
            continue
        if cond.film_coefficient > 0:
            p.convections.append((a, b, cond.film_coefficient, cond.temperature, cond.humidity))
        if cond.flux:
            p.fluxes.append((a, b, cond.flux))
        if cond.radiation is not None:
            eps = _surface_emissivity(bnd, poly, mm)
            if cond.radiation == 'blackbody':
                env = cond.radiation_emissivity
                if env > 0 and eps > 0 and cond.view_factor > 0:   # 0: radiation off
                    eff = cond.view_factor / (1.0 / eps + 1.0 / env - 1.0)
                    p.radiations.append((a, b, eff, cond.radiation_temperature))
            else:
                if abs(cond.radiation_emissivity - 1.0) > 1e-9:
                    grey.add(cond.name)
                enclosure.append((a, b, eps, cond.radiation_temperature))
    if grey:
        warnings.warn('Automatic-enclosure surroundings are taken as black; the emissivity '
                      'given in {} is not used.'.format(', '.join(sorted(grey))))
    if unmatched:
        warnings.warn('{} boundary segment(s) of the mesh lie on no model boundary and are '
                      'treated as adiabatic.'.format(unmatched))
    _group_open_enclosures(p, enclosure)


def _group_open_enclosures(p, segments):
    """Automatic enclosures: connected runs of radiating segments with the same surroundings
    temperature (to 0.01 K: THERM's own conditions differ in the sixth decimal), each open to
    black surroundings at that temperature."""
    parent = {}

    def find(n):
        while parent.setdefault(n, n) != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for a, b, _, t in segments:
        parent[find((a, round(t, 2)))] = find((b, round(t, 2)))
    ids = {}
    for a, b, eps, t in segments:
        enc = ids.setdefault(find((a, round(t, 2))), len(ids) + 1)
        p.enclosure_segments.append((a, b, eps, enc))
        p.open_enclosures.setdefault(enc, t)


def problem_from_file_mesh(model, case):
    """Problem for a file mesh without boundary segments (THERM 8.1 running HygroThermFEM
    stores its mesh so): the conditions come from the model's boundaries."""
    used = np.unique(case.elements.ravel())
    keep = np.zeros(len(case.nodes), dtype=bool)
    keep[used] = True
    new_index = np.cumsum(keep)
    nodes = case.nodes[keep]
    elements = new_index[case.elements]
    P_mm = mesh_to_model_mm(model, nodes)
    rings = []
    for e in elements.tolist():
        ring = e[:3] if e[2] == e[3] else e
        x = P_mm[np.array(ring) - 1]
        area = np.dot(x[:, 0], np.roll(x[:, 1], -1)) - np.dot(x[:, 1], np.roll(x[:, 0], -1))
        rings.append(ring if area > 0 else ring[::-1])
    elements = np.array([r + [r[-1]] if len(r) == 3 else r for r in rings], dtype=np.int64)
    mm, names, owners = _materials_by_vote(model, case, P_mm, elements)
    p = Problem(model_type=case.model_type, nodes=nodes, elements=elements,
                element_material=names, material_ids=case.material_ids.copy(),
                solids=mm.solids, gases={k: None for k in mm.gases})
    tol = max(model.options.float_tolerance or 0.0, 0.05)
    apply_model_conditions(model, p, P_mm, rings, owners, mm, tol)
    _assign_tags_and_cavity_walls(model, p, mm)
    return p, mm, keep


def _materials_by_vote(model, case, P_mm, elements):
    """Engine material of every element: each THERM material id goes to the polygon that
    most of its elements' centroids lie in."""
    cent = np.array([P_mm[np.unique(e) - 1].mean(axis=0) for e in elements])
    mm = MaterialMap(model)
    names, owners = [None] * len(elements), [None] * len(elements)
    boxes = [(poly, poly.points.min(axis=0), poly.points.max(axis=0)) for poly in model.polygons
             if len(poly.points) >= 3]
    for mid in np.unique(case.material_ids):
        sel = np.flatnonzero(case.material_ids == mid)
        # the vote, then each element's own polygon (a material id may span polygons)
        owner = np.full(len(sel), -1)
        for k, (poly, lo, hi) in enumerate(boxes):
            c = cent[sel]
            box = np.flatnonzero((owner < 0) & np.all(c >= lo - 1e-9, axis=1)
                                 & np.all(c <= hi + 1e-9, axis=1))
            if len(box):
                owner[box[points_in_polygon(c[box], poly.points)]] = k
        found = owner[owner >= 0]
        if not len(found):
            raise ValueError('Elements of material id {} lie in no polygon.'.format(mid))
        best = np.bincount(found).argmax()
        name = mm.for_polygon(boxes[best][0])
        for i, o in zip(sel, owner):
            names[i] = name
            owners[i] = boxes[o if o >= 0 else best][0]
    return mm, names, owners


# --------------------------------------------------------------------------- THERM mesh
def problem_from_therm_mesh(model, case):
    """Problem for a mesh case that already carries THERM's boundary segments."""
    used = np.unique(case.elements.ravel())
    keep = np.zeros(len(case.nodes), dtype=bool)
    keep[used] = True
    new_index = np.cumsum(keep)          # 1-based engine index for kept rows
    old_to_new = lambda i1: int(new_index[i1 - 1]) if keep[i1 - 1] else 0   # 1-based in
    nodes = case.nodes[keep]
    elements = new_index[case.elements]  # 0-based rows -> 1-based engine indices
    # material of each THERM material id: the polygon most of its elements sit in
    centroids = np.array([case.nodes[np.unique(e)].mean(axis=0) for e in case.elements])
    cent_mm = mesh_to_model_mm(model, centroids)
    mm = MaterialMap(model)
    names = [None] * len(elements)
    for mid in np.unique(case.material_ids):
        sel = np.flatnonzero(case.material_ids == mid)
        best, best_hits = None, 0
        for poly in model.polygons:
            hits = int(np.count_nonzero(points_in_polygon(cent_mm[sel], poly.points)))
            if hits > best_hits:
                best, best_hits = poly, hits
        if best is None:
            raise ValueError('Elements of material id {} lie in no polygon.'.format(mid))
        name = mm.for_polygon(best)
        for i in sel:
            names[i] = name
    p = Problem(model_type=case.model_type, nodes=nodes, elements=elements,
                element_material=names, material_ids=case.material_ids.copy(),
                solids=mm.solids, gases={k: None for k in mm.gases})
    for n1, n2, h, t1, t2 in case.convections:
        a, b = old_to_new(n1), old_to_new(n2)
        if a and b:
            p.convections.append((a, b, h, 0.5 * (t1 + t2), 0.5))
    for n1, n2, coef, t1, t2 in case.radiations:
        a, b = old_to_new(n1), old_to_new(n2)
        if a and b:
            p.radiations.append((a, b, coef / SIGMA, 0.5 * (t1 + t2)))
    segments, closings = [], []
    for n1, n2, code, eps, t in case.enclosures:
        if code == 0:
            a, b = old_to_new(n1), old_to_new(n2)
            if a and b:
                segments.append((a, b, eps))
        else:
            closings.append((case.nodes[n1 - 1], case.nodes[n2 - 1], t))
    p.enclosure_segments, p.open_enclosures, p.closing_ids = group_enclosures(
        nodes, segments, closings)
    fixed = {}
    for node, t in case.temperatures:
        a = old_to_new(node)
        if a:
            fixed[a] = t
    if fixed:
        edges = _element_edges(elements)
        for (a, b) in edges:
            if a in fixed and b in fixed:
                p.temperatures.append((a, b, 0.5 * (fixed[a] + fixed[b])))
    _assign_tags_and_cavity_walls(model, p, mm)
    return p, mm, keep


def group_enclosures(nodes, segments, closings):
    """Split radiation-enclosure segments into enclosures.

    ``Mesh.xml`` lists every enclosure's surface segments (condCode 0) without saying which
    enclosure each belongs to, plus one black closing surface (condCode 1, on two nodes of
    its own) for each enclosure that is open to surroundings at a set temperature. Surface
    segments that share nodes form one enclosure; a closing surface belongs to the open
    chain whose two free ends it joins.

    Returns ``(segments with enclosure ids, {id: surroundings temperature}, the enclosure
    id of each closing surface)``.
    """
    parent = {}

    def find(n):
        while parent.setdefault(n, n) != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for a, b, _ in segments:
        parent[find(a)] = find(b)
    roots = sorted({find(a) for a, _, _ in segments})
    ids = {r: i + 1 for i, r in enumerate(roots)}
    degree = {}
    for a, b, _ in segments:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    ends = {}
    for n, d in degree.items():
        if d == 1:
            ends.setdefault(ids[find(n)], []).append(n)
    open_temps, closing_ids, stray = {}, [], []
    for k, (p1, p2, t) in enumerate(closings):
        best, best_d = None, None
        for enc, en in ends.items():
            if enc in open_temps or len(en) != 2:
                continue
            e1, e2 = nodes[en[0] - 1], nodes[en[1] - 1]
            d = min(np.hypot(*(p1 - e1)) + np.hypot(*(p2 - e2)),
                    np.hypot(*(p1 - e2)) + np.hypot(*(p2 - e1)))
            if best_d is None or d < best_d:
                best, best_d = enc, d
        if best is None or best_d > CLOSING_TOLERANCE:
            stray.append(k)
            closing_ids.append(None)
            continue
        open_temps[best] = t
        closing_ids.append(best)
    enc_of = {r: ids[r] for r in roots}
    if stray:
        # A closing surface that joins no chain's ends: THERM made one enclosure of every
        # chain still open and closed it with this one surface (it does so when an exterior
        # and an interior boundary both use automatic-enclosure radiation). Re-solve it so,
        # since this mesh is THERM's own problem; the model's conditions keep them apart.
        loose = sorted({ids[find(n)] for n, d in degree.items() if d == 1} - set(open_temps))
        if loose:
            target = loose[0]
            t = closings[stray[0]][2]
            for r, enc in enc_of.items():
                if enc in loose:
                    enc_of[r] = target
            open_temps[target] = t
            for k in stray:
                closing_ids[k] = target
            if len(loose) > 1:
                warnings.warn('THERM closed {} separate radiation enclosures with one black '
                              'surface at {:g} C, so surfaces facing different surroundings '
                              'see that one temperature. This mesh is re-solved as THERM did; '
                              'run with remesh=True for the conditions as the model gives '
                              'them.'.format(len(loose), t))
        elif any(c is None for c in closing_ids):
            raise ValueError('A radiation enclosure closing surface matches no open enclosure.')
    seg_ids = [(a, b, eps, enc_of[find(a)]) for a, b, eps in segments]
    renumber = {e: i + 1 for i, e in enumerate(sorted({s[3] for s in seg_ids}))}
    return ([(a, b, eps, renumber[e]) for a, b, eps, e in seg_ids],
            {renumber[e]: t for e, t in open_temps.items()},
            [renumber.get(c) for c in closing_ids])


def _element_edges(elements):
    edges = {}
    for e in elements:
        ring = [e[0], e[1], e[2]] if e[2] == e[3] else list(e)
        for i in range(len(ring)):
            a, b = int(ring[i]), int(ring[(i + 1) % len(ring)])
            key = (a, b) if a < b else (b, a)
            edges[key] = edges.get(key, 0) + 1
    return edges


def _assign_tags_and_cavity_walls(model, p, mm):
    """U-factor tags of the boundary segments, and frame-cavity wall emissivities, from the
    model's boundaries (matched geometrically, so any mesh can be used)."""
    tol = max(model.options.float_tolerance, 0.05)
    tagged = [b for b in model.boundaries if b.flux_tag]
    segs = {}
    for group in (p.convections, p.radiations, p.temperatures, p.fluxes,
                  p.enclosure_segments):
        for item in group:
            segs[_key(item[0], item[1])] = True
    keys = list(segs)
    if keys and tagged:
        seg_mm = np.array([[mesh_to_model_mm(model, p.nodes[a - 1]),
                            mesh_to_model_mm(model, p.nodes[b - 1])] for a, b in keys])
        owner = segments_on_boundaries(seg_mm, tagged, tol)
        for key, o in zip(keys, owner):
            if o >= 0:
                p.segment_tags[key] = tagged[o].flux_tag
    # Frame-cavity walls whose boundary sets its own emissivity. In THERM's Radiance mode
    # (shading layers, whose infrared exchange WINDOW handles) cavities carry no radiation:
    # that reproduces THERM's result for its cellular-shade sample (ID50) within 0.1 %,
    # where radiation at the walls' emissivity gives 62 % more heat.
    if not mm.gases:
        return
    cav_bounds = [b for b in model.boundaries if (b.type or '').lower() == 'frame cavity'
                  and not b.use_global_emissivity]
    radiance = model.options.radiance_mode
    if not cav_bounds and not radiance:
        return
    gas_edges = []
    for e, name in zip(p.elements, p.element_material):
        if not mm.is_gas(name):
            continue
        ring = [e[0], e[1], e[2]] if e[2] == e[3] else list(e)
        for i in range(len(ring)):
            gas_edges.append((int(ring[i]), int(ring[(i + 1) % len(ring)])))
    if radiance:
        for a, b in gas_edges:
            p.cavity_emissivity[(a, b)] = NO_RADIATION
        return
    seg_mm = np.array([[mesh_to_model_mm(model, p.nodes[a - 1]),
                        mesh_to_model_mm(model, p.nodes[b - 1])] for a, b in gas_edges])
    owner = segments_on_boundaries(seg_mm, cav_bounds, tol)
    for (a, b), o in zip(gas_edges, owner):
        if o >= 0:
            p.cavity_emissivity[(a, b)] = cav_bounds[o].emissivity


# --------------------------------------------------------------------------- results
def delta_t(problem):
    temps = [t for _, _, h, t, _ in problem.convections if h > 0]
    temps += [t for _, _, t in problem.temperatures]
    if len(temps) < 2:
        return 0.0
    return max(temps) - min(temps)


def tag_geometry(model):
    """Total length and X/Y extents (mm) of each U-factor tag, from the model's boundaries."""
    geo = {}
    for b in model.boundaries:
        if b.flux_tag:
            geo.setdefault(b.flux_tag, []).append((b.start, b.end))
    out = {}
    for tag, segs in geo.items():
        pts = np.array(segs, dtype=float)
        d = pts[:, 1, :] - pts[:, 0, :]
        allp = pts.reshape(-1, 2)
        out[tag] = (float(np.hypot(d[:, 0], d[:, 1]).sum()),
                    float(np.ptp(allp[:, 0])), float(np.ptp(allp[:, 1])))
    return out


def u_factors(problem, rates, has_glazing, geometry=None):
    """U-factor of each tag, per THERM projection. ``rates`` maps (n1, n2) -> W/m;
    ``geometry`` gives each tag's lengths in mm (else they come from the mesh)."""
    dt = delta_t(problem)
    by_tag = {}
    for key, tag in problem.segment_tags.items():
        by_tag.setdefault(tag, []).append(key)
    results = []
    for tag, keys in by_tag.items():
        q = sum(rates.get(k, 0.0) for k in keys)
        if geometry and tag in geometry:
            total, proj_x, proj_y = geometry[tag]
        else:
            pts = np.array([[problem.nodes[a - 1], problem.nodes[b - 1]] for a, b in keys]) * 1e3
            d = pts[:, 1, :] - pts[:, 0, :]
            total = float(np.hypot(d[:, 0], d[:, 1]).sum())
            allp = pts.reshape(-1, 2)
            proj_x, proj_y = float(np.ptp(allp[:, 0])), float(np.ptp(allp[:, 1]))
        proj_x = 0.0 if proj_x < 1e-3 else proj_x
        proj_y = 0.0 if proj_y < 1e-3 else proj_y

        def u(length):
            if length <= 0 or dt == 0:
                return None
            return abs(q) / (dt * length / 1000.0)

        glass_plane = proj_y if has_glazing else proj_x
        projections = [
            ('Total Length', total, u(total), None),
            ('Projected X', proj_x, u(proj_x), None),
            ('Projected Y', proj_y, u(proj_y), None),
            ('Custom Length', None, None, None),
            ('Projected in glass plane', glass_plane, u(glass_plane), 0.0),
            ('Custom Rotation', proj_x, u(proj_x), 0.0),
        ]
        projections = [(n, L, v, a) if (L is None or v is not None) else (n, None, None, a)
                       for n, L, v, a in projections]
        results.append({'tag': tag, 'delta_t': dt, 'heat_flux': q,
                        'default_display': 'Projected Y' if has_glazing else 'Total Length',
                        'projections': projections, 'nodes': _tag_nodes(keys)})
    return results


def _tag_nodes(keys):
    """Nodes of a tag along its boundary (each chain of segments end to end)."""
    adj = {}
    for a, b in keys:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    starts = sorted(n for n, nb in adj.items() if len(nb) == 1) or sorted(adj)[:1]
    order, seen = [], set()
    for s in starts + sorted(adj):
        node = s
        while node is not None and node not in seen:
            seen.add(node)
            order.append(node)
            node = next((n for n in adj[node] if n not in seen), None)
    return order


@dataclass
class CaseResult:
    """One solved case (THERM's "U-factor" or "Condensation Resistance" model)."""
    model_type: str
    u_factors: list
    error_percent: float
    nodes: int
    elements: int
    mesh_passes: int
    converged: bool

    def u_factor(self, tag, projection='Total Length'):
        for uf in self.u_factors:
            if uf['tag'] == tag:
                for name, _, value, _ in uf['projections']:
                    if name == projection:
                        return value
                raise KeyError(projection)
        raise KeyError(tag)


@dataclass
class RunResult:
    """What :func:`run_thmz` did: the solved cases, where they were written, how long."""
    path: str
    cases: list
    seconds: float
    mesh_source: str              # 'mesh from file' or 'meshed here'

    @property
    def main(self):
        """The U-factor case (the first case when there is none of that name)."""
        return next((c for c in self.cases if c.model_type.lower().startswith('u-factor')),
                    self.cases[0])

    @property
    def u_factors(self):
        return self.main.u_factors

    @property
    def error_percent(self):
        return self.main.error_percent

    def u_factor(self, tag, projection='Total Length'):
        return self.main.u_factor(tag, projection)

    def summary(self):
        lines = ['{} ({}, {:.1f} s)'.format(os.path.basename(self.path), self.mesh_source,
                                            self.seconds)]
        for case in self.cases:
            lines.append('{}: {} nodes, {} elements, error {:.2f} %, {} mesh pass(es){}'.format(
                case.model_type, case.nodes, case.elements, case.error_percent,
                case.mesh_passes, '' if case.converged else ', NOT CONVERGED'))
            for uf in case.u_factors:
                tot = next(v for n, _, v, _ in uf['projections'] if n == 'Total Length')
                lines.append('  {:<30s} q = {:9.4f} W/m  dT = {:g} K  U(total) = {}'.format(
                    uf['tag'], uf['heat_flux'], uf['delta_t'],
                    '{:.4f} W/m2K'.format(tot) if tot is not None else '-'))
        return '\n'.join(lines)


def _key(a, b):
    return (a, b) if a < b else (b, a)


def solve_problem(problem, gas_lookup):
    """Build and solve a problem. Returns (domain, solution, rates, edges): ``rates`` maps a
    segment (sorted node pair) to the heat it loses (W/m, all its conditions together);
    ``edges`` lists (type, node1, node2, rate) per boundary condition, as THERM reports."""
    domain = build_domain(problem, gas_lookup)
    solution = domain.steady_state()
    n1, n2, rate = domain.boundary_heat_rates('thermal')
    expected = ([('Convection', a, b) for a, b, h, _, _ in problem.convections if h > 0]
                + [('Temperature', a, b) for a, b, _ in problem.temperatures]
                + [('Flux', a, b) for a, b, q in problem.fluxes if q != 0]
                + [('Radiation', a, b) for a, b, e, _ in problem.radiations if e > 0]
                + [('Radiation Enclosure', a, b) for a, b, _, _ in problem.enclosure_segments])
    rates, edges, j = {}, [], 0
    for a, b, q in zip(n1.tolist(), n2.tolist(), rate.tolist()):
        while j < len(expected) and expected[j][1:] != (a, b):
            j += 1
        kind = expected[j][0] if j < len(expected) else 'Convection'
        j += 1
        rates[_key(a, b)] = rates.get(_key(a, b), 0.0) + q
        edges.append((kind, a, b, q))
    return domain, solution, rates, edges


def _solve_case(model, problem, mm, has_glazing, target):
    _apply_options(model, problem)
    domain, solution, rates, edges = solve_problem(problem, mm.gas_lookup)
    est = domain.estimate_error(target)
    ufs = u_factors(problem, rates, has_glazing, tag_geometry(model))
    return domain, solution, edges, est, ufs


def _result_dicts(problem, solution, edges, ufs, err, file_nodes=None, file_elements=None,
                  keep=None, file_bcs=None):
    """Mesh.xml and SteadyStateMeshResults.xml content of one case. With ``keep`` the
    problem was cut out of a file mesh (``file_nodes``/``file_elements``), whose node
    numbers are kept; ``file_bcs`` are the file's boundary segments, written back unchanged.
    Without them the segments stay out of Mesh.xml, as THERM 8.1 writes it when it runs
    HygroThermFEM (the conditions live in the model)."""
    if keep is not None:
        nodes = file_nodes
        temps = np.zeros(len(nodes))
        flux = np.zeros((len(nodes), 2))
        for node, t in (file_bcs or {}).get('temperatures', []):
            temps[node - 1] = t                    # unconnected (closing-surface) nodes
        temps[keep] = solution.temperature
        flux[keep] = solution.heat_flux
        index_map = np.flatnonzero(keep) + 1
        elements0 = file_elements
    else:
        nodes = problem.nodes
        temps, flux = solution.temperature, solution.heat_flux
        index_map = np.arange(1, len(nodes) + 1)
        elements0 = problem.elements - 1
    to_file = lambda i: int(index_map[i - 1])
    mesh_case = {'model_type': problem.model_type, 'nodes': nodes, 'elements': elements0,
                 'material_ids': problem.material_ids}
    if file_bcs is not None:
        mesh_case.update(file_bcs)
        edge_rows = _file_edge_rows(problem, edges, file_nodes, keep, file_bcs)
    else:
        edge_rows = [(kind, float(np.hypot(*(problem.nodes[b - 1] - problem.nodes[a - 1]))), q)
                     for kind, a, b, q in edges]
    result_case = {'model_type': problem.model_type, 'temperature': temps, 'heat_flux': flux,
                   'edge_rates': edge_rows, 'error_percent': err, 'u_factors': ufs,
                   'tag_nodes': {uf['tag']: [to_file(n) for n in uf['nodes']] for uf in ufs}}
    return mesh_case, result_case


def _file_edge_rows(problem, edges, file_nodes, keep, bcs):
    """Heat rate of every boundary segment of a file mesh, in the file's own order (as
    THERM lists them): convections, radiations, then enclosure surfaces, each enclosure's
    closing surface taking what its enclosure's surfaces exchange."""
    engine = np.zeros(len(file_nodes) + 1, dtype=np.int64)
    engine[np.flatnonzero(keep) + 1] = np.arange(1, int(keep.sum()) + 1)
    by_kind = {}
    for kind, a, b, q in edges:
        d = by_kind.setdefault(kind, {})
        d[_key(a, b)] = d.get(_key(a, b), 0.0) + q

    def rate(kind, n1, n2):
        a, b = engine[n1], engine[n2]
        return by_kind.get(kind, {}).get(_key(a, b), 0.0) if a and b else 0.0

    def length(n1, n2):
        return float(np.hypot(*(file_nodes[n2 - 1] - file_nodes[n1 - 1])))

    rows = [('Convection', length(n1, n2), rate('Convection', n1, n2))
            for n1, n2, *_ in bcs['convections']]
    rows += [('Radiation', length(n1, n2), rate('Radiation', n1, n2))
             for n1, n2, *_ in bcs['radiations']]
    per_enclosure = {}
    for a, b, _, enc in problem.enclosure_segments:
        q = by_kind.get('Radiation Enclosure', {}).get(_key(a, b), 0.0)
        per_enclosure[enc] = per_enclosure.get(enc, 0.0) + q
    closing = iter(problem.closing_ids)
    for n1, n2, code, *_ in bcs['enclosures']:
        if code == 0:
            q = rate('Radiation Enclosure', n1, n2)
        else:
            q = -per_enclosure.get(next(closing, None), 0.0)
        rows.append(('Radiation Enclosure', length(n1, n2), q))
    return rows


# --------------------------------------------------------------------------- entry point
def run_thmz(path, output=None, remesh=False, mesh_parameter=None, max_error=None,
             max_mesh_iterations=None, write=True, verbose=False):
    """Run a THERM .thmz file and write the results into it (or into ``output``).

    Args:
        path: the .thmz file.
        output: where to write the solved file; defaults to updating ``path`` in place.
        remesh: mesh the geometry here even when the file already holds a mesh.
        mesh_parameter, max_error, max_mesh_iterations: override the file's mesh control
            (THERM's "mesh parameter", "error energy norm %" and "maximum iterations").
        write: set False to solve without touching any file.
        verbose: print each mesh pass.

    Returns:
        A :class:`RunResult` with the U-factors and run statistics of every case.
    """
    t0 = time.perf_counter()
    model = read_thmz(path)
    has_glazing = bool(model.glazing_systems)
    opts = model.options
    target = max_error if max_error is not None else opts.error_energy_norm
    out_path = os.path.abspath(output or model.path)
    file_cases = list(model.mesh) if (model.mesh and not remesh) else []
    cases, mesh_cases, result_cases = [], [], []
    if file_cases:
        for case in file_cases:
            segments = bool(case.convections or case.temperatures or case.radiations
                            or case.enclosures)
            if segments:          # THERM's own boundary segments (its Conrad engine)
                problem, mm, keep = problem_from_therm_mesh(model, case)
                bcs = {'temperatures': case.temperatures, 'convections': case.convections,
                       'radiations': case.radiations, 'enclosures': case.enclosures}
            else:                 # conditions from the model (THERM 8.1 with HygroThermFEM)
                problem, mm, keep = problem_from_file_mesh(model, case)
                bcs = None
            domain, solution, edges, est, ufs = _solve_case(model, problem, mm, has_glazing,
                                                            target)
            err = est['global_percent']
            if verbose:
                print('{}: {} nodes, {} elements, error {:.2f} %'.format(
                    case.model_type, int(keep.sum()), len(problem.elements), err))
            mc, rc = _result_dicts(problem, solution, edges, ufs, err, case.nodes,
                                   case.elements, keep, bcs)
            mesh_cases.append(mc)
            result_cases.append(rc)
            cases.append(CaseResult(case.model_type, ufs, err, int(keep.sum()),
                                    len(problem.elements), 1, solution.converged))
        source = 'mesh from file'
    else:
        from .mesher import mesh_model    # geometry only: mesh here, refine like THERM
        level = mesh_parameter if mesh_parameter is not None else opts.mesh_parameter
        max_it = (max_mesh_iterations if max_mesh_iterations is not None
                  else opts.max_mesh_iterations)
        refine, it = None, 0
        while True:
            it += 1
            problem, mm = mesh_model(model, level, refine)
            domain, solution, edges, est, ufs = _solve_case(model, problem, mm, has_glazing,
                                                            target)
            err = est['global_percent']
            if verbose:
                print('mesh pass {}: {} nodes, {} elements, error {:.2f} %'.format(
                    it, len(problem.nodes), len(problem.elements), err))
            if (not opts.run_error_estimator or err <= target or it >= max_it
                    or len(est['refine']) == 0):
                break
            refine = (problem, est['refine'], est['element_error'], target)
        mc, rc = _result_dicts(problem, solution, edges, ufs, err)
        mesh_cases.append(mc)
        result_cases.append(rc)
        cases.append(CaseResult(problem.model_type, ufs, err, len(problem.nodes),
                                len(problem.elements), it, solution.converged))
        source = 'meshed here'
    if write:
        write_results(model.path, mesh_cases, result_cases, out_path)
    return RunResult(out_path, cases, time.perf_counter() - t0, source)


def _apply_options(model, problem):
    opts = model.options
    problem.gravity = GRAVITY.get((opts.gravity or 'down').strip().lower(), (0.0, -1.0, 0.0))
    problem.view_factor_smoothing = opts.view_factor_smoothing
    problem.tolerance = min(opts.convergence_tolerance or 1e-5, 1e-5)
    problem.relaxation = opts.relaxation_parameter or 1.0
    problem.max_iterations = max(opts.max_iterations or 50, 50)
    temps = [t for _, _, h, t, _ in problem.convections if h > 0]
    if temps:
        problem.initial_temperature = 0.5 * (max(temps) + min(temps))
