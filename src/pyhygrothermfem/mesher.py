"""Mesh THERM model geometry for HygroThermFEM.

THERM meshes with Simmetrix (proprietary) or its own quadtree mesher, and neither comes
with the open-source engine. This module meshes a model's polygons itself, with a
conforming Delaunay triangulation in Ruppert's manner:

1. the polygon edges (and the model's boundary end points) form a planar straight-line
   graph: vertices closer than THERM's tolerance are merged and an edge is split wherever
   another vertex lies on it, so neighbouring polygons share their edges exactly;
2. the edges are cut to the target element size, then split again wherever a point lies
   inside an edge piece's diametral circle (so every piece is an edge of the Delaunay
   triangulation and no triangle crosses a material boundary);
3. triangles that are too large or too thin are refined at their circumcentres.

This module needs scipy (the ``mesh`` extra); nothing else in the package does.

Each triangle takes the material of the polygon its centroid lies in. The mesh's free
edges become the boundary segments, each with the condition of the model boundary it lies
on. Elements are triangles, which the engine takes as quadrilaterals whose third and
fourth nodes coincide.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from scipy.spatial import Delaunay, cKDTree
except ImportError as exc:  # scipy is the optional "mesh" extra
    raise ImportError(
        'Meshing a model here needs scipy, which is not installed. Files that already '
        'hold a mesh run without it; to mesh geometry, install the mesh extra: '
        'pip install "pyhygrothermfem[mesh]"') from exc

from .therm import (MaterialMap, Problem, _assign_tags_and_cavity_walls,
                    apply_model_conditions, mesh_to_model_mm, model_mm_to_mesh,
                    points_in_polygon)

RADIUS_EDGE_LIMIT = 1.3      # circumradius / shortest edge above which a triangle is thin (~22.6 deg)
SIZE_RATIO = 0.7             # a triangle is too large when its circumradius exceeds this x size
GRADING = 0.4                # how fast the element size may grow away from a fine region


# --------------------------------------------------------------------------- size field
class SizeField:
    """Target element size (mm) at any point: a maximum, tightened by the sizes a previous
    pass asked for around its elements (with a smooth grading between them)."""

    def __init__(self, h_max, points=None, sizes=None, h_floor=0.0):
        self.h_max = float(h_max)
        self.h_floor = float(h_floor)
        self.tree = None
        if points is not None and len(points):
            self.points = np.asarray(points, float)
            self.sizes = np.asarray(sizes, float)
            self.tree = cKDTree(self.points)

    def __call__(self, xy):
        xy = np.atleast_2d(np.asarray(xy, float))
        h = np.full(len(xy), self.h_max)
        if self.tree is not None:
            k = min(8, len(self.points))
            dist, idx = self.tree.query(xy, k=k)
            dist, idx = dist.reshape(len(xy), k), idx.reshape(len(xy), k)
            h = np.minimum(h, (self.sizes[idx] + GRADING * dist).min(axis=1))
        return np.maximum(h, self.h_floor)


# --------------------------------------------------------------------------- geometry graph
def _merge(points, tol):
    """Merge points closer than ``tol``: (merged points, index of each input point)."""
    parent = np.arange(len(points))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in cKDTree(points).query_pairs(tol, output_type='ndarray'):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(len(points))])
    uniq, inverse = np.unique(roots, return_inverse=True)
    return points[uniq], inverse


def build_graph(model, tol):
    """Vertices (mm), edges (vertex pairs) and polygon loops of a model."""
    polys = [p for p in model.polygons if len(p.points) >= 3]
    chunks = [np.asarray(p.points, float) for p in polys]
    extra = [np.array([b.start, b.end], float) for b in model.boundaries]
    allpts = np.vstack(chunks + extra)
    V, inverse = _merge(allpts, tol)
    loops, edges, offset = [], set(), 0
    for poly, pts in zip(polys, chunks):
        idx = inverse[offset:offset + len(pts)].tolist()
        offset += len(pts)
        ring = [v for k, v in enumerate(idx) if v != idx[k - 1]]
        if len(set(ring)) < 3:
            continue
        loops.append((poly, ring))
        for k in range(len(ring)):
            a, b = ring[k], ring[(k + 1) % len(ring)]
            edges.add((min(a, b), max(a, b)))
    # split edges where another vertex lies on them (T-junctions, partly shared edges)
    tree = cKDTree(V)
    split = set()
    for a, b in edges:
        pa, pb = V[a], V[b]
        d = pb - pa
        L2 = float(d @ d)
        if L2 == 0:
            continue
        on = []
        for c in tree.query_ball_point(0.5 * (pa + pb), 0.5 * math.sqrt(L2) + tol):
            if c in (a, b):
                continue
            t = float((V[c] - pa) @ d) / L2
            if 0.0 < t < 1.0 and np.hypot(*(pa + t * d - V[c])) <= tol:
                on.append((t, c))
        chain = [a] + [c for _, c in sorted(on)] + [b]
        for u, w in zip(chain[:-1], chain[1:]):
            if u != w:
                split.add((min(u, w), max(u, w)))
    return V, np.array(sorted(split), dtype=np.int64).reshape(-1, 2), loops


class Locator:
    """Which polygon a point lies in (index into the loops, -1 for none)."""

    def __init__(self, V, loops):
        self.rings = [V[ring] for _, ring in loops]
        self.boxes = np.array([[r[:, 0].min(), r[:, 1].min(), r[:, 0].max(), r[:, 1].max()]
                               for r in self.rings])

    def __call__(self, xy):
        xy = np.atleast_2d(xy)
        owner = np.full(len(xy), -1, dtype=np.int64)
        for i, (ring, box) in enumerate(zip(self.rings, self.boxes)):
            sel = np.flatnonzero((owner < 0) & (xy[:, 0] >= box[0]) & (xy[:, 0] <= box[2])
                                 & (xy[:, 1] >= box[1]) & (xy[:, 1] <= box[3]))
            if len(sel):
                owner[sel[points_in_polygon(xy[sel], ring)]] = i
        return owner


# --------------------------------------------------------------------------- triangulation
def _circumcircles(P, tris):
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    bx, by = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    cx, cy = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
    d = 2.0 * (bx * cy - by * cx)
    d = np.where(np.abs(d) < 1e-300, 1e-300, d)
    b2, c2 = bx * bx + by * by, cx * cx + cy * cy
    ux = (cy * b2 - by * c2) / d
    uy = (bx * c2 - cx * b2) / d
    centre = a + np.column_stack([ux, uy])
    radius = np.hypot(ux, uy)
    edges = np.column_stack([np.hypot(bx, by), np.hypot(cx, cy),
                             np.hypot(c[:, 0] - b[:, 0], c[:, 1] - b[:, 1])])
    return centre, radius, edges.min(axis=1)


def triangulate(V, edges, locate, size, h_min, max_points=400000, max_rounds=400):
    """Conforming Delaunay triangulation of the graph, refined to ``size``.

    Returns (points (mm), triangles (CCW, rows into points), polygon index per triangle).
    """
    pts = [p for p in V]
    n_input = len(V)
    subs = []
    # cut every edge to the size wanted at its middle
    for a, b in edges:
        pa, pb = V[a], V[b]
        L = float(np.hypot(*(pb - pa)))
        n = max(1, int(math.ceil(L / float(size(0.5 * (pa + pb))[0]) - 1e-9)))
        chain = [a]
        for k in range(1, n):
            pts.append(pa + (pb - pa) * k / n)
            chain.append(len(pts) - 1)
        chain.append(b)
        subs.extend(zip(chain[:-1], chain[1:]))
    P = np.array(pts)
    S = np.array(subs, dtype=np.int64).reshape(-1, 2)
    tris, owner = None, None
    for _ in range(max_rounds):
        # 1. split encroached edge pieces until every piece is a Delaunay (Gabriel) edge
        tree = cKDTree(P)
        mid = 0.5 * (P[S[:, 0]] + P[S[:, 1]])
        half = 0.5 * np.hypot(*(P[S[:, 1]] - P[S[:, 0]]).T)
        # a piece's own end points sit on its diametral circle, just outside this radius
        inside = tree.query_ball_point(mid, half * (1.0 - 1e-9), return_length=True)
        enc = (np.asarray(inside) > 0) & (half > 1e-7)
        if enc.any():
            P, S = _split(P, S, np.flatnonzero(enc), n_input)
            continue
        # 2. triangles inside the polygons
        tri = Delaunay(P, qhull_options='Qbb Qc Qz Q12')
        simp = tri.simplices
        # a piece on a circle through other points (cocircular input) may still be missing
        # from the triangulation: split it too, so no triangle crosses a polygon edge
        have = np.sort(np.vstack([simp[:, [0, 1]], simp[:, [1, 2]], simp[:, [2, 0]]]), axis=1)
        have = set(map(tuple, have.tolist()))
        missing = [i for i, (u, w) in enumerate(np.sort(S, axis=1).tolist())
                   if (u, w) not in have]
        if missing:
            P, S = _split(P, S, np.array(missing), n_input)
            continue
        cent = P[simp].mean(axis=1)
        owner = locate(cent)
        keep = owner >= 0
        simp, owner = simp[keep], owner[keep]
        centre, radius, shortest = _circumcircles(P, simp)
        bad = (radius > SIZE_RATIO * size(centre)) | \
              ((radius > RADIUS_EDGE_LIMIT * shortest) & (shortest > 2.0 * h_min))
        tris = simp
        if not bad.any() or len(P) > max_points:
            break
        # 3. refine bad triangles at their circumcentres; a centre that would encroach an
        #    edge piece splits that piece instead
        order = np.argsort(-radius[bad])
        cand = centre[bad][order]
        splittable = half > h_min
        hits = cKDTree(cand).query_ball_point(mid[splittable], half[splittable])
        blocked = np.zeros(len(cand), dtype=bool)
        to_split = set()
        for seg, hl in zip(np.flatnonzero(splittable), hits):
            if hl:
                to_split.add(int(seg))
                blocked[hl] = True
        accept = cand[~blocked]
        new = np.empty((0, 2))
        if len(accept):
            accept = accept[locate(accept) >= 0]
            if len(accept):
                # keep the candidates apart: greedily, largest triangles first
                spacing = 0.5 * size(accept)
                close = cKDTree(accept).query_ball_point(accept, spacing)
                taken = np.zeros(len(accept), dtype=bool)
                blocked = np.zeros(len(accept), dtype=bool)
                for i, nb in enumerate(close):
                    if not blocked[i]:
                        taken[i] = True
                        blocked[nb] = True
                new = accept[taken]
        if to_split:
            P, S = _split(P, S, np.array(sorted(to_split)), n_input)
        if len(new):
            P = np.vstack([P, new])
        if not to_split and not len(new):
            break
    if tris is None:
        raise RuntimeError('The model could not be triangulated.')
    # orient counter-clockwise
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    cw = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) < 0
    tris = tris.copy()
    tris[cw] = tris[cw][:, [0, 2, 1]]
    return P, tris, owner


def _split(P, S, which, n_input):
    """Split edge pieces. A piece with one end on an input vertex is split at a power-of-two
    distance (mm) from that vertex, so pieces of edges meeting there at a small angle are
    cut at the same radii and stop encroaching each other (Ruppert's concentric shells)."""
    a, b = S[which, 0], S[which, 1]
    pa, pb = P[a], P[b]
    L = np.hypot(*(pb - pa).T)
    t = np.full(len(which), 0.5)
    shell = 2.0 ** np.round(np.log2(np.maximum(0.5 * L, 1e-12))) / np.maximum(L, 1e-300)
    from_a = (a < n_input) & (b >= n_input)
    from_b = (b < n_input) & (a >= n_input)
    t[from_a] = shell[from_a]
    t[from_b] = 1.0 - shell[from_b]
    mids = pa + t[:, None] * (pb - pa)
    first = len(P)
    P = np.vstack([P, mids])
    new_ids = np.arange(first, first + len(which))
    keep = np.ones(len(S), dtype=bool)
    keep[which] = False
    S = np.vstack([S[keep], np.column_stack([a, new_ids]), np.column_stack([new_ids, b])])
    return P, S


# --------------------------------------------------------------------------- the problem
def _model_size(V):
    return float(max(np.ptp(V[:, 0]), np.ptp(V[:, 1]), 1e-6))


def initial_size(model, V, level):
    """Largest element (mm) for THERM's mesh parameter: the model's larger dimension split
    ``level`` times (Simmetrix) or ``2**level`` times (quadtree)."""
    D = _model_size(V)
    level = max(int(level or 1), 1)
    if 'quad' in (model.options.mesh_type or '').lower():
        return D / 2 ** min(level, 10)
    return D / max(level, 4)


def refinement_field(model, previous, refine, element_error, target_percent, h_max, h_floor):
    """Sizes the next pass asks for: elements above the target shrink in proportion to
    their error (linear elements: error ~ size), the others keep their size."""
    P = mesh_to_model_mm(model, previous.nodes)
    el = previous.elements - 1
    tri = el[:, :3]
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                        - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    h = np.sqrt(4.0 * area / math.sqrt(3.0))       # side of the equilateral of that area
    goal = target_percent / 100.0
    factor = np.ones(len(el))
    idx = np.asarray(refine, dtype=np.int64)
    err = np.asarray(element_error, float)
    if len(idx):
        factor[idx] = np.clip(goal / np.maximum(err[idx], 1e-12), 0.25, 0.6)
    return SizeField(h_max, (a + b + c) / 3.0, h * factor, h_floor)


def mesh_model(model, level, refine=None):
    """Mesh a model and attach its boundary conditions.

    Args:
        model: a :class:`~pyhygrothermfem.thmz.ThermModel`.
        level: THERM's mesh parameter.
        refine: None for the first pass, else (previous Problem, element indices to refine,
            element relative errors, target percent) from the error estimator.

    Returns:
        (Problem, MaterialMap)
    """
    tol = max(model.options.float_tolerance or 0.0, 0.05)
    V, edges, loops = build_graph(model, tol)
    if not loops:
        raise ValueError('The model has no polygons to mesh.')
    h_max = initial_size(model, V, level)
    h_min = max(tol * 0.25, 1e-3)
    # The estimator flags the elements at re-entrant corners on every pass (the flux there
    # is singular); below this size refining them only costs time.
    h_floor = max(4.0 * h_min, 1e-4 * _model_size(V))
    if refine is None:
        size = SizeField(h_max, h_floor=h_floor)
    else:
        prev, idx, err, target = refine
        size = refinement_field(model, prev, idx, err, target, h_max, h_floor)
    locate = Locator(V, loops)
    P, tris, owner = triangulate(V, edges, locate, size, h_min)
    # drop points no triangle uses (in voids or outside), renumber 1-based
    used = np.unique(tris)
    index = np.zeros(len(P), dtype=np.int64)
    index[used] = np.arange(1, len(used) + 1)
    P = P[used]
    tris = index[tris]
    # materials
    mm = MaterialMap(model)
    poly_names = [mm.for_polygon(poly) for poly, _ in loops]
    names = [poly_names[o] for o in owner]
    ids, mat_ids = {}, []
    for n in names:
        mat_ids.append(ids.setdefault(n, len(ids) + 1))
    elements = np.column_stack([tris, tris[:, 2]])
    problem = Problem(model_type='U-factor', nodes=model_mm_to_mesh(model, P),
                      elements=elements, element_material=names,
                      material_ids=np.array(mat_ids, dtype=np.int64),
                      solids=mm.solids, gases={k: None for k in mm.gases})
    apply_model_conditions(model, problem, P, [t.tolist() for t in tris],
                           [loops[o][0] for o in owner], mm, tol)
    _assign_tags_and_cavity_walls(model, problem, mm)
    return problem, mm
