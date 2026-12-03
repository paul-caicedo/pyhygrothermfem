"""Read and write THERM 8 ``.thmz`` archives (the XML flavour THERM 8 and Fairyfly write).

A THMZ file is a zip of XML documents. This module reads what a steady-state thermal
run needs from them and writes results back in THERM's own layout:

* ``Model.xml``            polygons (mm), boundaries (mm), cavities, glazing systems, options
* ``Materials.xml``        solids (conductivity, emissivities) and frame cavities
* ``Gases.xml``            pure gases and mixtures for frame cavities
* ``SteadyStateBC.xml``    boundary conditions
* ``Mesh.xml``             the finite-element mesh and the boundary segments (optional)

Coordinates: model geometry is in millimetres; ``Mesh.xml`` is in metres relative to
the drawing origin (``Preferences/Settings/Origin``, which Fairyfly also writes as the
``GlazingOrigin``). In ``Mesh.xml`` element connectivity is 0-based (position
in the node list) while node indices and boundary segments are 1-based; THERM writes it
that way and Fairyfly reads it that way, so this module keeps that convention.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field

import numpy as np

SIGMA = 5.6697e-8  # Stefan-Boltzmann constant as THERM and the engine use it


# --------------------------------------------------------------------------- helpers
def _text(el, path, default=None):
    if el is None:
        return default
    found = el.find(path)
    if found is None or found.text is None:
        return default
    return found.text.strip()


def _float(el, path, default=None):
    value = _text(el, path)
    if value is None or value == '':
        return default
    return float(value)


def _bool(el, path, default=False):
    value = _text(el, path)
    if value is None:
        return default
    return value.strip().lower() in ('true', '1', 'yes')


def _xy(el, path):
    pt = el.find(path)
    return (float(pt.find('x').text), float(pt.find('y').text))


# --------------------------------------------------------------------------- data
@dataclass
class Material:
    name: str
    uuid: str = ''
    kind: str = 'solid'                 # 'solid' or 'cavity'
    conductivity: float = 0.0           # W/m-K (solids)
    emissivity_front: float = 0.9
    emissivity_back: float = 0.9
    cavity_standard: str = 'ISO15099'   # cavities
    gas: str = 'Air'
    emissivity_side1: float = 0.9
    emissivity_side2: float = 0.9


@dataclass
class PureGas:
    name: str
    molecular_weight: float
    specific_heat_ratio: float
    conductivity: tuple
    viscosity: tuple
    specific_heat: tuple


@dataclass
class BoundaryCondition:
    name: str
    uuid: str = ''
    kind: str = 'simplified'            # 'simplified' or 'comprehensive'
    temperature: float = 0.0            # convection air temperature, C
    film_coefficient: float = 0.0       # W/m2-K (simplified: combined film)
    humidity: float = 0.5
    flux: float = 0.0                   # W/m2 into the model
    radiation: str | None = None        # None, 'blackbody' or 'enclosure'
    radiation_temperature: float = 0.0
    radiation_emissivity: float = 1.0   # emissivity of the surroundings
    view_factor: float = 1.0

    @property
    def is_adiabatic(self):
        return (self.film_coefficient == 0 and self.flux == 0 and self.radiation is None)


@dataclass
class Polygon:
    id: int
    uuid: str
    material_name: str | None
    material_uuid: str | None
    type: str
    points: np.ndarray                  # (n, 2) mm
    cavity_uuid: str | None = None
    glazing_system: int | None = None   # glazing system ID for IGU polygons
    glazing_index: int | None = None
    cavity_gas: str | None = None       # frame cavity drawn as a polygon of its own (THERM 8.1)
    ventilated: bool = False


@dataclass
class Boundary:
    id: int
    name: str                           # boundary condition name
    flux_tag: str | None
    start: tuple
    end: tuple                          # mm
    type: str = 'Boundary Condition'
    emissivity: float = 0.9
    use_global_emissivity: bool = True
    enclosure: int | None = None
    neighbors: tuple = ()


@dataclass
class GlazingLayer:
    name: str
    thickness: float                    # mm
    conductivity: float
    emissivity1: float
    emissivity2: float


@dataclass
class GlazingSystem:
    id: int
    index: int
    name: str
    layers: list
    gap_conductivities: list            # effective conductivity of each gap, W/m-K


@dataclass
class MeshCase:
    model_type: str
    nodes: np.ndarray                   # (n, 2) metres, node i+1 at row i
    elements: np.ndarray                # (m, 4) 0-based rows into nodes
    material_ids: np.ndarray            # (m,)
    temperatures: list = field(default_factory=list)   # (node, T)
    convections: list = field(default_factory=list)    # (n1, n2, h, T1, T2)
    radiations: list = field(default_factory=list)     # (n1, n2, eps*sigma, T1, T2)
    enclosures: list = field(default_factory=list)     # (n1, n2, code, eps, T)
    fluxes: list = field(default_factory=list)         # (n1, n2, q1, q2)


@dataclass
class Options:
    mesh_type: str = 'Simmetrix'
    mesh_parameter: int = 20
    run_error_estimator: bool = True
    error_energy_norm: float = 10.0
    max_mesh_iterations: int = 5
    convergence_tolerance: float = 1e-5
    relaxation_parameter: float = 1.0
    max_iterations: int = 50
    view_factor_smoothing: bool = True
    gravity: str = 'Down'
    model_orientation: float = 0.0
    model_purpose: str = ''
    calculation_mode: str = 'Steady-State'
    float_tolerance: float = 0.02       # mm
    radiance_mode: bool = False         # THERM's shading-layer mode: no radiation in cavities
    frame_cavity_model: str = 'ISO15099'
    simulation_engine: str = ''


@dataclass
class ThermModel:
    path: str
    polygons: list
    boundaries: list
    materials: dict
    conditions: dict
    gases: dict
    pure_gases: dict
    glazing_systems: dict
    glazing_origin: tuple
    options: Options
    mesh_origin: tuple                  # mm; Mesh.xml coordinates are relative to it
    mesh: list | None                   # list of MeshCase, or None if not meshed
    notes: str = ''

    def material_for(self, polygon):
        """Material record of a polygon (None for IGU polygons, which carry no material)."""
        if polygon.material_name and polygon.material_name in self.materials:
            return self.materials[polygon.material_name]
        for mat in self.materials.values():
            if polygon.material_uuid and mat.uuid == polygon.material_uuid:
                return mat
        return None


# --------------------------------------------------------------------------- reading
def _read_materials(root):
    materials = {}
    if root is None:
        return materials
    for el in root.findall('Material'):
        name = _text(el, 'Name')
        mat = Material(name=name, uuid=_text(el, 'UUID', ''))
        solid, cavity = el.find('Solid'), el.find('Cavity')
        if solid is not None:
            mat.kind = 'solid'
            mat.conductivity = _float(solid, 'HygroThermal/ThermalConductivityDry', 0.0)
            ir = solid.find('Optical/Integrated/Infrared')
            mat.emissivity_front = _float(ir, 'Emissivity-Front', 0.9)
            mat.emissivity_back = _float(ir, 'Emissivity-Back', mat.emissivity_front)
        elif cavity is not None:
            mat.kind = 'cavity'
            mat.cavity_standard = _text(cavity, 'CavityStandard', 'ISO15099')
            mat.gas = _text(cavity, 'Gas', 'Air')
            mat.emissivity_side1 = _float(cavity, 'EmissivitySide1', 0.9)
            mat.emissivity_side2 = _float(cavity, 'EmissivitySide2', 0.9)
        else:
            mat.kind = 'other'
        materials[name] = mat
    return materials


def _abc(el, path):
    sub = el.find(path)
    return tuple(_float(sub, k, 0.0) for k in ('A', 'B', 'C'))


def _read_gases(root):
    pure, mixtures = {}, {}
    if root is None:
        return pure, mixtures
    for el in root.findall('PureGas'):
        props = el.find('Properties')
        name = _text(el, 'Name')
        pure[name] = PureGas(
            name=name,
            molecular_weight=_float(props, 'MolecularWeight'),
            specific_heat_ratio=_float(props, 'SpecificHeatRatio', 1.4),
            conductivity=_abc(props, 'Conductivity'),
            viscosity=_abc(props, 'Viscosity'),
            specific_heat=_abc(props, 'SpecificHeat'))
    for el in root.findall('Gas'):
        comps = []
        for comp in el.findall('Components/Component'):
            comps.append((_float(comp, 'Fraction', 1.0), _text(comp, 'PureGas')))
        mixtures[_text(el, 'Name')] = comps
    return pure, mixtures


def _read_conditions(root):
    conditions = {}
    if root is None:
        return conditions
    for el in root.findall('BoundaryCondition'):
        bc = BoundaryCondition(name=_text(el, 'Name'), uuid=_text(el, 'UUID', ''))
        simple, comp = el.find('Simplified'), el.find('Comprehensive')
        if simple is not None:
            bc.kind = 'simplified'
            bc.temperature = _float(simple, 'Temperature', 0.0)
            bc.film_coefficient = _float(simple, 'FilmCoefficient', 0.0)
            bc.humidity = _float(simple, 'RelativeHumidity', 0.5)
        elif comp is not None:
            bc.kind = 'comprehensive'
            bc.humidity = _float(comp, 'RelativeHumidity', 0.5)
            bc.temperature = _float(comp, 'Convection/Temperature', 0.0)
            bc.film_coefficient = _float(comp, 'Convection/FilmCoefficient', 0.0)
            bc.flux = _float(comp, 'ConstantFlux/Flux', 0.0)
            rad = comp.find('Radiation')
            if rad is not None:
                bb, enc = rad.find('BlackBodyRadiation'), rad.find('AutomaticEnclosure')
                if bb is not None:
                    bc.radiation = 'blackbody'
                    bc.radiation_temperature = _float(bb, 'Temperature', bc.temperature)
                    bc.radiation_emissivity = _float(bb, 'Emissivity', 1.0)
                    bc.view_factor = _float(bb, 'ViewFactor', 1.0)
                elif enc is not None:
                    bc.radiation = 'enclosure'
                    bc.radiation_temperature = _float(enc, 'Temperature', bc.temperature)
                    bc.radiation_emissivity = _float(enc, 'Emissivity', 1.0)
                elif len(rad):
                    raise NotImplementedError(
                        'Radiation model "{}" of boundary condition "{}" is not supported.'
                        .format(rad[0].tag, bc.name))
        conditions[bc.name] = bc
    return conditions


def _read_model(root):
    polygons, boundaries, glazing = [], [], {}
    for el in root.findall('Polygons/Polygon'):
        pts = np.array([(float(p.find('x').text), float(p.find('y').text))
                        for p in el.findall('Points/Point')], dtype=float)
        gs = el.find('GlazingSystem')
        cav = el.find('Cavity')
        polygons.append(Polygon(
            id=int(_text(el, 'ID', '0')), uuid=_text(el, 'UUID', ''),
            material_name=_text(el, 'MaterialName'), material_uuid=_text(el, 'MaterialUUID'),
            type=_text(el, 'Type', 'Material'), points=pts,
            cavity_uuid=_text(el, 'CavityUUID'),
            glazing_system=int(_text(gs, 'ID')) if gs is not None else None,
            glazing_index=int(_text(gs, 'Index', '0')) if gs is not None else None,
            cavity_gas=_text(cav, 'Gas', 'Air') if cav is not None else None,
            ventilated=_bool(cav, 'Ventilated', False) if cav is not None else False))
    for el in root.findall('Boundaries/Boundary'):
        neighbors = tuple(ch.text for ch in el if ch.tag.startswith('NeighborPolygonUUID'))
        enc = _text(el, 'EnclosureNumber')
        boundaries.append(Boundary(
            id=int(_text(el, 'ID', '0')), name=_text(el, 'Name', ''),
            flux_tag=_text(el, 'FluxTag') or None,
            start=_xy(el, 'StartPoint'), end=_xy(el, 'EndPoint'),
            type=_text(el, 'Type', 'Boundary Condition'),
            emissivity=_float(el, 'ThermalEmissionProperties/Emissivity', 0.9),
            use_global_emissivity=_bool(el, 'ThermalEmissionProperties/UseGlobalEmissivity', True),
            enclosure=int(enc) if enc not in (None, '') else None,
            neighbors=neighbors))
    for el in root.findall('GlazingSystems/GlazingSystem'):
        layers = [GlazingLayer(
            name=_text(ly, 'Name', ''), thickness=_float(ly, 'Thickness', 0.0),
            conductivity=_float(ly, 'Conductivity', 1.0),
            emissivity1=_float(ly, 'Surface1/Emissivity', 0.84),
            emissivity2=_float(ly, 'Surface2/Emissivity', 0.84))
            for ly in el.findall('Layers/Layer')]
        gaps = [_float(g, 'Conductivity', 0.0) for g in el.findall('Gases/Gas')]
        gid = int(_text(el, 'ID', '0'))
        glazing[gid] = GlazingSystem(id=gid, index=int(_text(el, 'Index', '0')),
                                     name=_text(el, 'Name', ''), layers=layers,
                                     gap_conductivities=gaps)
    calc = root.find('Properties/CalculationOptions')
    opts = Options()
    if calc is not None:
        mesh = calc.find('MeshControl')
        opts.mesh_type = _text(mesh, 'MeshType', opts.mesh_type)
        opts.mesh_parameter = int(float(_text(mesh, 'MeshParameter', opts.mesh_parameter)))
        opts.run_error_estimator = _bool(mesh, 'RunErrorEstimator', True)
        opts.error_energy_norm = _float(mesh, 'ErrorEnergyNorm', opts.error_energy_norm)
        opts.max_mesh_iterations = int(float(_text(mesh, 'MaximumIterations',
                                                   opts.max_mesh_iterations)))
        opts.convergence_tolerance = _float(calc, 'EngineParameters/ConvergenceTolerance',
                                            opts.convergence_tolerance)
        opts.relaxation_parameter = _float(calc, 'EngineParameters/RelaxationParameter',
                                           opts.relaxation_parameter)
        opts.max_iterations = int(float(_text(
            calc, 'HeatTransferModelingOptions/MaximumIterations', opts.max_iterations)))
        opts.view_factor_smoothing = _bool(calc, 'HeatTransferModelingOptions/ViewFactorSmoothing',
                                           True)
        opts.calculation_mode = _text(calc, 'CalculationMode', opts.calculation_mode)
        opts.radiance_mode = _bool(calc, 'MiscellaneousProperties/RadianceMode', False)
        opts.frame_cavity_model = _text(calc, 'FrameCavityProperties/ConvectionModel',
                                        opts.frame_cavity_model)
        opts.simulation_engine = _text(calc, 'SimulationEngine', '')
    exposure = root.find('Properties/ModelExposure')
    if exposure is not None:
        opts.gravity = _text(exposure, 'GravityOrientation', opts.gravity)
        opts.model_orientation = _float(exposure, 'ModelOrientation', 0.0)
        opts.model_purpose = _text(exposure, 'Exposure/ModelPurpose', '')
    opts.float_tolerance = _float(root, 'Properties/Miscellaneous/FloatTolerance',
                                  opts.float_tolerance)
    origin = root.find('GlazingOrigin')
    glazing_origin = _xy(root, 'GlazingOrigin') if origin is not None else (0.0, 0.0)
    settings = root.find('Preferences/Settings/Origin')
    mesh_origin = _xy(root, 'Preferences/Settings/Origin') if settings is not None else glazing_origin
    notes = _text(root, 'Properties/General/Notes', '') or ''
    return polygons, boundaries, glazing, opts, glazing_origin, mesh_origin, notes


def _read_mesh(root):
    cases = []
    if root is None:
        return None
    for case in root.findall('Case'):
        node_els = case.findall('Nodes/Node')
        if not node_els:
            continue
        index = np.array([int(n.find('index').text) for n in node_els])
        xy = np.array([(float(n.find('x').text), float(n.find('y').text)) for n in node_els])
        order = np.argsort(index)
        xy = xy[order]
        elements, mat_ids = [], []
        for el in case.findall('Elements/Element'):
            elements.append([int(el.find(k).text) for k in ('node1', 'node2', 'node3', 'node4')])
            mat_ids.append(int(_text(el, 'materialID', '0')))
        mc = MeshCase(model_type=_text(case, 'ModelType', 'U-factor'), nodes=xy,
                      elements=np.array(elements, dtype=np.int64).reshape(-1, 4),
                      material_ids=np.array(mat_ids, dtype=np.int64))
        bcs = case.find('BCSegments')
        if bcs is not None:
            for t in bcs.findall('Temperatures/Temperature'):
                mc.temperatures.append((int(t.find('node').text), float(t.find('temperature').text)))
            for c in bcs.findall('Convections/Convection'):
                mc.convections.append((
                    int(c.find('node1').text), int(c.find('node2').text),
                    float(c.find('filmCoefficient').text),
                    float(c.find('temperature1').text), float(c.find('temperature2').text)))
            for r in bcs.findall('Radiations/Radiation'):
                mc.radiations.append((
                    int(r.find('node1').text), int(r.find('node2').text),
                    float(r.find('filmCoefficient').text),
                    float(r.find('temperature1').text), float(r.find('temperature2').text)))
            for r in bcs.findall('RadiationEnclosures/RadiationEnclosure'):
                mc.enclosures.append((
                    int(r.find('node1').text), int(r.find('node2').text),
                    int(r.find('condCode').text), float(r.find('emissivity').text),
                    float(r.find('temperature').text)))
            for f in bcs.findall('Fluxes/Flux'):
                kids = {ch.tag: ch.text for ch in f}
                mc.fluxes.append((int(kids['node1']), int(kids['node2']),
                                  float(kids.get('flux1', kids.get('flux', 0))),
                                  float(kids.get('flux2', kids.get('flux', 0)))))
        cases.append(mc)
    return cases or None


def read_thmz(path):
    """Read a THERM 8 .thmz file into a :class:`ThermModel`."""
    path = os.path.abspath(path)
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())

        def load(name):
            if name not in names:
                return None
            return ET.fromstring(zf.read(name).decode('utf-8'))

        if 'Model.xml' not in names:
            if 'Model.json' in names:
                raise NotImplementedError(
                    'This .thmz is saved in THERM\'s JSON layout; save it from THERM with the '
                    'XML layout (or re-export it from Fairyfly) to run it here.')
            raise ValueError('{} has no Model.xml; is it a THERM 8 file?'.format(path))
        model_root = load('Model.xml')
        polygons, boundaries, glazing, opts, origin, mesh_origin, notes = _read_model(model_root)
        materials = _read_materials(load('Materials.xml'))
        conditions = _read_conditions(load('SteadyStateBC.xml'))
        pure, mixtures = _read_gases(load('Gases.xml'))
        mesh = _read_mesh(load('Mesh.xml'))
    return ThermModel(path=path, polygons=polygons, boundaries=boundaries,
                      materials=materials, conditions=conditions, gases=mixtures,
                      pure_gases=pure, glazing_systems=glazing, glazing_origin=origin,
                      options=opts, mesh_origin=mesh_origin, mesh=mesh, notes=notes)


# --------------------------------------------------------------------------- results
@dataclass
class ResultCase:
    """One solved case of a .thmz file (written by THERM or by this package)."""
    model_type: str
    nodes: np.ndarray                   # (n, 2) model millimetres
    elements: np.ndarray                # (m, 4) 0-based; a triangle repeats its third node
    temperature: np.ndarray             # (n,) C; nan where the file gives none
    heat_flux: np.ndarray               # (n, 2) W/m2
    error_percent: float | None
    u_factors: dict                     # tag -> {'delta_t', 'heat_flux', 'projections'}

    def u_factor(self, tag, projection='Total Length'):
        """A tag's U-factor (W/m2-K) for one of THERM's length projections."""
        return self.u_factors[tag]['projections'][projection][1]

    def temperature_at(self, points):
        """Temperatures (C) at points in model millimetres, linear within each mesh
        triangle (a quadrilateral is split in two); nan outside the mesh."""
        pts = np.atleast_2d(np.asarray(points, float))
        tris = []
        for a, b, c, d in self.elements.tolist():
            tris.append((a, b, c))
            if d != c:
                tris.append((a, c, d))
        tris = np.array(tris, dtype=np.int64)
        P0, P1, P2 = (self.nodes[tris[:, i]] for i in range(3))
        v1, v2 = P1 - P0, P2 - P0
        det = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        out = np.full(len(pts), np.nan)
        for i, p in enumerate(pts):
            w = p - P0
            with np.errstate(divide='ignore', invalid='ignore'):
                l1 = (w[:, 0] * v2[:, 1] - w[:, 1] * v2[:, 0]) / det
                l2 = (v1[:, 0] * w[:, 1] - v1[:, 1] * w[:, 0]) / det
            inside = np.flatnonzero((l1 >= -1e-9) & (l2 >= -1e-9) & (l1 + l2 <= 1 + 1e-9))
            if len(inside):
                j = inside[0]
                t = self.temperature[tris[j]]
                out[i] = t[0] + l1[j] * (t[1] - t[0]) + l2[j] * (t[2] - t[0])
        return out


def read_results(path):
    """The solved cases of a .thmz file, as a list of :class:`ResultCase` (empty if the
    file holds no results)."""
    model = read_thmz(path)
    if not model.mesh:
        return []
    with zipfile.ZipFile(model.path) as zf:
        names = set(zf.namelist())
        mesh_res = (ET.fromstring(zf.read('SteadyStateMeshResults.xml').decode('utf-8'))
                    if 'SteadyStateMeshResults.xml' in names else None)
        res = (ET.fromstring(zf.read('SteadyStateResults.xml').decode('utf-8'))
               if 'SteadyStateResults.xml' in names else None)
    mesh_cases = mesh_res.findall('Case') if mesh_res is not None else []
    res_cases = res.findall('Case') if res is not None else []
    out = []
    for k, mc in enumerate(model.mesh):
        n = len(mc.nodes)
        temp, flux = np.full(n, np.nan), np.full((n, 2), np.nan)
        if k < len(mesh_cases):
            for node in mesh_cases[k].findall('Nodes/Node'):
                i = int(node.find('Index').text) - 1
                if 0 <= i < n:
                    temp[i] = float(node.find('Temperature').text)
                    flux[i] = (_float(node, 'X-flux', np.nan), _float(node, 'Y-flux', np.nan))
        ufs, err = {}, None
        if k < len(res_cases):
            rc = res_cases[k]
            err = _float(rc, 'SimulationError')
            for uf in rc.findall('U-factors'):
                proj = {}
                for p in uf.findall('Projection'):
                    proj[_text(p, 'Length-type')] = (_float(p, 'Length'), _float(p, 'U-factor'))
                ufs[_text(uf, 'Tag')] = {'delta_t': _float(uf, 'DeltaT'),
                                         'heat_flux': _float(uf, 'HeatFlux'),
                                         'projections': proj}
        nodes_mm = mc.nodes * 1000.0 + np.asarray(model.mesh_origin)
        out.append(ResultCase(mc.model_type, nodes_mm, mc.elements, temp, flux, err, ufs))
    return out


# --------------------------------------------------------------------------- writing
def _fmt(value):
    """Numbers the way THERM writes them: up to 7 significant digits."""
    if value == 0:
        return '0'
    return '{:.7g}'.format(float(value))


def _sub(parent, tag, text=None):
    el = ET.SubElement(parent, tag)
    if text is not None:
        el.text = text
    return el


def _indent(el):
    ET.indent(el, space='\t')
    return el


def mesh_xml(cases):
    """Mesh.xml for solved cases. ``cases`` are dicts with nodes (m), elements (0-based),
    material_ids, and the boundary segments the run used."""
    root = ET.Element('Mesh')
    _sub(root, 'Version', '1')
    for case in cases:
        c = _sub(root, 'Case')
        _sub(c, 'ModelType', case['model_type'])
        nodes = _sub(c, 'Nodes')
        for i, (x, y) in enumerate(case['nodes']):
            n = _sub(nodes, 'Node')
            _sub(n, 'index', str(i + 1))
            _sub(n, 'x', _fmt(x))
            _sub(n, 'y', _fmt(y))
        els = _sub(c, 'Elements')
        for i, (conn, mid) in enumerate(zip(case['elements'], case['material_ids'])):
            e = _sub(els, 'Element')
            _sub(e, 'index', str(i + 1))
            for k, v in zip(('node1', 'node2', 'node3', 'node4'), conn):
                _sub(e, k, str(int(v)))
            _sub(e, 'materialID', str(int(mid)))
        bcs = _sub(c, 'BCSegments')
        if case.get('temperatures'):
            grp = _sub(bcs, 'Temperatures')
            for node, t in case['temperatures']:
                el = _sub(grp, 'Temperature')
                _sub(el, 'node', str(node))
                _sub(el, 'temperature', _fmt(t))
                _sub(el, 'label', '0')
        if case.get('convections'):
            grp = _sub(bcs, 'Convections')
            for i, (n1, n2, h, t1, t2) in enumerate(case['convections']):
                el = _sub(grp, 'Convection')
                _sub(el, 'index', str(i + 1))
                _sub(el, 'node1', str(n1))
                _sub(el, 'node2', str(n2))
                _sub(el, 'filmCoefficient', _fmt(h))
                _sub(el, 'temperature1', _fmt(t1))
                _sub(el, 'temperature2', _fmt(t2))
                _sub(el, 'label', '0')
        if case.get('radiations'):
            grp = _sub(bcs, 'Radiations')
            for i, (n1, n2, coef, t1, t2) in enumerate(case['radiations']):
                el = _sub(grp, 'Radiation')
                _sub(el, 'index', str(i + 1))
                _sub(el, 'node1', str(n1))
                _sub(el, 'node2', str(n2))
                _sub(el, 'filmCoefficient', _fmt(coef))
                _sub(el, 'temperature1', _fmt(t1))
                _sub(el, 'temperature2', _fmt(t2))
        if case.get('enclosures'):
            grp = _sub(bcs, 'RadiationEnclosures')
            for i, (n1, n2, code, eps, t) in enumerate(case['enclosures']):
                el = _sub(grp, 'RadiationEnclosure')
                _sub(el, 'index', str(i + 1))
                _sub(el, 'node1', str(n1))
                _sub(el, 'node2', str(n2))
                _sub(el, 'condCode', str(code))
                _sub(el, 'emissivity', _fmt(eps))
                _sub(el, 'temperature', _fmt(t))
    return _indent(root)


def mesh_results_xml(cases):
    """SteadyStateMeshResults.xml: nodal temperatures and heat fluxes, edge heat rates,
    and the nodes of each U-factor tag."""
    root = ET.Element('MeshResults')
    _sub(root, 'Version', '1')
    for case in cases:
        c = _sub(root, 'Case')
        _sub(c, 'ResultsType', case['model_type'])
        nodes = _sub(c, 'Nodes')
        for i, (t, (fx, fy)) in enumerate(zip(case['temperature'], case['heat_flux'])):
            n = _sub(nodes, 'Node')
            _sub(n, 'Index', str(i + 1))
            _sub(n, 'Temperature', _fmt(t))
            _sub(n, 'X-flux', _fmt(fx))
            _sub(n, 'Y-flux', _fmt(fy))
        edges = _sub(c, 'ElementEdges')
        for i, (kind, length, rate) in enumerate(case['edge_rates']):
            e = _sub(edges, 'Edge')
            _sub(e, 'Type', kind)
            _sub(e, 'Index', str(i + 1))
            _sub(e, 'Area', _fmt(length))
            _sub(e, 'Flux', _fmt(rate / length if length > 0 else 0.0))
            _sub(e, 'HeatRate', _fmt(rate))
    for case in cases:
        if not case.get('tag_nodes'):
            continue
        tnc = _sub(root, 'TagNodesCase')
        _sub(tnc, 'ResultsType', case['model_type'])
        for tag, nodes in case['tag_nodes'].items():
            t = _sub(tnc, 'Tag')
            _sub(t, 'Name', tag)
            ns = _sub(t, 'Nodes')
            for node in nodes:
                _sub(ns, 'Node', str(node))
    return _indent(root)


def results_xml(cases):
    """SteadyStateResults.xml: U-factors of every tag, per projection."""
    root = ET.Element('Results')
    _sub(root, 'Version', '1')
    for case in cases:
        c = _sub(root, 'Case')
        _sub(c, 'ModelType', case['model_type'])
        _sub(c, 'SimulationError', _fmt(case['error_percent']))
        for uf in case['u_factors']:
            u = _sub(c, 'U-factors')
            _sub(u, 'Tag', uf['tag'])
            _sub(u, 'DeltaT', _fmt(uf['delta_t']))
            _sub(u, 'HeatFlux', _fmt(uf['heat_flux']))
            _sub(u, 'DefaultDisplayType', uf.get('default_display', 'Total Length'))
            for name, length, value, angle in uf['projections']:
                p = _sub(u, 'Projection')
                _sub(p, 'Length-type', name)
                if length is not None:
                    _sub(p, 'Length', _fmt(length))
                    _sub(p, 'U-factor', _fmt(value))
                if angle is not None:
                    _sub(p, 'ProjectionAngle', _fmt(angle))
    return _indent(root)


def write_results(path, mesh_cases, result_cases, output=None):
    """Put Mesh.xml, SteadyStateMeshResults.xml and SteadyStateResults.xml into a THMZ.

    Everything else in the archive is copied unchanged. ``output`` defaults to ``path``
    (the file is updated in place, as THERM does).
    """
    output = os.path.abspath(output or path)
    replaced = {
        'Mesh.xml': mesh_xml(mesh_cases),
        'SteadyStateMeshResults.xml': mesh_results_xml(result_cases),
        'SteadyStateResults.xml': results_xml(result_cases),
    }
    fd, tmp = tempfile.mkstemp(suffix='.thmz', dir=os.path.dirname(output))
    os.close(fd)
    try:
        with zipfile.ZipFile(path) as src, \
                zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as dst:
            for item in src.infolist():
                if item.filename in replaced:
                    continue
                dst.writestr(item, src.read(item.filename))
            for name, root in replaced.items():
                dst.writestr(name, ET.tostring(root, encoding='unicode'))
        shutil.move(tmp, output)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return output
