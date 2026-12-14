"""Write small THERM 8 .thmz files for the tests: polygons of solid materials and boundaries
with simplified (combined film) conditions, in THERM's XML layout and without a mesh, so
the package meshes them itself."""
import xml.etree.ElementTree as ET
import zipfile


def _sub(parent, tag, text=None):
    el = ET.SubElement(parent, tag)
    if text is not None:
        el.text = str(text)
    return el


def _point(parent, tag, x, y):
    p = _sub(parent, tag)
    _sub(p, 'x', repr(float(x)))
    _sub(p, 'y', repr(float(y)))
    return p


def _xml(root):
    ET.indent(root, space='\t')
    return ET.tostring(root, encoding='unicode')


def write_thmz(path, materials, polygons, conditions, boundaries, mesh_parameter=20,
               max_error=10.0, max_iterations=5):
    """Write a geometry-only .thmz.

    Args:
        path: the file to write.
        materials: {name: conductivity W/m-K}.
        polygons: [(material name, [(x, y), ...] in mm)].
        conditions: {name: (temperature C, film coefficient W/m2-K)}; 0 W/m2-K is adiabatic.
        boundaries: [(condition name, (x1, y1), (x2, y2), U-factor tag or None)], in mm.
        mesh_parameter, max_error, max_iterations: THERM's mesh control (its defaults).
    """
    model = ET.Element('ThermModel')
    _sub(model, 'Version', 1)
    settings = _sub(_sub(model, 'Preferences'), 'Settings')
    _point(settings, 'Origin', 0, 0)
    calc = _sub(_sub(model, 'Properties'), 'CalculationOptions')
    mesh = _sub(calc, 'MeshControl')
    _sub(mesh, 'MeshParameter', mesh_parameter)
    _sub(mesh, 'RunErrorEstimator', 'true')
    _sub(mesh, 'ErrorEnergyNorm', max_error)
    _sub(mesh, 'MaximumIterations', max_iterations)
    polys = _sub(model, 'Polygons')
    for i, (material, points) in enumerate(polygons, 1):
        p = _sub(polys, 'Polygon')
        _sub(p, 'ID', i)
        _sub(p, 'MaterialName', material)
        _sub(p, 'Type', 'Material')
        pts = _sub(p, 'Points')
        for x, y in points:
            _point(pts, 'Point', x, y)
    bounds = _sub(model, 'Boundaries')
    for i, (condition, start, end, tag) in enumerate(boundaries, len(polygons) + 1):
        b = _sub(bounds, 'Boundary')
        _sub(b, 'ID', i)
        _sub(b, 'Name', condition)
        _sub(b, 'FluxTag', tag or '')
        _point(b, 'StartPoint', *start)
        _point(b, 'EndPoint', *end)
        _sub(b, 'Type', 'Boundary Condition')

    mats = ET.Element('Materials')
    _sub(mats, 'Version', 1)
    for name, k in materials.items():
        m = _sub(mats, 'Material')
        _sub(m, 'Name', name)
        solid = _sub(m, 'Solid')
        _sub(_sub(solid, 'HygroThermal'), 'ThermalConductivityDry', repr(float(k)))
        ir = _sub(_sub(_sub(solid, 'Optical'), 'Integrated'), 'Infrared')
        _sub(ir, 'Emissivity-Front', 0.9)
        _sub(ir, 'Emissivity-Back', 0.9)

    bcs = ET.Element('BoundaryConditions')
    _sub(bcs, 'Version', 1)
    for name, (temperature, film) in conditions.items():
        bc = _sub(bcs, 'BoundaryCondition')
        _sub(bc, 'Name', name)
        simple = _sub(bc, 'Simplified')
        _sub(simple, 'Temperature', repr(float(temperature)))
        _sub(simple, 'FilmCoefficient', repr(float(film)))
        _sub(simple, 'RelativeHumidity', 0.5)

    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('Model.xml', _xml(model))
        z.writestr('Materials.xml', _xml(mats))
        z.writestr('SteadyStateBC.xml', _xml(bcs))
    return path
