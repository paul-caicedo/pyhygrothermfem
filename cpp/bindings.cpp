// Python bindings for LBNL's HygroThermFEM (the open-source THERM engine).
//
// The binding stays close to the engine: a MultiDomain is built from nodes, elements,
// materials and boundary conditions, then solved. Node indices are 1-based, as in the
// engine and in THERM's Mesh.xml. Everything THERM-specific (THMZ files, meshing,
// U-factors) lives in the Python package on top of this module.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "DomainErrorEstimate.hxx"
#include "HygroThermFEM2D.hxx"
#include "WCEGases.hpp"

namespace py = pybind11;
namespace ht = HygroThermFEM;

namespace
{
    using Points = std::vector<std::pair<double, double>>;

    py::array_t<double> toArray(const std::vector<double> & values)
    {
        return py::array_t<double>(static_cast<py::ssize_t>(values.size()), values.data());
    }

    py::array_t<double> toArray(const std::vector<ht::NodeFlux> & flux)
    {
        py::array_t<double> result({static_cast<py::ssize_t>(flux.size()), py::ssize_t{2}});
        auto r = result.mutable_unchecked<2>();
        for(py::ssize_t i = 0; i < static_cast<py::ssize_t>(flux.size()); ++i)
        {
            r(i, 0) = flux[i].x;
            r(i, 1) = flux[i].y;
        }
        return result;
    }

    py::array_t<double> toArray(const std::vector<std::vector<double>> & rows)
    {
        const auto n = static_cast<py::ssize_t>(rows.size());
        const auto m = n == 0 ? py::ssize_t{0} : static_cast<py::ssize_t>(rows.front().size());
        py::array_t<double> result({n, m});
        auto r = result.mutable_unchecked<2>();
        for(py::ssize_t i = 0; i < n; ++i)
            for(py::ssize_t j = 0; j < m; ++j)
                r(i, j) = rows[i][j];
        return result;
    }

    std::vector<FenestrationCommon::point> toCurve(const Points & points)
    {
        std::vector<FenestrationCommon::point> curve;
        curve.reserve(points.size());
        for(const auto & [x, y] : points)
            curve.emplace_back(x, y);
        return curve;
    }

    //! The engine's MultiDomain plus the bookkeeping the binding needs: the engine stores
    //! node i at position i - 1, so nodes must arrive in index order, and an element may
    //! only reference nodes that exist.
    struct Domain
    {
        Domain(bool thermal, bool moisture) :
            model(ht::MultiDomainParams{.performThermal = thermal, .performMoisture = moisture})
        {
            // Without a moisture field the humidity stays at its start value, so the terms
            // that move heat with water are not physics but sources: with the engine's
            // defaults the vapour flux through a frame cavity (diffusion resistance 1) carries
            // latent heat that leaves through no boundary, and the heat balance of a
            // solid | air | solid strip misses by ~3 % (HygroThermFEM v_1.0.80). THERM's
            // thermal runs exclude them all, so a thermal-only model does too.
            if(!moisture)
            {
                ht::PhysicsOptions options;
                options.excludeHeatOfEvaporation = true;
                options.excludeVaporDiffusionConduction = true;
                options.excludeCapillaryConduction = true;
                options.excludeWaterLiquidTransportation = true;
                model.setPhysicsOptions(options);
            }
        }

        void checkNode(std::size_t index) const
        {
            if(index < 1 || index > nodeCount)
                throw py::index_error("node index " + std::to_string(index) + " is outside 1.."
                                      + std::to_string(nodeCount));
        }

        void checkSegment(std::size_t n1, std::size_t n2) const
        {
            checkNode(n1);
            checkNode(n2);
            if(n1 == n2)
                throw py::value_error("a boundary segment needs two different nodes");
        }

        ht::MultiDomain model;
        std::size_t nodeCount{0};
        std::size_t elementCount{0};
        bool solved{false};
    };

    ht::IDomain & fieldDomain(Domain & d, const std::string & field)
    {
        if(field == "thermal" || field == "temperature")
            return d.model.thermal();
        if(field == "moisture" || field == "humidity")
            return d.model.moisture();
        throw py::value_error("field must be 'thermal' or 'moisture'");
    }

    ht::Variable fieldVariable(const std::string & field)
    {
        if(field == "thermal" || field == "temperature")
            return ht::Variable::temperature;
        if(field == "moisture" || field == "humidity")
            return ht::Variable::humidity;
        throw py::value_error("field must be 'thermal' or 'moisture'");
    }

    py::dict missingProperties(const ht::MaterialsErrorCheckVector & check)
    {
        py::dict result;
        for(std::size_t i = 0; i < check.size(); ++i)
        {
            const auto missing = check[i];
            if(missing.isMissingAnyProperty())
                result[py::str(missing.materialName)] = missing.missingPropertyNames();
        }
        return result;
    }
}   // namespace

PYBIND11_MODULE(_engine, m)
{
    m.doc() = "Low-level bindings for LBNL HygroThermFEM, the open-source THERM engine.";
    m.attr("engine_version") = PYHTFEM_ENGINE_VERSION;
    m.attr("engine_tag") = PYHTFEM_ENGINE_TAG;
    m.attr("STEFAN_BOLTZMANN") = Constants::STEFANBOLTZMANN;

    // ------------------------------------------------------------------ enums
    py::enum_<ht::CavityStandard>(m, "CavityStandard")
      .value("ISO15099", ht::CavityStandard::ISO15099)
      .value("CEN", ht::CavityStandard::CEN);

    py::enum_<ht::EnclosureSurfaceTemperature>(m, "EnclosureSurfaceTemperature")
      .value("SegmentIsothermal", ht::EnclosureSurfaceTemperature::SegmentIsothermal)
      .value("LocalTemperature", ht::EnclosureSurfaceTemperature::LocalTemperature);

    py::enum_<ht::EnclosureSurfaceKind>(m, "EnclosureSurfaceKind")
      .value("Meshed", ht::EnclosureSurfaceKind::Meshed)
      .value("FixedTemperature", ht::EnclosureSurfaceKind::FixedTemperature);

    py::enum_<ht::WindDirection>(m, "WindDirection")
      .value("Windward", ht::WindDirection::Windward)
      .value("Leeward", ht::WindDirection::Leeward);

    py::enum_<ht::Variable>(m, "Variable")
      .value("temperature", ht::Variable::temperature)
      .value("humidity", ht::Variable::humidity)
      .value("pressure", ht::Variable::pressure)
      .value("liquid_percent", ht::Variable::liquidPercent)
      .value("water", ht::Variable::water)
      .value("liquid", ht::Variable::liquid)
      .value("vapor", ht::Variable::vapor)
      .value("ice", ht::Variable::ice);

    py::enum_<Gases::GasDef>(m, "GasDef")
      .value("Air", Gases::GasDef::Air)
      .value("Argon", Gases::GasDef::Argon)
      .value("Krypton", Gases::GasDef::Krypton)
      .value("Xenon", Gases::GasDef::Xenon);

    // ------------------------------------------------------------------ gases
    py::class_<Gases::CGasData>(m, "GasData", "Pure gas with THERM/WINDOW A+B*T+C*T^2 coefficients.")
      .def(py::init([](const std::string & name,
                       double molecularWeight,
                       double specificHeatRatio,
                       std::tuple<double, double, double> cp,
                       std::tuple<double, double, double> conductivity,
                       std::tuple<double, double, double> viscosity) {
               auto coeff = [](const std::tuple<double, double, double> & c) {
                   return Gases::CIntCoeff(std::get<0>(c), std::get<1>(c), std::get<2>(c));
               };
               return Gases::CGasData(
                 name, molecularWeight, specificHeatRatio, coeff(cp), coeff(conductivity), coeff(viscosity));
           }),
           py::arg("name"),
           py::arg("molecular_weight"),
           py::arg("specific_heat_ratio"),
           py::arg("specific_heat"),
           py::arg("conductivity"),
           py::arg("viscosity"))
      .def_static("standard", &Gases::getGasData, py::arg("gas"))
      .def_property_readonly("name", &Gases::CGasData::name)
      .def_property_readonly("molecular_weight", &Gases::CGasData::getMolecularWeight)
      .def("__repr__", [](const Gases::CGasData & g) { return "<GasData " + g.name() + ">"; });

    py::class_<Gases::CGas>(m, "Gas", "Gas or gas mixture filling a frame cavity (default: air).")
      .def(py::init<>())
      .def(py::init([](const std::vector<std::pair<double, Gases::CGasData>> & components) {
               Gases::CGas gas{std::vector<Gases::CGasItem>{}};
               for(const auto & [fraction, data] : components)
                   gas.addGasItem(fraction, data);
               return gas;
           }),
           py::arg("components"),
           "Mixture from (fraction, GasData) pairs; fractions add up to 1.")
      .def_property_readonly("total_fraction", &Gases::CGas::totalPercent);

    // ------------------------------------------------------------------ settings
    py::class_<ht::SolverSettings>(m, "SolverSettings")
      .def(py::init([]() { return ht::SolverSettings::fromGlobals(); }))
      .def_readwrite("relaxation_parameter", &ht::SolverSettings::relaxationParameter)
      .def_readwrite("error_tolerance", &ht::SolverSettings::errorTolerance)
      .def_readwrite("max_iterations", &ht::SolverSettings::maxNumberOfIterations)
      .def_readwrite("max_divisions", &ht::SolverSettings::maxDivisions)
      .def_readwrite("subtimesteps", &ht::SolverSettings::numberOfSubtimesteps)
      .def("__repr__", [](const ht::SolverSettings & s) {
          return "<SolverSettings relaxation=" + std::to_string(s.relaxationParameter)
                 + " tolerance=" + std::to_string(s.errorTolerance)
                 + " max_iterations=" + std::to_string(s.maxNumberOfIterations) + ">";
      });

    py::class_<ht::PhysicsOptions>(m, "PhysicsOptions")
      .def(py::init<>())
      .def_readwrite("exclude_water_liquid_transportation",
                     &ht::PhysicsOptions::excludeWaterLiquidTransportation)
      .def_readwrite("exclude_heat_of_evaporation", &ht::PhysicsOptions::excludeHeatOfEvaporation)
      .def_readwrite("exclude_capillary_conduction", &ht::PhysicsOptions::excludeCapillaryConduction)
      .def_readwrite("exclude_vapor_diffusion_conduction",
                     &ht::PhysicsOptions::excludeVaporDiffusionConduction)
      .def_readwrite("conductivity_moisture_and_temperature_dependent",
                     &ht::PhysicsOptions::thermalConductivityMoistureAndTemperatureDependent)
      .def_readwrite("exclude_latent_heat_of_fusion", &ht::PhysicsOptions::excludeLatentHeatOfFusion);

    // ------------------------------------------------------------------ results
    py::class_<ht::Solution>(m, "Solution", "Nodal results; array position i is node i + 1.")
      .def_property_readonly("temperature", [](const ht::Solution & s) { return toArray(s.temperature); })
      .def_property_readonly("humidity", [](const ht::Solution & s) { return toArray(s.humidity); })
      .def_property_readonly("water_content", [](const ht::Solution & s) { return toArray(s.waterContent); })
      .def_property_readonly("liquid_water_content",
                             [](const ht::Solution & s) { return toArray(s.liquidWaterContent); })
      .def_property_readonly("vapor_content", [](const ht::Solution & s) { return toArray(s.vaporContent); })
      .def_property_readonly("ice_content", [](const ht::Solution & s) { return toArray(s.iceContent); })
      .def_property_readonly("heat_flux", [](const ht::Solution & s) { return toArray(s.heatFlux); })
      .def_property_readonly("water_flux", [](const ht::Solution & s) { return toArray(s.waterFlux); })
      .def_readonly("time_step", &ht::Solution::dTime)
      .def_readonly("temperature_error", &ht::Solution::temperatureError)
      .def_readonly("humidity_error", &ht::Solution::humidityError)
      .def_readonly("converged", &ht::Solution::converged)
      .def_readonly("steady_passes", &ht::Solution::steadyPasses);

    py::class_<ht::GasCavityState>(m, "GasCavityState")
      .def_readonly("gas_name", &ht::GasCavityState::gasName)
      .def_property_readonly("heat_flow",
                             [](const ht::GasCavityState & s) {
                                 switch(s.heatFlow)
                                 {
                                     case KeffCavity::ScreenFlow::Left: return std::string("Left");
                                     case KeffCavity::ScreenFlow::Right: return std::string("Right");
                                     case KeffCavity::ScreenFlow::Up: return std::string("Up");
                                     default: return std::string("Down");
                                 }
                             })
      .def_property_readonly("side1",
                             [](const ht::GasCavityState & s) {
                                 return std::make_pair(s.side1.temperature, s.side1.emissivity);
                             })
      .def_property_readonly("side2",
                             [](const ht::GasCavityState & s) {
                                 return std::make_pair(s.side2.temperature, s.side2.emissivity);
                             })
      .def_readonly("conductivity", &ht::GasCavityState::conductivity)
      .def_readonly("nusselt", &ht::GasCavityState::nusselt);

    py::class_<ht::EnclosureRadiationSegment>(m, "EnclosureRadiationSegment")
      .def(py::init([](std::size_t node1, std::size_t node2, double emissivity, std::size_t enclosure) {
               ht::EnclosureRadiationSegment s;
               s.node1 = node1;
               s.node2 = node2;
               s.emissivity = emissivity;
               s.enclosureId = enclosure;
               return s;
           }),
           py::arg("node1"),
           py::arg("node2"),
           py::arg("emissivity"),
           py::arg("enclosure"))
      .def_static(
        "fixed",
        [](double startX, double startY, double endX, double endY, double temperature, double emissivity,
           std::size_t enclosure) {
            ht::EnclosureRadiationSegment s;
            s.kind = ht::EnclosureSurfaceKind::FixedTemperature;
            s.startX = startX;
            s.startY = startY;
            s.endX = endX;
            s.endY = endY;
            s.fixedTemperature = temperature;
            s.emissivity = emissivity;
            s.enclosureId = enclosure;
            return s;
        },
        py::arg("start_x"),
        py::arg("start_y"),
        py::arg("end_x"),
        py::arg("end_y"),
        py::arg("temperature"),
        py::arg("emissivity"),
        py::arg("enclosure"),
        "An emitter that is not on the mesh, held at a fixed temperature.")
      .def_readwrite("node1", &ht::EnclosureRadiationSegment::node1)
      .def_readwrite("node2", &ht::EnclosureRadiationSegment::node2)
      .def_readwrite("emissivity", &ht::EnclosureRadiationSegment::emissivity)
      .def_readwrite("enclosure", &ht::EnclosureRadiationSegment::enclosureId);

    // ------------------------------------------------------------------ the model
    py::class_<Domain>(m, "MultiDomain", "A 2D finite-element model: nodes, elements, materials, boundary conditions.")
      .def(py::init<bool, bool>(), py::arg("thermal") = true, py::arg("moisture") = false)
      .def_property_readonly("node_count", [](const Domain & d) { return d.nodeCount; })
      .def_property_readonly("element_count", [](const Domain & d) { return d.elementCount; })

      // --- configuration (physics options must come before the first element)
      .def(
        "set_physics_options",
        [](Domain & d, const ht::PhysicsOptions & options) {
            if(d.elementCount > 0)
                throw std::logic_error("physics options must be set before the first element");
            d.model.setPhysicsOptions(options);
        },
        py::arg("options"))
      .def(
        "set_solver_settings",
        [](Domain & d, const ht::SolverSettings & s) { d.model.setSolverSettings(s); },
        py::arg("settings"))
      .def(
        "set_gravity",
        [](Domain & d, double x, double y, double z) {
            d.model.setGravityVector(FenestrationCommon::GravityVector(x, y, z));
        },
        py::arg("x"),
        py::arg("y"),
        py::arg("z") = 0.0,
        "Unit vector of gravity in model coordinates; the default is (0, -1, 0).")

      // --- materials
      .def(
        "add_solid_material",
        // Built through the name-only constructor and the setters, so a property that is
        // not given stays absent. The engine's SolidMaterialParams path marks every property
        // present, and an empty sorption table then crashes a thermal-only run (HygroThermFEM
        // v_1.0.80: Node2D::calcWaterContent interpolates the empty table).
        [](Domain & d,
           const std::string & name,
           double conductivity,
           std::optional<double> emissivity,
           std::optional<double> density,
           std::optional<double> heatCapacity,
           std::optional<double> porosity,
           std::optional<double> diffusionResistanceFactor,
           const Points & sorptionCurve,
           const Points & liquidTransportCurve,
           const Points & conductivityMoistureDependent,
           double moistureMeasurementTemperature,
           const Points & conductivityTemperatureDependent,
           double temperatureMeasurementHumidity,
           const Points & diffusionResistanceMoistureDependent) {
            if(d.elementCount > 0)
                throw std::logic_error("add materials before the first element");
            auto & m = d.model.materials().createSolidMaterial(name);
            m.setThermalConductivity(conductivity);
            if(emissivity)
                m.setEmissivity(*emissivity);
            if(density)
                m.setDensity(*density);
            if(heatCapacity)
                m.setHeatCapacity(*heatCapacity);
            if(porosity)
                m.setPorosity(*porosity);
            if(diffusionResistanceFactor)
                m.setDiffusionResistanceFactor(*diffusionResistanceFactor);
            if(!sorptionCurve.empty())
                m.setSorptionCurve(toCurve(sorptionCurve));
            if(!liquidTransportCurve.empty())
                m.setLiquidTransportationCurve(toCurve(liquidTransportCurve));
            if(!conductivityMoistureDependent.empty() || !conductivityTemperatureDependent.empty())
                m.setThermalConductivityMoistureAndTemperatureDependent(
                  toCurve(conductivityMoistureDependent),
                  moistureMeasurementTemperature,
                  toCurve(conductivityTemperatureDependent),
                  temperatureMeasurementHumidity);
            if(!diffusionResistanceMoistureDependent.empty())
                m.setDiffusionResistanceFactorMoistureDependent(toCurve(diffusionResistanceMoistureDependent));
        },
        py::arg("name"),
        py::arg("conductivity"),
        py::arg("emissivity") = py::none(),
        py::arg("density") = py::none(),
        py::arg("heat_capacity") = py::none(),
        py::arg("porosity") = py::none(),
        py::arg("diffusion_resistance_factor") = py::none(),
        py::arg("sorption_curve") = Points{},
        py::arg("liquid_transport_curve") = Points{},
        py::arg("conductivity_moisture_dependent") = Points{},
        py::arg("moisture_measurement_temperature") = 0.0,
        py::arg("conductivity_temperature_dependent") = Points{},
        py::arg("temperature_measurement_humidity") = 0.0,
        py::arg("diffusion_resistance_moisture_dependent") = Points{},
        "Solid material: conductivity W/m-K, density kg/m3, heat capacity J/kg-K. "
        "Leave out what the run does not need; a thermal steady state needs only conductivity "
        "(and emissivity where the surface radiates).")
      .def(
        "add_gas_material",
        [](Domain & d, const std::string & name, ht::CavityStandard standard, const Gases::CGas & gas) {
            d.model.materials().createGas(name, standard, gas);
        },
        py::arg("name"),
        py::arg("standard") = ht::CavityStandard::ISO15099,
        py::arg("gas") = Gases::CGas(),
        "Frame-cavity gas. Elements of this material form a cavity whose equivalent "
        "conductivity the engine works out (ISO 15099 or CEN) as it solves.")
      .def_property_readonly("material_names",
                             [](const Domain & d) { return d.model.materials().getMaterials(); })
      .def(
        "missing_material_properties",
        [](const Domain & d, bool transient) {
            return missingProperties(d.model.checkForMaterialsValidity(
              transient ? ht::SimulationType::Transient : ht::SimulationType::SteadyState));
        },
        py::arg("transient") = false,
        "Materials that lack a property the simulation needs: {name: [property, ...]}.")

      // --- geometry
      .def(
        "add_nodes",
        [](Domain & d,
           py::array_t<double, py::array::c_style | py::array::forcecast> xy,
           double temperature,
           double humidity,
           double pressure,
           double liquidPercent) {
            if(xy.ndim() != 2 || xy.shape(1) != 2)
                throw py::value_error("xy must have shape (n, 2)");
            const auto r = xy.unchecked<2>();
            const auto first = d.nodeCount + 1;
            for(py::ssize_t i = 0; i < r.shape(0); ++i)
            {
                d.model.nodes().createNode({.index = d.nodeCount + 1,
                                            .x = r(i, 0),
                                            .y = r(i, 1),
                                            .state = {.temperature = temperature,
                                                      .humidity = humidity,
                                                      .pressure = pressure,
                                                      .liquidPercent = liquidPercent}});
                ++d.nodeCount;
            }
            return first;
        },
        py::arg("xy"),
        py::arg("temperature") = 20.0,
        py::arg("humidity") = 0.5,
        py::arg("pressure") = 101325.0,
        py::arg("liquid_percent") = 1.0,
        "Append nodes (coordinates in metres) with a uniform initial state; returns the "
        "1-based index of the first one.")
      .def(
        "add_elements",
        [](Domain & d,
           py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> connectivity,
           const std::vector<std::string> & materials) {
            if(connectivity.ndim() != 2 || connectivity.shape(1) != 4)
                throw py::value_error("connectivity must have shape (n, 4); a triangle repeats its 3rd node");
            const auto r = connectivity.unchecked<2>();
            const auto n = static_cast<std::size_t>(r.shape(0));
            if(materials.size() != n && materials.size() != 1)
                throw py::value_error("give one material per element, or one for all");
            for(std::size_t i = 0; i < n; ++i)
            {
                ht::ElementParams p;
                const std::size_t nodes[4] = {static_cast<std::size_t>(r(i, 0)),
                                              static_cast<std::size_t>(r(i, 1)),
                                              static_cast<std::size_t>(r(i, 2)),
                                              static_cast<std::size_t>(r(i, 3))};
                for(auto node : nodes)
                    d.checkNode(node);
                p.node1 = nodes[0];
                p.node2 = nodes[1];
                p.node3 = nodes[2];
                p.node4 = nodes[3];
                p.material = materials.size() == 1 ? materials[0] : materials[i];
                d.model.createElement(p);
                ++d.elementCount;
            }
        },
        py::arg("connectivity"),
        py::arg("materials"),
        "Append quadrilateral elements (1-based node indices, counter-clockwise).")

      // --- boundary conditions: one call per boundary segment (node1 -> node2)
      .def(
        "add_bc_convection",
        [](Domain & d, std::size_t n1, std::size_t n2, double airTemperature, double filmCoefficient,
           double airHumidity) {
            d.checkSegment(n1, n2);
            d.model.createBC_FixedHc(n1, n2, ht::FixedBCHCCoefficients(airTemperature, filmCoefficient, airHumidity));
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("temperature"),
        py::arg("film_coefficient"),
        py::arg("humidity") = 0.5)
      .def(
        "add_bc_convection_series",
        [](Domain & d, std::size_t n1, std::size_t n2, const std::vector<std::tuple<double, double, double>> & steps) {
            d.checkSegment(n1, n2);
            std::vector<ht::FixedBCHCCoefficients> coeffs;
            for(const auto & [t, h, rh] : steps)
                coeffs.emplace_back(t, h, rh);
            d.model.createBC_FixedHc(n1, n2, coeffs);
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("steps"),
        "Transient film condition: one (temperature, film_coefficient, humidity) per time step.")
      .def(
        "add_bc_temperature",
        [](Domain & d, std::size_t n1, std::size_t n2, double t1, std::optional<double> t2) {
            d.checkSegment(n1, n2);
            d.model.createBC_FixedTemperature(n1, n2, t1, t2.value_or(t1));
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("temperature1"),
        py::arg("temperature2") = py::none())
      .def(
        "add_bc_temperature_series",
        [](Domain & d, std::size_t n1, std::size_t n2, std::vector<double> temperatures) {
            d.checkSegment(n1, n2);
            d.model.createBC_FixedTemperature(n1, n2, std::move(temperatures));
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("temperatures"))
      .def(
        "add_bc_temperature_humidity",
        [](Domain & d, std::size_t n1, std::size_t n2, double temperature, double humidity) {
            d.checkSegment(n1, n2);
            d.model.createBC_FixedTemperatureAndHumidity(n1, n2, ht::TemperatureAndHumidity(temperature, humidity));
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("temperature"),
        py::arg("humidity"))
      .def(
        "add_bc_heat_flux",
        [](Domain & d, std::size_t n1, std::size_t n2, double flux) {
            d.checkSegment(n1, n2);
            d.model.createBC_FixedHeatFlux(n1, n2, flux);
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("flux"),
        "Heat flux in W/m2 into the domain.")
      .def(
        "add_bc_heat_flux_series",
        [](Domain & d, std::size_t n1, std::size_t n2, std::vector<double> flux) {
            d.checkSegment(n1, n2);
            d.model.createBC_FixedHeatFlux(n1, n2, std::move(flux));
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("flux"))
      .def(
        "add_bc_blackbody_radiation",
        [](Domain & d, std::size_t n1, std::size_t n2, double emissivity, double temperature) {
            d.checkSegment(n1, n2);
            d.model.createBC_BlackBodyRadiation(n1, n2, emissivity, temperature);
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("emissivity"),
        py::arg("temperature"),
        "Grey surface radiating to black surroundings at a temperature (C).")
      .def(
        "add_bc_linearized_radiation",
        [](Domain & d, std::size_t n1, std::size_t n2, double coefficient, double temperature) {
            d.checkSegment(n1, n2);
            d.model.createBC_LinearizedRadiation(
              n1, n2, ht::LinearizedRadiationBCCoefficients(coefficient, temperature));
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("coefficient"),
        py::arg("temperature"))
      .def(
        "add_bc_tarp",
        [](Domain & d, std::size_t n1, std::size_t n2, double t, double rh, double tilt) {
            d.checkSegment(n1, n2);
            d.model.createBC_TARPHc(n1, n2, ht::TARPCoefficients(t, rh), tilt);
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("temperature"),
        py::arg("humidity"),
        py::arg("tilt") = 90.0)
      .def(
        "add_bc_ashrae_inside",
        [](Domain & d, std::size_t n1, std::size_t n2, double t, double rh, double height, double tilt,
           double pressure) {
            d.checkSegment(n1, n2);
            d.model.createBC_ASHRAEInsideHc(n1, n2, ht::ASHRAEInsideCoefficients(t, rh, pressure), height, tilt);
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("temperature"),
        py::arg("humidity"),
        py::arg("height"),
        py::arg("tilt") = 90.0,
        py::arg("pressure") = 101325.0)
      .def(
        "add_bc_ashrae_outside",
        [](Domain & d, std::size_t n1, std::size_t n2, double t, double rh, double wind) {
            d.checkSegment(n1, n2);
            d.model.createBC_ASHRAEOutsideHc(n1, n2, ht::ASHRAEOutsideCoefficients(t, rh, wind));
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("temperature"),
        py::arg("humidity"),
        py::arg("wind_speed"))
      .def(
        "add_bc_yazdanian_klems",
        [](Domain & d, std::size_t n1, std::size_t n2, double t, double rh, double wind, ht::WindDirection dir) {
            d.checkSegment(n1, n2);
            d.model.createBC_YazdanianKlemsHc(n1, n2, ht::YazdanianKlemsCoefficients(t, rh, wind, dir));
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("temperature"),
        py::arg("humidity"),
        py::arg("wind_speed"),
        py::arg("wind_direction") = ht::WindDirection::Leeward)
      .def(
        "add_bc_kimura",
        [](Domain & d, std::size_t n1, std::size_t n2, double t, double rh, double wind, ht::WindDirection dir) {
            d.checkSegment(n1, n2);
            d.model.createBC_KimuraHc(n1, n2, ht::KimuraCoefficients(t, rh, wind, dir));
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("temperature"),
        py::arg("humidity"),
        py::arg("wind_speed"),
        py::arg("wind_direction") = ht::WindDirection::Leeward)
      .def(
        "add_enclosure_radiation",
        [](Domain & d,
           const std::vector<ht::EnclosureRadiationSegment> & segments,
           const std::map<std::size_t, double> & openTemperatures,
           bool smoothViewFactors,
           ht::EnclosureSurfaceTemperature surfaceTemperature) {
            for(const auto & s : segments)
                if(s.kind == ht::EnclosureSurfaceKind::Meshed)
                    d.checkSegment(s.node1, s.node2);
            d.model.createEnclosureRadiation(segments, openTemperatures, smoothViewFactors, surfaceTemperature);
        },
        py::arg("segments"),
        py::arg("open_temperatures") = std::map<std::size_t, double>{},
        py::arg("smooth_view_factors") = true,
        py::arg("surface_temperature") = ht::EnclosureSurfaceTemperature::SegmentIsothermal,
        "Grey-body radiation exchange between segments of each enclosure. An enclosure id in "
        "open_temperatures is open to surroundings at that temperature (C).")
      .def(
        "set_cavity_surface_emissivity",
        [](Domain & d, std::size_t n1, std::size_t n2, double emissivity) {
            d.checkSegment(n1, n2);
            d.model.setCavitySurfaceEmissivity(n1, n2, emissivity);
        },
        py::arg("node1"),
        py::arg("node2"),
        py::arg("emissivity"),
        "Override the emissivity of one frame-cavity wall segment (default: the solid's).")

      // --- solving
      .def(
        "steady_state",
        [](Domain & d) {
            ht::Solution s = [&] {
                py::gil_scoped_release release;
                return d.model.steadyState();
            }();
            d.solved = true;
            return s;
        },
        "Solve the steady state.")
      .def(
        "transient",
        [](Domain & d, const std::vector<double> & temperature, const std::vector<double> & humidity,
           double timeStep, std::size_t stepIndex) {
            ht::Solution s = [&] {
                py::gil_scoped_release release;
                return d.model.transient(temperature, humidity, timeStep, stepIndex);
            }();
            d.solved = true;
            return s;
        },
        py::arg("temperature"),
        py::arg("humidity"),
        py::arg("time_step"),
        py::arg("step_index") = 0,
        "Advance one time step (seconds) from the given nodal fields.")
      .def(
        "transient_run",
        [](Domain & d, double timeStep, std::size_t steps) {
            ht::TransientResults r = [&] {
                py::gil_scoped_release release;
                return d.model.transientMultiStep(timeStep, steps);
            }();
            d.solved = true;
            py::dict out;
            out["temperature"] = toArray(r.temperature.values);
            out["temperature_error"] = toArray(r.temperature.errors);
            out["humidity"] = toArray(r.moisture.values);
            out["humidity_error"] = toArray(r.moisture.errors);
            return out;
        },
        py::arg("time_step"),
        py::arg("steps"),
        "Run several time steps from the current node state; arrays are (step, node).")
      .def("current_state", [](Domain & d) { return d.model.currentStateSolution(); })
      .def(
        "node_property",
        [](const Domain & d, ht::Variable v) { return toArray(d.model.property(v)); },
        py::arg("variable"))

      // --- post-processing
      .def(
        "boundary_heat_rates",
        [](Domain & d, const std::string & field) {
            const auto rates = fieldDomain(d, field).boundaryHeatRates(fieldVariable(field));
            py::array_t<std::int64_t> n1(static_cast<py::ssize_t>(rates.size()));
            py::array_t<std::int64_t> n2(static_cast<py::ssize_t>(rates.size()));
            py::array_t<double> q(static_cast<py::ssize_t>(rates.size()));
            auto a = n1.mutable_unchecked<1>();
            auto b = n2.mutable_unchecked<1>();
            auto c = q.mutable_unchecked<1>();
            for(py::ssize_t i = 0; i < static_cast<py::ssize_t>(rates.size()); ++i)
            {
                a(i) = static_cast<std::int64_t>(rates[i].node1);
                b(i) = static_cast<std::int64_t>(rates[i].node2);
                c(i) = rates[i].heatRate;
            }
            return py::make_tuple(n1, n2, q);
        },
        py::arg("field") = "thermal",
        "Heat (W per metre of depth) each boundary segment exchanges, positive when it leaves "
        "the model: (node1, node2, rate) arrays.")
      .def(
        "estimate_error",
        [](Domain & d, double targetPercent, const std::string & field) {
            if(!d.solved)
                throw std::logic_error("solve the model before estimating its error");
            const auto est = ht::errorest::estimateError(fieldDomain(d, field), targetPercent);
            py::dict out;
            out["global_percent"] = est.result.globalErrorPercent;
            out["element_error"] = toArray(est.result.elementRelativeError);
            out["refine"] = est.result.elementsToRefine;
            return out;
        },
        py::arg("target_percent") = 10.0,
        py::arg("field") = "thermal",
        "Zienkiewicz-Zhu energy-norm error of the solution (THERM's error estimator).")
      .def("gas_cavity_states", [](const Domain & d) { return d.model.gasCavityStates(); });
}
