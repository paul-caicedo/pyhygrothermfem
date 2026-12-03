cmake_minimum_required(VERSION 3.20)

# Python bindings for LBNL's HygroThermFEM, the open-source THERM engine.
# The engine is fetched at a release tag; set FETCHCONTENT_SOURCE_DIR_HYGROTHERMFEM
# to a local checkout to build against it instead.
project(pyhygrothermfem LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    # One runtime for the engine, its dependencies and the module.
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
endif()

set(HTFEM_TAG "v_1.0.80" CACHE STRING "HygroThermFEM release tag to build against")

include(FetchContent)
set(BUILD_HTFEM_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    HygroThermFEM
    GIT_REPOSITORY https://github.com/LBNL-ETA/HygroThermFEM.git
    GIT_TAG ${HTFEM_TAG}
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(HygroThermFEM)

# The engine's project() version lives in its own directory scope.
get_directory_property(HTFEM_VERSION DIRECTORY ${hygrothermfem_SOURCE_DIR} DEFINITION PROJECT_VERSION)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_engine MODULE cpp/bindings.cpp)
target_link_libraries(_engine PRIVATE HygroThermFEM)
target_compile_definitions(_engine PRIVATE
    PYHTFEM_ENGINE_VERSION="${HTFEM_VERSION}"
    PYHTFEM_ENGINE_TAG="${HTFEM_TAG}")
if(MSVC)
    target_compile_options(_engine PRIVATE /EHsc /bigobj /utf-8)
endif()
set_property(TARGET _engine PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)

# Only this component goes into the wheel: the dependencies' own install rules (Eigen's
# headers, for one) stay out of it.
install(TARGETS _engine DESTINATION pyhygrothermfem COMPONENT python)
# The licences of the code compiled into the module travel with every binary. The
# dependencies' directories come from the cache entries their project() calls leave.
install(FILES ${hygrothermfem_SOURCE_DIR}/LICENSE
        DESTINATION pyhygrothermfem RENAME LICENSE-HygroThermFEM.txt COMPONENT python)
install(FILES ${KeffCavity_SOURCE_DIR}/LICENSE
        DESTINATION pyhygrothermfem RENAME LICENSE-KeffCavity.txt COMPONENT python)
install(FILES ${Windows-CalcEngine_SOURCE_DIR}/License.txt
        DESTINATION pyhygrothermfem RENAME LICENSE-Windows-CalcEngine.txt COMPONENT python)
install(FILES ${LBNLCPPCommon_SOURCE_DIR}/LICENSE
        DESTINATION pyhygrothermfem RENAME LICENSE-LBNLCPPCommon.txt COMPONENT python)
install(FILES ${Eigen3_SOURCE_DIR}/COPYING.MPL2
        DESTINATION pyhygrothermfem RENAME LICENSE-Eigen-MPL2.txt COMPONENT python)
