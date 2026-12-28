# VenusUns: four-ion Venus Hall-MHD solver.
# Model-independent numerical components are supplied by the shared mhd_common library.

add_library(venus_core STATIC
    physics/VenusChemistry.cpp
    physics/VenusAtmosphereModel.cpp
    driver/VenusSolver.cpp
)
uns_target_defaults(venus_core)
target_include_directories(venus_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(venus_core PUBLIC mhd_common)

add_executable(VenusUns main.cpp)
uns_target_defaults(VenusUns)
target_link_libraries(VenusUns PRIVATE venus_core)
