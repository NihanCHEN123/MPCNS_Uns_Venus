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

if(UNS_BUILD_TESTS)
  add_executable(test_venus tests/test_venus.cpp)
  uns_target_defaults(test_venus)
  target_include_directories(test_venus PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  target_link_libraries(test_venus PRIVATE venus_core uns_refine uns_partition uns_generate)

  foreach(n 1 4)
    add_test(NAME test_venus_np${n}
      COMMAND "${MPIEXEC_EXECUTABLE}"
        --allow-run-as-root
        --oversubscribe
        "${MPIEXEC_NUMPROC_FLAG}" "${n}"
        $<TARGET_FILE:test_venus>)
  endforeach()
endif()
