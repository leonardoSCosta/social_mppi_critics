cmake_minimum_required(VERSION 3.8)
project(social_mppi_critics)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

add_definitions(-DXTENSOR_ENABLE_XSIMD)
add_definitions(-DXTENSOR_USE_XSIMD)

set(XTENSOR_USE_TBB 0)
set(XTENSOR_USE_OPENMP 0)
set(XTENSOR_USE_XSIMD 1)

find_package(ament_cmake REQUIRED)
find_package(xtensor REQUIRED)
find_package(xsimd REQUIRED)

set(dependencies_pkgs
  rclcpp
  rclcpp_lifecycle
  nav2_mppi_controller
  nav2_core
  nav2_costmap_2d
  nav2_util
  pluginlib
  people_msgs
  geometry_msgs
  visualization_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
)

foreach(pkg IN LISTS dependencies_pkgs)
  find_package(${pkg} REQUIRED)
endforeach()

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-mno-avx512f" COMPILER_SUPPORTS_AVX512)
check_cxx_compiler_flag("-msse4.2" COMPILER_SUPPORTS_SSE4)
check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)
check_cxx_compiler_flag("-mfma" COMPILER_SUPPORTS_FMA)

if(COMPILER_SUPPORTS_AVX512)
  add_compile_options(-mno-avx512f)
endif()
if(COMPILER_SUPPORTS_SSE4)
  add_compile_options(-msse4.2)
endif()
if(COMPILER_SUPPORTS_AVX2)
  add_compile_options(-mavx2)
endif()
if(COMPILER_SUPPORTS_FMA)
  add_compile_options(-mfma)
endif()

add_compile_options(-O3 -finline-limit=10000000 -ffp-contract=fast -ffast-math -mtune=generic)

include_directories(include)

add_library(social_people_critic SHARED
  src/social_people_critic.cpp
)

target_compile_options(social_people_critic PUBLIC -fconcepts)
target_include_directories(social_people_critic PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${xsimd_INCLUDE_DIRS}
)
target_link_libraries(social_people_critic
  xtensor
  xtensor::optimize
  xtensor::use_xsimd
)
ament_target_dependencies(social_people_critic ${dependencies_pkgs})

install(TARGETS social_people_critic
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(DIRECTORY include/
  DESTINATION include/
)

install(DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_social_people_critic test/test_social_people_critic.cpp)
  target_compile_options(test_social_people_critic PRIVATE -fconcepts)
  target_include_directories(test_social_people_critic PRIVATE ${xsimd_INCLUDE_DIRS})
  target_link_libraries(test_social_people_critic
    social_people_critic
    xtensor
    xtensor::optimize
    xtensor::use_xsimd
  )
  ament_target_dependencies(test_social_people_critic ${dependencies_pkgs})
endif()

ament_export_include_directories(include)
ament_export_libraries(social_people_critic)
ament_export_dependencies(${dependencies_pkgs} xtensor)
pluginlib_export_plugin_description_file(nav2_mppi_controller critics.xml)

ament_package()

