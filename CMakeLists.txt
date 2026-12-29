cmake_minimum_required(VERSION 3.16...3.29)

project(zarrzuela LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Opt-in test controls are strictly OFF for release builds.
option(ZARRZUELA_TESTING "Build test-only controls into zarrzuela-ffi" OFF)
set(ZARRZUELA_RUST_TARGET "" CACHE STRING "Rust target triple for zarrzuela-ffi (empty = derive from DUCKDB_PLATFORM)")
set(ZARRZUELA_CARGO_TARGET_DIR "" CACHE PATH "Cargo target directory (empty = isolated default per build mode)")
set(ZARRZUELA_CARGO_PROFILE "release" CACHE STRING "Cargo profile for zarrzuela-ffi (release or debug)")

if(CMAKE_CURRENT_BINARY_DIR STREQUAL CMAKE_BINARY_DIR)
  # Standalone top-level CMake invocation: configure portable DuckDB build flags
  # and delegate into the pinned DuckDB source tree, which re-enters this file
  # as an out-of-tree extension subdirectory.
  if(UNIX AND NOT APPLE AND NOT DEFINED EXTENSION_STATIC_BUILD)
    set(EXTENSION_STATIC_BUILD ON CACHE BOOL "Build loadable extensions with DuckDB statically linked")
  endif()
  set(NATIVE_ARCH FALSE CACHE BOOL "Disable native CPU tuning for portable builds" FORCE)
  if(NOT DEFINED DUCKDB_OPTIMIZATION_PROFILE OR DUCKDB_OPTIMIZATION_PROFILE STREQUAL "")
    set(DUCKDB_OPTIMIZATION_PROFILE "NONE" CACHE STRING "DuckDB architecture optimization profile")
  endif()
  set(ENABLE_EXTENSION_AUTOLOADING OFF CACHE BOOL "Disable extension autoloading during build")
  set(ENABLE_EXTENSION_AUTOINSTALL OFF CACHE BOOL "Disable extension autoinstall during build")
  set(DUCKDB_EXTENSION_CONFIGS "${CMAKE_CURRENT_SOURCE_DIR}/extension_config.cmake")
  if(NOT DEFINED DUCKDB_SOURCE_DIR OR DUCKDB_SOURCE_DIR STREQUAL "")
    message(FATAL_ERROR "DUCKDB_SOURCE_DIR must point to the staged DuckDB source tree")
  endif()
  add_subdirectory("${DUCKDB_SOURCE_DIR}" duckdb)
else()
  find_package(Threads REQUIRED)
  find_program(ZARRZUELA_CARGO_EXECUTABLE cargo)
  if(NOT ZARRZUELA_CARGO_EXECUTABLE)
    message(FATAL_ERROR "cargo is required to build the zarrzuela-ffi static library")
  endif()

  # Resolve Rust target triple from explicit override or DuckDB platform tag.
  set(_zarrzuela_rust_target "${ZARRZUELA_RUST_TARGET}")
  if(_zarrzuela_rust_target STREQUAL "" AND DEFINED Rust_CARGO_TARGET AND NOT Rust_CARGO_TARGET STREQUAL "")
    set(_zarrzuela_rust_target "${Rust_CARGO_TARGET}")
  endif()
  if(_zarrzuela_rust_target STREQUAL "")
    set(_zarrzuela_platform "${DUCKDB_PLATFORM}")
    if(_zarrzuela_platform STREQUAL "" AND DEFINED DUCKDB_EXPLICIT_PLATFORM)
      set(_zarrzuela_platform "${DUCKDB_EXPLICIT_PLATFORM}")
    endif()
    if(_zarrzuela_platform STREQUAL "linux_arm64")
      set(_zarrzuela_rust_target "aarch64-unknown-linux-gnu")
    elseif(_zarrzuela_platform STREQUAL "linux_amd64")
      set(_zarrzuela_rust_target "x86_64-unknown-linux-gnu")
    elseif(_zarrzuela_platform STREQUAL "osx_arm64")
      set(_zarrzuela_rust_target "aarch64-apple-darwin")
    elseif(_zarrzuela_platform STREQUAL "osx_amd64")
      set(_zarrzuela_rust_target "x86_64-apple-darwin")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
      set(_zarrzuela_rust_target "aarch64-unknown-linux-gnu")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64)$")
      set(_zarrzuela_rust_target "x86_64-unknown-linux-gnu")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
      set(_zarrzuela_rust_target "aarch64-apple-darwin")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64)$")
      set(_zarrzuela_rust_target "x86_64-apple-darwin")
    else()
      message(FATAL_ERROR "Unsupported platform for zarrzuela-ffi: DUCKDB_PLATFORM='${_zarrzuela_platform}', processor='${CMAKE_SYSTEM_PROCESSOR}'")
    endif()
  endif()

  # Keep release and test-controls Cargo target directories completely isolated.
  if(NOT ZARRZUELA_CARGO_TARGET_DIR STREQUAL "")
    set(_zarrzuela_cargo_target_dir "${ZARRZUELA_CARGO_TARGET_DIR}")
  elseif(ZARRZUELA_TESTING)
    set(_zarrzuela_cargo_target_dir "${CMAKE_CURRENT_SOURCE_DIR}/build/cargo-test-controls")
  else()
    set(_zarrzuela_cargo_target_dir "${CMAKE_CURRENT_SOURCE_DIR}/target")
  endif()

  set(_zarrzuela_cargo_args
    build
    --locked
    --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
    -p zarrzuela-ffi
    --target "${_zarrzuela_rust_target}"
    --target-dir "${_zarrzuela_cargo_target_dir}"
  )

  if(ZARRZUELA_CARGO_PROFILE STREQUAL "release")
    list(APPEND _zarrzuela_cargo_args --release)
    set(_zarrzuela_cargo_subdir "release")
  elseif(ZARRZUELA_CARGO_PROFILE STREQUAL "debug")
    set(_zarrzuela_cargo_subdir "debug")
  else()
    message(FATAL_ERROR "Invalid ZARRZUELA_CARGO_PROFILE='${ZARRZUELA_CARGO_PROFILE}'; expected 'release' or 'debug'")
  endif()

  if(ZARRZUELA_TESTING)
    list(APPEND _zarrzuela_cargo_args --features test-controls)
    message(STATUS "zarrzuela: building zarrzuela-ffi WITH test-controls feature (non-release)")
  else()
    message(STATUS "zarrzuela: building zarrzuela-ffi without test-controls (release-clean)")
  endif()

  set(_zarrzuela_ffi_lib
    "${_zarrzuela_cargo_target_dir}/${_zarrzuela_rust_target}/${_zarrzuela_cargo_subdir}/libzarrzuela_ffi.a"
  )

  # Always refuse accidental native CPU tuning via RUSTFLAGS.
  if(DEFINED ENV{RUSTFLAGS} AND "$ENV{RUSTFLAGS}" MATCHES "target-cpu=native")
    message(FATAL_ERROR "RUSTFLAGS must not contain target-cpu=native for portable Zarrzuela builds")
  endif()

  add_custom_target(
    zarrzuela_rust_ffi ALL
    COMMAND ${CMAKE_COMMAND} -E env ${ZARRZUELA_CARGO_EXECUTABLE} ${_zarrzuela_cargo_args}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    BYPRODUCTS "${_zarrzuela_ffi_lib}"
    COMMENT "Building locked Rust staticlib zarrzuela-ffi (${_zarrzuela_rust_target}, ${_zarrzuela_cargo_subdir})"
    VERBATIM
  )

  add_library(zarrzuela_ffi_static STATIC IMPORTED GLOBAL)
  set_target_properties(
    zarrzuela_ffi_static
    PROPERTIES IMPORTED_LOCATION "${_zarrzuela_ffi_lib}"
  )
  add_dependencies(zarrzuela_ffi_static zarrzuela_rust_ffi)

  set(ZARRZUELA_EXTENSION_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/access.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/catalog.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/preview.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/reports.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/scan.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/zarrzuela_extension.cpp"
  )

  # Register and build the DuckDB CPP ABI loadable extension with versioned footer.
  build_loadable_extension(zarrzuela " " ${ZARRZUELA_EXTENSION_SOURCES})

  target_include_directories(
    zarrzuela_loadable_extension
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/include"
  )
  set_target_properties(
    zarrzuela_loadable_extension
    PROPERTIES
      CXX_STANDARD 17
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF
  )

  if(ZARRZUELA_TESTING)
    target_compile_definitions(zarrzuela_loadable_extension PRIVATE ZARRZUELA_TESTING=1)
  endif()

  # Link Rust staticlib and required platform system libraries.
  set(_zarrzuela_sys_libs Threads::Threads)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND _zarrzuela_sys_libs dl m)
  elseif(APPLE)
    list(APPEND _zarrzuela_sys_libs "-framework Security" "-framework CoreFoundation")
  endif()
  target_link_libraries(zarrzuela_loadable_extension zarrzuela_ffi_static ${_zarrzuela_sys_libs})
  add_dependencies(zarrzuela_loadable_extension zarrzuela_rust_ffi)

  # Guard against native tuning flags leaking into the extension target.
  target_compile_options(zarrzuela_loadable_extension PRIVATE -fvisibility-inlines-hidden)
endif()
