# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.22)
project(unipar VERSION 4.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(UNIPAR_TESTS "Build unipar correctness tests" ${PROJECT_IS_TOP_LEVEL})
option(UNIPAR_BUILD_BENCHMARKS "Build unipar Foundry benchmark worker" OFF)
option(UNIPAR_NATIVE_ARCH "Tune unipar compiled core for the host CPU microarchitecture" ON)
option(UNIPAR_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on unipar targets" OFF)
set(HIGHWAY_INCLUDE_DIR "" CACHE PATH "Optional pre-discovered Google Highway include directory")

if(UNIPAR_TESTS)
    enable_testing()
endif()

add_subdirectory(cpp)

if(UNIPAR_BUILD_BENCHMARKS)
    add_executable(unipar_bench_worker bench/cpp/worker.cpp)
    set_target_properties(unipar_bench_worker PROPERTIES CXX_EXTENSIONS OFF)
    target_link_libraries(unipar_bench_worker PRIVATE unipar::unipar)
    if(NOT MSVC)
        target_compile_options(unipar_bench_worker PRIVATE -O3 -DNDEBUG)
    endif()
    unipar_apply_warnings(unipar_bench_worker)
    unipar_apply_native_arch(unipar_bench_worker)

    find_program(
        UNIPAR_CARGO_EXECUTABLE
        NAMES cargo
        HINTS "$ENV{CARGO_HOME}/bin" "$ENV{HOME}/.cargo/bin"
    )
    if(UNIPAR_CARGO_EXECUTABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/rust/Cargo.toml")
        set(UNIPAR_RUST_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/rust-bench")
        if(MSVC)
            set(UNIPAR_RUST_BENCH_LIB "${UNIPAR_RUST_TARGET_DIR}/release/unipar_rust_bench.lib")
        else()
            set(UNIPAR_RUST_BENCH_LIB "${UNIPAR_RUST_TARGET_DIR}/release/libunipar_rust_bench.a")
        endif()

        set(UNIPAR_CARGO_RUSTFLAGS "")
        if(UNIPAR_NATIVE_ARCH AND NOT CMAKE_CROSSCOMPILING)
            set(UNIPAR_CARGO_RUSTFLAGS "-C target-cpu=native")
        endif()

        file(GLOB_RECURSE UNIPAR_RUST_SOURCES CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/rust/unipar/src/*.rs"
            "${CMAKE_CURRENT_SOURCE_DIR}/rust/unipar/Cargo.toml"
            "${CMAKE_CURRENT_SOURCE_DIR}/bench/rust/src/*.rs"
            "${CMAKE_CURRENT_SOURCE_DIR}/bench/rust/Cargo.toml"
        )

        add_custom_command(
            OUTPUT "${UNIPAR_RUST_BENCH_LIB}"
            COMMAND "${CMAKE_COMMAND}" -E env
                "PATH=$ENV{HOME}/.cargo/bin:$ENV{PATH}"
                "RUSTFLAGS=${UNIPAR_CARGO_RUSTFLAGS}"
                "${UNIPAR_CARGO_EXECUTABLE}" build --release
                --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/bench/rust/Cargo.toml"
                --target-dir "${UNIPAR_RUST_TARGET_DIR}"
            DEPENDS ${UNIPAR_RUST_SOURCES}
            COMMENT "Building Rust benchmark peers (rust-unipar + rayon-tokio)"
            VERBATIM
        )
        add_custom_target(unipar_rust_bench_build DEPENDS "${UNIPAR_RUST_BENCH_LIB}")
        add_dependencies(unipar_bench_worker unipar_rust_bench_build)
        target_compile_definitions(unipar_bench_worker PRIVATE UNIPAR_HAS_RUST_BENCH=1)
        target_link_libraries(unipar_bench_worker PRIVATE "${UNIPAR_RUST_BENCH_LIB}" ${CMAKE_DL_LIBS})
    endif()

    include(CheckIPOSupported)
    check_ipo_supported(RESULT UNIPAR_HAS_LTO OUTPUT UNIPAR_LTO_ERR)
    if(UNIPAR_HAS_LTO)
        set_property(TARGET unipar_bench_worker PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    endif()
endif()
