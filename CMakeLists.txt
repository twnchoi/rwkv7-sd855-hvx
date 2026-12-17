# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.14.3)

project(rwkv7_hvx C CXX ASM)
if(CMAKE_SYSTEM_NAME STREQUAL "QURT")
    add_compile_options(-mhvx -mhvx-length=128B -O3)
endif()

enable_language(ASM)
cmake_policy(SET CMP0115 OLD)

if(NOT HEXAGON_SDK_ROOT AND DEFINED ENV{HEXAGON_SDK_ROOT})
    set(HEXAGON_SDK_ROOT "$ENV{HEXAGON_SDK_ROOT}")
endif()
if(HEXAGON_SDK_ROOT)
    include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)
elseif(HEXAGON_CMAKE_ROOT)
    include(${HEXAGON_CMAKE_ROOT}/hexagon_fun.cmake)
else()
    message(FATAL_ERROR "HEXAGON_SDK_ROOT is not set. Source $HEXAGON_SDK_ROOT/setup_sdk_env.source before building.")
endif()

set(common_incs
    ${CMAKE_CURRENT_SOURCE_DIR}/src/
    ${CMAKE_CURRENT_BINARY_DIR}/
    ${HEXAGON_SDK_ROOT}/incs/
    ${HEXAGON_SDK_ROOT}/incs/stddef/
)

if(${OS_TYPE} MATCHES "HLOS")
    # HLOS FastRPC dynamic stub library (librwkv7_hvx.so)
    add_library(rwkv7_hvx SHARED ${CMAKE_CURRENT_BINARY_DIR}/rwkv7_hvx_stub)

    # ARM64 RWKV-7 CLI executable (rwkv7_cli)
    add_executable(rwkv7_cli_device
        ${CMAKE_CURRENT_SOURCE_DIR}/src/rwkv7_cli
    )

    if(NOT ${CMAKE_SYSTEM_NAME} MATCHES "Windows")
        set_target_properties(rwkv7_cli_device PROPERTIES OUTPUT_NAME "rwkv7_cli")
    endif()

    target_compile_definitions(rwkv7_cli_device PUBLIC VERIFY_PRINT_ERROR)
    link_options(rwkv7_cli_device)
    include_directories(${common_incs})

    build_idl(inc/rwkv7_hvx.idl rwkv7_hvx)
    choose_dsprpc(${DSP_TYPE} dsprpc)

    link_custom_library(rwkv7_hvx ${dsprpc})
    link_custom_library(rwkv7_cli_device ${dsprpc})
    add_dependencies(rwkv7_cli_device rwkv7_hvx)
    target_link_libraries(rwkv7_cli_device rwkv7_hvx)

    copy_binaries(rwkv7_cli_device rwkv7_hvx)
else()
    # Hexagon v66 CDSP dynamic skeleton library (librwkv7_hvx_skel.so)
    set(srcs
        ${CMAKE_CURRENT_BINARY_DIR}/rwkv7_hvx_skel
        ${CMAKE_CURRENT_SOURCE_DIR}/src/rwkv7_hvx_imp
    )

    add_library(rwkv7_hvx_skel_OBJS OBJECT ${srcs})
    add_library(rwkv7_hvx_skel SHARED $<TARGET_OBJECTS:rwkv7_hvx_skel_OBJS>)

    include_directories(${common_incs})
    build_idl("inc/rwkv7_hvx.idl" rwkv7_hvx_skel_OBJS)

    copy_binaries(rwkv7_hvx_skel)
endif()
