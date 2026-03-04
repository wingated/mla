# embed_ptx.cmake - Compile .cu files to PTX and embed as C string constants
#
# Usage:
#   embed_ptx(
#     OUTPUT_TARGET <target_name>
#     PTX_SOURCES <file1.cu> <file2.cu> ...
#     INCLUDE_DIRS <dir1> <dir2> ...
#   )
#
# Creates a static library target with embedded PTX strings.
# For each input "foo.cu", generates a symbol: extern "C" const char foo_ptx[];

function(embed_ptx)
    cmake_parse_arguments(EMBED "" "OUTPUT_TARGET" "PTX_SOURCES;INCLUDE_DIRS" ${ARGN})

    # Ensure output directory exists
    set(PTX_DIR "${CMAKE_CURRENT_BINARY_DIR}/ptx")
    file(MAKE_DIRECTORY ${PTX_DIR})

    set(ALL_GENERATED_FILES "")

    # Collect all header files from include dirs so PTX recompiles when headers change
    set(HEADER_DEPS "")
    foreach(DIR ${EMBED_INCLUDE_DIRS})
        file(GLOB_RECURSE DIR_HEADERS "${DIR}/*.h" "${DIR}/*.cuh")
        list(APPEND HEADER_DEPS ${DIR_HEADERS})
    endforeach()

    foreach(CU_FILE ${EMBED_PTX_SOURCES})
        get_filename_component(CU_NAME ${CU_FILE} NAME_WE)
        set(PTX_FILE "${PTX_DIR}/${CU_NAME}.ptx")
        set(C_FILE "${PTX_DIR}/${CU_NAME}_ptx.c")

        # Build include dir flags
        set(INCLUDE_FLAGS "")
        foreach(DIR ${EMBED_INCLUDE_DIRS})
            list(APPEND INCLUDE_FLAGS "-I${DIR}")
        endforeach()

        # Compile .cu -> .ptx
        add_custom_command(
            OUTPUT ${PTX_FILE}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${PTX_DIR}
            COMMAND ${CMAKE_CUDA_COMPILER}
                -ptx
                -O3
                --std=c++17
                --use_fast_math
                -lineinfo
                --machine=64
                ${INCLUDE_FLAGS}
                -I${OptiX_INCLUDE_DIR}
                -I${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
                ${CU_FILE}
                -o ${PTX_FILE}
            DEPENDS ${CU_FILE} ${HEADER_DEPS}
            COMMENT "Compiling PTX: ${CU_NAME}.cu"
            VERBATIM
        )

        # Convert .ptx -> .c with embedded string using bin2c
        add_custom_command(
            OUTPUT ${C_FILE}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${PTX_DIR}
            COMMAND ${BIN2C} -c -p 0 -n ${CU_NAME}_ptx ${PTX_FILE} > ${C_FILE}
            DEPENDS ${PTX_FILE}
            COMMENT "Embedding PTX: ${CU_NAME}"
        )

        list(APPEND ALL_GENERATED_FILES ${C_FILE})
    endforeach()

    # Create static library from all generated C files
    add_library(${EMBED_OUTPUT_TARGET} STATIC ${ALL_GENERATED_FILES})
    target_include_directories(${EMBED_OUTPUT_TARGET} PUBLIC ${PTX_DIR})
endfunction()
