cmake_minimum_required(VERSION 3.16)
project(tokenizers_cmake_example C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Point TOKENIZERS_ROOT to `bindings/c` and TOKENIZERS_LIB_DIR to target/release (or target/debug).
set(TOKENIZERS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "Path to bindings/c")
set(TOKENIZERS_LIB_DIR "${TOKENIZERS_ROOT}/target/release" CACHE PATH "Directory containing libtokenizers")

find_library(TOKENIZERS_LIB
    NAMES tokenizers
    PATHS "${TOKENIZERS_LIB_DIR}"
    NO_DEFAULT_PATH
    REQUIRED
)

add_executable(tokenizers_cmake_example main.c)
target_include_directories(tokenizers_cmake_example PRIVATE "${TOKENIZERS_ROOT}/include")
target_link_libraries(tokenizers_cmake_example PRIVATE "${TOKENIZERS_LIB}")

if(UNIX)
    set_target_properties(tokenizers_cmake_example PROPERTIES
        BUILD_RPATH "${TOKENIZERS_LIB_DIR}"
    )
endif()
