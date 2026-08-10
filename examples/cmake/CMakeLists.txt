# Example of consuming an installed Moa from CMake.
#
#   make install PREFIX=/some/prefix
#   cmake -B build -DCMAKE_PREFIX_PATH=/some/prefix -DMOA_DATA_DIR=/path/to/moa
#   cmake --build build --target godiva
#
# MOA_DATA_DIR is the directory the deck's ENDF paths resolve from. Decks name
# their data as data/n_9228_92-U-235.dat and friends, so point this at a
# directory with a data/ in it. The files are not shipped: get them from NNDC.

cmake_minimum_required(VERSION 3.16)
project(moa-cmake-example NONE)

find_package(Moa 0.1 CONFIG REQUIRED)

message(STATUS "Moa ${Moa_VERSION} at ${Moa_EXECUTABLE}")
message(STATUS "decks in ${Moa_BENCH_DIR}")

set(MOA_DATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}" CACHE PATH
    "Directory the deck's relative ENDF paths resolve from")

# EXCLUDE_FROM_ALL because a criticality run takes minutes and needs data that
# is not part of the install. Ask for it by name when you want it.
moa_add_case(godiva
    INPUT ${Moa_BENCH_DIR}/godiva.inp
    SEED 42
    WORKING_DIRECTORY ${MOA_DATA_DIR}
    EXCLUDE_FROM_ALL)

message(STATUS "godiva log will be ${godiva_OUTPUT}")
