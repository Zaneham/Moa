# Runs moa and captures stdout, which is where the results go and which
# add_custom_command has no way to redirect on its own.
#
# Arguments arrive separated by | because a -D on the command line eats
# semicolons and a CMake list is semicolons.

if(NOT MOA_EXE OR NOT MOA_OUT)
    message(FATAL_ERROR "MoaRun.cmake needs MOA_EXE and MOA_OUT")
endif()

string(REPLACE "|" ";" _args "${MOA_ARGS}")

if(NOT MOA_WD)
    set(MOA_WD "${CMAKE_CURRENT_BINARY_DIR}")
endif()

execute_process(
    COMMAND "${MOA_EXE}" ${_args}
    WORKING_DIRECTORY "${MOA_WD}"
    OUTPUT_FILE "${MOA_OUT}"
    ERROR_VARIABLE _err
    RESULT_VARIABLE _rc)

# The output file is left behind on failure so the partial log can be read,
# but the build stops here rather than treating a dead run as a result.
if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "moa exited ${_rc} running in ${MOA_WD}\n${_err}")
endif()
