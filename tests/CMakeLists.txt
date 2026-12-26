#
# Copyright 2025 Tim Hanel
# SPDX-License-Identifier: MPL-2.0
#

add_executable(alpakaTune_budget_benchmark ${PROJECT_SOURCE_DIR}/docs/examples/benefit_budget/main.cpp)
target_link_libraries(alpakaTune_budget_benchmark PRIVATE alpakaTune::alpakaTune)
alpaka_finalize(alpakaTune_budget_benchmark)

add_executable(alpakaTune_budget_tests benefit_budget.cpp)
target_link_libraries(alpakaTune_budget_tests PRIVATE alpakaTune::alpakaTune Catch2::Catch2WithMain)
alpaka_finalize(alpakaTune_budget_tests)
add_test(NAME alpakaTune_budget_tests COMMAND alpakaTune_budget_tests)

add_executable(alpakaTune_policy_tests policies.cpp)
target_link_libraries(alpakaTune_policy_tests PRIVATE alpakaTune::alpakaTune Catch2::Catch2WithMain)
alpaka_finalize(alpakaTune_policy_tests)
add_test(NAME alpakaTune_policy_tests COMMAND alpakaTune_policy_tests "~[policy-process]")
set_tests_properties(alpakaTune_policy_tests PROPERTIES TIMEOUT 120)
if(alpakaTune_ENABLE_PERSISTENCE)
    foreach(_phase IN ITEMS stage replay)
        add_test(NAME alpakaTune_policy_process_${_phase} COMMAND alpakaTune_policy_tests "[policy-process]")
        set_tests_properties(
            alpakaTune_policy_process_${_phase}
            PROPERTIES
                ENVIRONMENT "ALPAKA_TUNE_POLICY_PROCESS=${_phase}"
                WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        )
    endforeach()
    set_tests_properties(alpakaTune_policy_process_stage PROPERTIES FIXTURES_SETUP alpakaTune_policy_history)
    set_tests_properties(alpakaTune_policy_process_replay PROPERTIES FIXTURES_REQUIRED alpakaTune_policy_history)
endif()

add_executable(alpakaTune_tuner_tests tuner.cpp)
target_link_libraries(alpakaTune_tuner_tests PRIVATE alpakaTune::alpakaTune)
alpaka_finalize(alpakaTune_tuner_tests)
add_test(NAME alpakaTune_tuner_tests COMMAND alpakaTune_tuner_tests)

add_executable(alpakaTune_active_recommendation_tests active_recommendation.cpp)
target_link_libraries(alpakaTune_active_recommendation_tests PRIVATE alpakaTune::alpakaTune Catch2::Catch2WithMain)
alpaka_finalize(alpakaTune_active_recommendation_tests)
add_test(NAME alpakaTune_active_recommendation_tests COMMAND alpakaTune_active_recommendation_tests)

add_executable(alpakaTune_user_invalidation_tests user_invalidation.cpp)
target_link_libraries(alpakaTune_user_invalidation_tests PRIVATE alpakaTune::alpakaTune Catch2::Catch2WithMain)
alpaka_finalize(alpakaTune_user_invalidation_tests)
add_test(NAME alpakaTune_user_invalidation_tests COMMAND alpakaTune_user_invalidation_tests)

add_executable(alpakaTune_custom_strategy_tests custom_strategy.cpp)
target_link_libraries(alpakaTune_custom_strategy_tests PRIVATE alpakaTune::alpakaTune Catch2::Catch2WithMain)
alpaka_finalize(alpakaTune_custom_strategy_tests)
add_test(NAME alpakaTune_custom_strategy_tests COMMAND alpakaTune_custom_strategy_tests)

add_executable(alpakaTune_custom_metric_tests custom_metric.cpp)
target_link_libraries(alpakaTune_custom_metric_tests PRIVATE alpakaTune::alpakaTune Catch2::Catch2WithMain)
alpaka_finalize(alpakaTune_custom_metric_tests)
add_test(NAME alpakaTune_custom_metric_tests COMMAND alpakaTune_custom_metric_tests)

add_executable(alpakaTune_frame_spec_tuning_tests frame_spec_tuning.cpp)
target_link_libraries(alpakaTune_frame_spec_tuning_tests PRIVATE alpakaTune::alpakaTune)
alpaka_finalize(alpakaTune_frame_spec_tuning_tests)
add_test(NAME alpakaTune_frame_spec_tuning_tests COMMAND alpakaTune_frame_spec_tuning_tests)

add_executable(alpakaTune_candidate_queue_tests candidate_queue.cpp)
target_link_libraries(alpakaTune_candidate_queue_tests PRIVATE alpakaTune::alpakaTune)
alpaka_finalize(alpakaTune_candidate_queue_tests)
add_test(NAME alpakaTune_candidate_queue_tests COMMAND alpakaTune_candidate_queue_tests)

add_executable(alpakaTune_strategy_tests strategy.cpp)
target_link_libraries(alpakaTune_strategy_tests PRIVATE alpakaTune::alpakaTune)
alpaka_finalize(alpakaTune_strategy_tests)
add_test(NAME alpakaTune_strategy_tests COMMAND alpakaTune_strategy_tests)

add_executable(alpakaTune_runtime_history_tests runtime_history.cpp)
target_link_libraries(alpakaTune_runtime_history_tests PRIVATE alpakaTune::alpakaTune)
alpaka_finalize(alpakaTune_runtime_history_tests)
add_test(NAME alpakaTune_runtime_history_tests COMMAND alpakaTune_runtime_history_tests)

add_executable(alpakaTune_history_tests history.cpp)
target_link_libraries(alpakaTune_history_tests PRIVATE alpakaTune::alpakaTune)
alpaka_finalize(alpakaTune_history_tests)
add_test(NAME alpakaTune_history_tests COMMAND alpakaTune_history_tests)

add_executable(alpakaTune_tune_the_tuner_tests tune_the_tuner.cpp)
target_link_libraries(alpakaTune_tune_the_tuner_tests PRIVATE alpakaTune::alpakaTune Catch2::Catch2WithMain)
alpaka_finalize(alpakaTune_tune_the_tuner_tests)
add_test(NAME alpakaTune_tune_the_tuner_tests COMMAND alpakaTune_tune_the_tuner_tests)

if(alpakaTune_ENABLE_PERSISTENCE)
    add_executable(alpakaTune_persistence_shutdown_tests persistence_shutdown.cpp)
    target_link_libraries(alpakaTune_persistence_shutdown_tests PRIVATE alpakaTune::alpakaTune)
    alpaka_finalize(alpakaTune_persistence_shutdown_tests)
    set(_alpakaTune_partial_history "${CMAKE_CURRENT_BINARY_DIR}/partial-history.json")
    set(_alpakaTune_completed_history "${CMAKE_CURRENT_BINARY_DIR}/completed-history.json")
    set(_alpakaTune_write_only_history "${CMAKE_CURRENT_BINARY_DIR}/write-only-history.json")
    set(_alpakaTune_read_only_history "${CMAKE_CURRENT_BINARY_DIR}/read-only-history.json")
    add_test(
        NAME alpakaTune_persistence_shutdown_stage
        COMMAND
            alpakaTune_persistence_shutdown_tests stage "${_alpakaTune_partial_history}"
            "${_alpakaTune_completed_history}" "${_alpakaTune_write_only_history}" "${_alpakaTune_read_only_history}"
    )
    set_tests_properties(
        alpakaTune_persistence_shutdown_stage
        PROPERTIES FIXTURES_SETUP alpakaTune_persistence_shutdown
    )
    add_test(
        NAME alpakaTune_persistence_shutdown_verify
        COMMAND
            alpakaTune_persistence_shutdown_tests verify "${_alpakaTune_partial_history}"
            "${_alpakaTune_completed_history}" "${_alpakaTune_write_only_history}" "${_alpakaTune_read_only_history}"
    )
    set_tests_properties(
        alpakaTune_persistence_shutdown_verify
        PROPERTIES FIXTURES_REQUIRED alpakaTune_persistence_shutdown
    )
endif()

add_executable(alpakaTune_workflow_tests workflows.cpp)
target_link_libraries(alpakaTune_workflow_tests PRIVATE alpakaTune::alpakaTune)
alpaka_finalize(alpakaTune_workflow_tests)
foreach(_workflow IN ITEMS pipeline stencil quality)
    add_test(NAME alpakaTune_workflow_${_workflow} COMMAND alpakaTune_workflow_tests ${_workflow})
    set_tests_properties(alpakaTune_workflow_${_workflow} PROPERTIES LABELS integration TIMEOUT 120)
endforeach()
if(alpakaTune_ENABLE_PERSISTENCE)
    set(_workflow_history "${CMAKE_CURRENT_BINARY_DIR}/workflow-history")
    add_test(
        NAME alpakaTune_workflow_persistence_stage
        COMMAND alpakaTune_workflow_tests pipeline stage "${_workflow_history}"
    )
    set_tests_properties(
        alpakaTune_workflow_persistence_stage
        PROPERTIES FIXTURES_SETUP alpakaTune_workflow_history LABELS integration TIMEOUT 120
    )
    add_test(
        NAME alpakaTune_workflow_persistence_replay
        COMMAND alpakaTune_workflow_tests pipeline replay "${_workflow_history}"
    )
    set_tests_properties(
        alpakaTune_workflow_persistence_replay
        PROPERTIES FIXTURES_REQUIRED alpakaTune_workflow_history LABELS integration TIMEOUT 120
    )
endif()

add_executable(alpakaTune_adaptive_pi_tests adaptive_pi.cpp)
target_link_libraries(alpakaTune_adaptive_pi_tests PRIVATE alpakaTune::alpakaTune Catch2::Catch2WithMain)
target_include_directories(
    alpakaTune_adaptive_pi_tests
    PRIVATE ${PROJECT_SOURCE_DIR}/example/adaptivePi/src ${CMAKE_CURRENT_SOURCE_DIR}
)
alpaka_finalize(alpakaTune_adaptive_pi_tests)
add_test(NAME alpakaTune_adaptive_pi_tests COMMAND alpakaTune_adaptive_pi_tests)
# Exhaustive device calculations and leaf inspection are substantially slower
# under sanitizers; the runtime objective is checked independently of this limit.
set_tests_properties(alpakaTune_adaptive_pi_tests PROPERTIES LABELS integration TIMEOUT 600)

# Extract, compile, and run the exact README snippet with the default YAML policy.
include(${PROJECT_SOURCE_DIR}/cmake/ReadmeExample.cmake)
set(_readme_source "${CMAKE_CURRENT_BINARY_DIR}/readme-example/readme.cpp")
alpakatune_write_readme_example("${_readme_source}")
add_executable(alpakaTune_readme_example "${_readme_source}")
target_link_libraries(alpakaTune_readme_example PRIVATE alpakaTune::alpakaTune)
alpaka_finalize(alpakaTune_readme_example)
add_test(
    NAME alpakaTune_readme_example
    COMMAND ${CMAKE_COMMAND} -E env --unset=ALPAKA_TUNE_CONFIG $<TARGET_FILE:alpakaTune_readme_example>
)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/readme-example")
set_tests_properties(
    alpakaTune_readme_example
    PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/readme-example" TIMEOUT 120 LABELS documentation
)

# Compile the exact source shown by the Sphinx tutorial in both candidate modes.
foreach(_tutorial_variant IN ITEMS runtime compile_time)
    set(_tutorial_target alpakaTune_tutorial_${_tutorial_variant})
    add_executable(${_tutorial_target} ${PROJECT_SOURCE_DIR}/docs/examples/first_tuner/main.cpp)
    target_link_libraries(${_tutorial_target} PRIVATE alpakaTune::alpakaTune)
    if(_tutorial_variant STREQUAL "compile_time")
        target_compile_definitions(${_tutorial_target} PRIVATE ALPAKA_TUNE_TUTORIAL_COMPILE_TIME=1)
    endif()
    alpaka_finalize(${_tutorial_target})
    add_test(NAME ${_tutorial_target} COMMAND ${_tutorial_target})
    set_tests_properties(
        ${_tutorial_target}
        PROPERTIES
            PASS_REGULAR_EXPRESSION
                "Kernel runtimes .*min=.*max=.*median=.*avg=.*Minimum-runtime configuration: batchSize=(32|64|128).*Tuning: complete; history: no saved measurements restored"
    )
    if(alpakaTune_ENABLE_PERSISTENCE)
        set(_tutorial_workdir "${CMAKE_CURRENT_BINARY_DIR}/tutorial-${_tutorial_variant}")
        file(MAKE_DIRECTORY "${_tutorial_workdir}")
        foreach(_tutorial_policy IN ITEMS collect replay adaptive reuse)
            add_test(
                NAME ${_tutorial_target}_${_tutorial_policy}
                COMMAND ${_tutorial_target} ${PROJECT_SOURCE_DIR}/docs/examples/first_tuner/${_tutorial_policy}.yaml
            )
            set_tests_properties(
                ${_tutorial_target}_${_tutorial_policy}
                PROPERTIES WORKING_DIRECTORY "${_tutorial_workdir}"
            )
        endforeach()
        set_tests_properties(
            ${_tutorial_target}_collect
            PROPERTIES
                FIXTURES_SETUP ${_tutorial_target}_history
                PASS_REGULAR_EXPRESSION
                    "Kernel runtimes .*min=.*max=.*median=.*avg=.*Minimum-runtime configuration: batchSize=(32|64|128).*Tuning: complete; history: no saved measurements restored"
        )
        set_tests_properties(
            ${_tutorial_target}_replay
            PROPERTIES
                FIXTURES_REQUIRED ${_tutorial_target}_history
                PASS_REGULAR_EXPRESSION
                    "No launch runtimes recorded [(]unmeasured replay[)].*Tuning: complete; history: restored saved measurements"
        )
        set_tests_properties(
            ${_tutorial_target}_reuse
            PROPERTIES
                FIXTURES_REQUIRED ${_tutorial_target}_history
                PASS_REGULAR_EXPRESSION
                    "Kernel runtimes .*min=.*max=.*median=.*avg=.*Minimum-runtime configuration: batchSize=(32|64|128).*Tuning: complete; history: restored saved measurements"
        )
        set_tests_properties(
            ${_tutorial_target}_adaptive
            PROPERTIES
                FIXTURES_REQUIRED ${_tutorial_target}_history
                PASS_REGULAR_EXPRESSION
                    "Kernel runtimes .*min=.*max=.*median=.*avg=.*Minimum-runtime configuration: batchSize=(32|64|128).*Tuning: still exploring; history: restored saved measurements"
        )
    endif()
endforeach()

# Compile and run the custom strategy shown by the Sphinx strategies page.
add_executable(alpakaTune_custom_strategy_example ${PROJECT_SOURCE_DIR}/docs/examples/custom_strategy/main.cpp)
target_link_libraries(alpakaTune_custom_strategy_example PRIVATE alpakaTune::alpakaTune)
alpaka_finalize(alpakaTune_custom_strategy_example)
add_test(NAME alpakaTune_custom_strategy_example COMMAND alpakaTune_custom_strategy_example)
add_test(
    NAME alpakaTune_custom_strategy_example_yaml
    COMMAND alpakaTune_custom_strategy_example ${PROJECT_SOURCE_DIR}/docs/examples/custom_strategy/hill_climb.yaml
)
set_tests_properties(
    alpakaTune_custom_strategy_example
    alpakaTune_custom_strategy_example_yaml
    PROPERTIES TIMEOUT 120 LABELS documentation
)

add_executable(alpakaTune_managed_space_tests managed_space.cpp)
target_link_libraries(alpakaTune_managed_space_tests PRIVATE alpakaTune::alpakaTune Catch2::Catch2WithMain)
alpaka_finalize(alpakaTune_managed_space_tests)
add_test(NAME alpakaTune_managed_space_tests COMMAND alpakaTune_managed_space_tests)

add_executable(alpakaTune_md_tunable_tests md_tunables.cpp)
target_link_libraries(alpakaTune_md_tunable_tests PRIVATE alpakaTune::alpakaTune Catch2::Catch2WithMain)
alpaka_finalize(alpakaTune_md_tunable_tests)
add_test(NAME alpakaTune_md_tunable_tests COMMAND alpakaTune_md_tunable_tests)

# Unit tests of single public headers: value intervals and hints, the strategy interface, configuration and launch shapes.
foreach(_unit IN ITEMS intervals strategy_interface tuner_config derived_thread_spec)
    add_executable(alpakaTune_${_unit}_tests ${_unit}.cpp)
    target_link_libraries(alpakaTune_${_unit}_tests PRIVATE alpakaTune::alpakaTune Catch2::Catch2WithMain)
    alpaka_finalize(alpakaTune_${_unit}_tests)
    add_test(NAME alpakaTune_${_unit}_tests COMMAND alpakaTune_${_unit}_tests)
endforeach()

add_executable(alpakaTune_execution_runtime_summary_tests execution_runtime_summary.cpp)
target_link_libraries(alpakaTune_execution_runtime_summary_tests PRIVATE alpakaTune::alpakaTune Catch2::Catch2WithMain)
alpaka_finalize(alpakaTune_execution_runtime_summary_tests)
add_test(NAME alpakaTune_execution_runtime_summary_tests COMMAND alpakaTune_execution_runtime_summary_tests)
if(alpakaTune_DEP_METRICS)
    add_executable(alpakaTune_metrics_tests metrics.cpp)
    target_link_libraries(alpakaTune_metrics_tests PRIVATE alpakaTune::metrics Catch2::Catch2WithMain)
    alpaka_finalize(alpakaTune_metrics_tests)
    add_test(NAME alpakaTune_metrics_tests COMMAND alpakaTune_metrics_tests)
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    # The nested configure uses the tools of this build instead of whatever is on the PATH.
    add_test(
        NAME alpakaTune_dependency_switching
        COMMAND
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/dependency_switching.py "--cmake=${CMAKE_COMMAND}"
            "--generator=${CMAKE_GENERATOR}" "--make-program=${CMAKE_MAKE_PROGRAM}"
            "--cxx-compiler=${CMAKE_CXX_COMPILER}"
    )
endif()

if(alpakaTune_DEP_METRICS)
    add_executable(alpakaTune_metric_objective_tests metric_objectives.cpp)
    target_link_libraries(alpakaTune_metric_objective_tests PRIVATE alpakaTune::metrics Catch2::Catch2WithMain)
    alpaka_finalize(alpakaTune_metric_objective_tests)
    add_test(NAME alpakaTune_metric_objective_tests COMMAND alpakaTune_metric_objective_tests)
endif()

# Install this build into a scratch prefix and build a find_package consumer against it.
if(alpakaTune_INSTALL_TEST)
    add_test(
        NAME alpakaTune_install_consumer
        COMMAND
            ${CMAKE_COMMAND} -DBUILD_DIR=${PROJECT_BINARY_DIR} -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/install-consumer
            -DGENERATOR=${CMAKE_GENERATOR} -DCXX_COMPILER=${CMAKE_CXX_COMPILER} -DBUILD_TYPE=${CMAKE_BUILD_TYPE} -P
            ${CMAKE_CURRENT_SOURCE_DIR}/install_consumer/run.cmake
    )
    set_tests_properties(alpakaTune_install_consumer PROPERTIES LABELS integration TIMEOUT 600)
endif()

# Regression tests of fixed defects.
add_executable(alpakaTune_regression_tests regressions.cpp)
target_link_libraries(alpakaTune_regression_tests PRIVATE alpakaTune::alpakaTune Catch2::Catch2WithMain)
# Checked libstdc++ accesses turn the read of an empty optional into an abort.
target_compile_definitions(alpakaTune_regression_tests PRIVATE _GLIBCXX_ASSERTIONS)
alpaka_finalize(alpakaTune_regression_tests)
add_test(NAME alpakaTune_regression_tests COMMAND alpakaTune_regression_tests)
