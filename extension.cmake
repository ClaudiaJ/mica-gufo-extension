gufo_extension_target(
  NAME gufo_mica
  SOURCES
    src/extension.cpp
    src/mica_contract.cpp
    src/mica_probe.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
)

gufo_extension_target(
  NAME gufo_mica_hip
  SOURCES
    src/provider.cpp
    src/mica_decision_runner.cpp
  LINK_LIBRARIES
    gufo_mica
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
    gufo::qwen_hip
    gufo::qwen_family
)

gufo_extension_target(
  NAME mica_contract_test
  SOURCES
    tests/mica_contract_test.cpp
  LINK_LIBRARIES
    gufo_mica
    gufo_ext_runtime
    gufo_ext_core
    gufo::qwen_family
)

if(TARGET mica_contract_test)
  target_compile_definitions(mica_contract_test PRIVATE
    GUFO_MICA_CONTRACT_CASES="${GUFO_EXTENSION_BUILD_ROOT}/tests/goldens/mica_contract_cases.json"
  )
  add_test(NAME mica_contract_test COMMAND mica_contract_test)
  set_tests_properties(mica_contract_test PROPERTIES
    LABELS "cpu;mica;decision"
    TIMEOUT 60
  )
endif()

# Source extensions own installation of their additional data and notices.
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/mica)
