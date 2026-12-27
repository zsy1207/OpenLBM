# Thin optional CMake wrapper for local Linux development

BUILD_DIR               ?= build
CMAKE                   ?= cmake
CTEST                   ?= ctest
PYTHON                  ?= python
CMAKE_BUILD_TYPE        ?= Release
OPENLBM_NATIVE_ARCH     ?= OFF
OPENLBM_WERROR          ?= OFF
OPENLBM_TEST_WERROR     ?= ON
OPENLBM_REQUIRE_ECCODES ?= 1
CMAKE_ARGS              ?=

.PHONY: all clean rebuild ctest test lint lint-ci typecheck format format-check

all:
	$(CMAKE) -S . -B $(BUILD_DIR) \
		-DCMAKE_BUILD_TYPE=$(CMAKE_BUILD_TYPE) \
		-DOPENLBM_NATIVE_ARCH=$(OPENLBM_NATIVE_ARCH) \
		-DOPENLBM_WERROR=$(OPENLBM_WERROR) \
		$(CMAKE_ARGS)
	$(CMAKE) --build $(BUILD_DIR) --parallel

clean:
	rm -rf $(BUILD_DIR)

rebuild: clean all

ctest:
	$(CMAKE) -S . -B $(BUILD_DIR) \
		-DCMAKE_BUILD_TYPE=$(CMAKE_BUILD_TYPE) \
		-DOPENLBM_NATIVE_ARCH=$(OPENLBM_NATIVE_ARCH) \
		-DBUILD_TESTING=ON \
		-DOPENLBM_WERROR=$(OPENLBM_TEST_WERROR) \
		$(CMAKE_ARGS)
	$(CMAKE) --build $(BUILD_DIR) --parallel
	$(CMAKE) -E chdir $(BUILD_DIR) $(CTEST) -C $(CMAKE_BUILD_TYPE) --output-on-failure --no-tests=error

test: ctest
	OPENLBM_REQUIRE_ECCODES=$(OPENLBM_REQUIRE_ECCODES) $(PYTHON) -m pytest -v -W error::pytest.PytestUnknownMarkWarning tests/

# Lint/format commands are contributor checks run from a Git checkout.
RUFF         ?= ruff
CLANG_FORMAT ?= clang-format
MYPY         ?= mypy
ACTIONLINT   ?= actionlint
SHELLCHECK   ?= shellcheck
CPP_PATHS    := 'cpp/*.c' 'cpp/*.cc' 'cpp/*.cpp' 'cpp/*.cxx' 'cpp/*.h' 'cpp/*.hh' 'cpp/*.hpp' 'cpp/*.hxx' 'tests/*.c' 'tests/*.cc' 'tests/*.cpp' 'tests/*.cxx' 'tests/*.h' 'tests/*.hh' 'tests/*.hpp' 'tests/*.hxx'

lint:
	git ls-files -z -- '*.py' | xargs -0 -r $(RUFF) check

lint-ci:
	git ls-files -z -- '.github/workflows/*.yml' '.github/workflows/*.yaml' | xargs -0 -r $(ACTIONLINT)
	git ls-files -z -- '*.sh' | xargs -0 -r $(SHELLCHECK)

typecheck:
	$(MYPY) python/openlbm .github/scripts

format:
	git ls-files -z -- '*.py' | xargs -0 -r $(RUFF) format
	git ls-files -z -- $(CPP_PATHS) | xargs -0 -r $(CLANG_FORMAT) -i --style=file

format-check:
	git ls-files -z -- '*.py' | xargs -0 -r $(RUFF) format --check
	git ls-files -z -- $(CPP_PATHS) | xargs -0 -r $(CLANG_FORMAT) --dry-run --Werror --style=file
