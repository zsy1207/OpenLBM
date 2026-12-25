# Thin optional CMake wrapper for local Linux development

BUILD_DIR           ?= build
CMAKE               ?= cmake
CMAKE_BUILD_TYPE    ?= Release
OPENLBM_NATIVE_ARCH ?= OFF
CMAKE_ARGS          ?=

.PHONY: all clean rebuild test lint format format-check

all:
	$(CMAKE) -S . -B $(BUILD_DIR) \
		-DCMAKE_BUILD_TYPE=$(CMAKE_BUILD_TYPE) \
		-DOPENLBM_NATIVE_ARCH=$(OPENLBM_NATIVE_ARCH) \
		$(CMAKE_ARGS)
	$(CMAKE) --build $(BUILD_DIR) --parallel

clean:
	rm -rf $(BUILD_DIR)

rebuild: clean all

test: all
	pytest tests/

# Lint/format commands are contributor checks run from a Git checkout.
RUFF         ?= ruff
CLANG_FORMAT ?= clang-format
CPP_PATHS    := 'cpp/*.c' 'cpp/*.cc' 'cpp/*.cpp' 'cpp/*.cxx' 'cpp/*.h' 'cpp/*.hh' 'cpp/*.hpp' 'cpp/*.hxx' 'tests/*.c' 'tests/*.cc' 'tests/*.cpp' 'tests/*.cxx' 'tests/*.h' 'tests/*.hh' 'tests/*.hpp' 'tests/*.hxx'

lint:
	git ls-files -z -- '*.py' | xargs -0 -r $(RUFF) check

format:
	git ls-files -z -- '*.py' | xargs -0 -r $(RUFF) format
	git ls-files -z -- $(CPP_PATHS) | xargs -0 -r $(CLANG_FORMAT) -i --style=file

format-check:
	git ls-files -z -- '*.py' | xargs -0 -r $(RUFF) format --check
	git ls-files -z -- $(CPP_PATHS) | xargs -0 -r $(CLANG_FORMAT) --dry-run --Werror --style=file
