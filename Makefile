# Thin optional CMake wrapper for local Linux development

BUILD_DIR           ?= build
CMAKE               ?= cmake
CMAKE_BUILD_TYPE    ?= Release
OPENLBM_NATIVE_ARCH ?= OFF
CMAKE_ARGS          ?=

SRCS      := cpp/src/grid.cpp \
             cpp/src/spectral.cpp \
             cpp/src/operator.cpp \
             cpp/src/solver.cpp \
             cpp/src/c_api.cpp
HDRS      := $(wildcard cpp/include/openlbm/*.hpp cpp/src/*.hpp)
TEST_SRCS := $(wildcard tests/*.cpp tests/*.c)
CPP_FILES := $(HDRS) $(SRCS) $(TEST_SRCS)

PY_DIRS      := python tests benchmarks .github/scripts
RUFF         ?= ruff
CLANG_FORMAT ?= clang-format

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

lint:
	$(RUFF) check $(PY_DIRS)

format:
	$(RUFF) format $(PY_DIRS)
	$(CLANG_FORMAT) -i $(CPP_FILES)

format-check:
	$(RUFF) format --check $(PY_DIRS)
	$(CLANG_FORMAT) --dry-run --Werror $(CPP_FILES)
