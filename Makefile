# OpenLBM C++20/OpenMP Shared Library Makefile

CXX      ?= g++
UNAME_M  := $(shell uname -m)

ARCH_FLAGS ?=
ifeq ($(ARCH_FLAGS),)
  ifeq ($(UNAME_M),aarch64)
    ARCH_FLAGS := -mcpu=native
  else
    ARCH_FLAGS := -march=native
  endif
endif

CXXFLAGS := -std=c++20 -O3 $(ARCH_FLAGS) -fopenmp -fPIC -Wall -Wextra -Wshadow \
            -ffp-contract=fast -fno-math-errno -fno-trapping-math -fcx-limited-range \
            -DOPENLBM_BUILD_DLL -Icpp/include

OPENLBM_VERSION ?= $(shell awk '/^\[project\]/{in_proj=1; next} /^\[/{in_proj=0} in_proj && /^version[[:space:]]*=/{gsub(/^[^"]*"|".*$$/, ""); print; exit}' pyproject.toml)
ifneq ($(strip $(OPENLBM_VERSION)),)
  CXXFLAGS += -DOPENLBM_VERSION=\"$(OPENLBM_VERSION)\"
endif

LDFLAGS  := -shared -fopenmp

BUILD_DIR := build
TARGET    := $(BUILD_DIR)/libopenlbm.so

SRCS := cpp/src/grid.cpp \
        cpp/src/spectral.cpp \
        cpp/src/operator.cpp \
        cpp/src/solver.cpp \
        cpp/src/c_api.cpp

OBJS := $(patsubst cpp/src/%.cpp,$(BUILD_DIR)/%.o,$(SRCS))
HDRS := $(wildcard cpp/include/openlbm/*.hpp)

PY_DIRS      := python tests benchmarks
RUFF         ?= ruff
CLANG_FORMAT ?= clang-format

.PHONY: all clean rebuild test lint format format-check

all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/c_api.o: pyproject.toml

$(BUILD_DIR)/%.o: cpp/src/%.cpp $(HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(CXX) $(LDFLAGS) $(OBJS) -o $@

clean:
	rm -rf $(BUILD_DIR)

rebuild: clean all

test: all
	pytest tests/

lint:
	$(RUFF) check $(PY_DIRS)

format:
	$(RUFF) format $(PY_DIRS)
	$(CLANG_FORMAT) -i $(HDRS) $(SRCS)

format-check:
	$(RUFF) format --check $(PY_DIRS)
	$(CLANG_FORMAT) --dry-run --Werror $(HDRS) $(SRCS)
