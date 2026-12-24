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

CXXFLAGS := -std=c++20 -O3 $(ARCH_FLAGS) -fopenmp -fPIC -Wall -Wextra \
            -ffp-contract=fast -fno-math-errno -fno-trapping-math -fcx-limited-range \
            -Icpp/include
LDFLAGS  := -shared -fopenmp

BUILD_DIR     ?= build
EMPTY         :=
SPACE         := $(EMPTY) $(EMPTY)
BUILD_DIR_ESC := $(subst $(SPACE),\$(SPACE),$(BUILD_DIR))
TARGET        := $(BUILD_DIR_ESC)/libopenlbm.so

SRCS := cpp/src/grid.cpp \
        cpp/src/spectral.cpp \
        cpp/src/operator.cpp \
        cpp/src/solver.cpp \
        cpp/src/c_api.cpp

OBJS := $(patsubst cpp/src/%.cpp,$(BUILD_DIR_ESC)/%.o,$(SRCS))
HDRS := $(wildcard cpp/include/openlbm/*.hpp)

.PHONY: all clean rebuild test

all: $(TARGET)

$(BUILD_DIR_ESC):
	mkdir -p "$(BUILD_DIR)"

$(BUILD_DIR_ESC)/%.o: cpp/src/%.cpp $(HDRS) | $(BUILD_DIR_ESC)
	$(CXX) $(CXXFLAGS) -c "$<" -o "$@"

$(TARGET): $(OBJS)
	$(CXX) $(LDFLAGS) $(patsubst cpp/src/%.cpp,"$(BUILD_DIR)/%.o",$(SRCS)) -o "$@"

clean:
	rm -rf "$(BUILD_DIR)"

rebuild: clean all

test: all
	pytest tests/
