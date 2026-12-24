# Thin optional CMake wrapper for local Linux development

BUILD_DIR           ?= build
CMAKE               ?= cmake
CMAKE_BUILD_TYPE    ?= Release
OPENLBM_NATIVE_ARCH ?= OFF
CMAKE_ARGS          ?=

.PHONY: all clean rebuild test

all:
	$(CMAKE) -S . -B "$(BUILD_DIR)" \
		-DCMAKE_BUILD_TYPE=$(CMAKE_BUILD_TYPE) \
		-DOPENLBM_NATIVE_ARCH=$(OPENLBM_NATIVE_ARCH) \
		$(CMAKE_ARGS)
	$(CMAKE) --build "$(BUILD_DIR)" --parallel

clean:
	rm -rf "$(BUILD_DIR)"

rebuild: clean all

test: all
	pytest tests/
