# Zarrzuela build and validation Makefile
#
# Builds the locked Rust staticlib (`zarrzuela-ffi`) and C++17 DuckDB CPP ABI
# loadable extension against pinned DuckDB 2.0.x runtimes from
# `scripts/duckdb-runtimes.json`.

PROJ_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

DUCKDB_VERSION ?= 2.0.1
PYTHON ?= python3
CMAKE ?= cmake
CARGO ?= cargo
BUILD_TYPE ?= Release
BUILD_JOBS ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

RUNTIME_MANIFEST := $(PROJ_DIR)/scripts/duckdb-runtimes.json
RUNTIME_PREP := $(PROJ_DIR)/scripts/prepare-runtime.py
RUNTIME_DIR := $(PROJ_DIR)/build/runtime/$(DUCKDB_VERSION)
DUCKDB_SOURCE_DIR := $(RUNTIME_DIR)/duckdb
DUCKDB_CLI := $(RUNTIME_DIR)/bin/duckdb

# Resolve exact pinned metadata for DUCKDB_VERSION from scripts/duckdb-runtimes.json.
_RUNTIME_INFO := $(shell $(PYTHON) -c 'import json, platform, sys; m = json.load(open(sys.argv[1])); v = sys.argv[2].lstrip("v"); rt = m["runtimes"].get(v); assert rt, f"Unsupported DUCKDB_VERSION={v}"; arch = {"aarch64": "arm64", "arm64": "arm64", "x86_64": "amd64", "amd64": "amd64"}.get(platform.machine().lower()); os_prefix = {"linux": "linux", "darwin": "osx"}.get(platform.system().lower()); plat = f"{os_prefix}_{arch}" if os_prefix and arch else ""; pr = rt["platforms"].get(plat); assert pr, f"Unsupported host platform {plat!r}"; print(rt["tag"], rt["source_commit"], plat, pr["rust_target"])' "$(RUNTIME_MANIFEST)" "$(DUCKDB_VERSION)")

ifeq ($(strip $(_RUNTIME_INFO)),)
$(error Failed to resolve DuckDB runtime '$(DUCKDB_VERSION)' from $(RUNTIME_MANIFEST))
endif

DUCKDB_TAG := $(word 1,$(_RUNTIME_INFO))
DUCKDB_COMMIT := $(word 2,$(_RUNTIME_INFO))
DUCKDB_PLATFORM := $(word 3,$(_RUNTIME_INFO))
RUST_TARGET := $(word 4,$(_RUNTIME_INFO))

# Isolated build and staging paths (never share test-controls with release).
RELEASE_CMAKE_DIR := $(PROJ_DIR)/build/cmake/$(DUCKDB_VERSION)/release
RELEASE_BUILT_EXT := $(RELEASE_CMAKE_DIR)/duckdb/extension/zarrzuela/zarrzuela.duckdb_extension
RELEASE_STAGE_DIR := $(PROJ_DIR)/build/$(DUCKDB_VERSION)
RELEASE_EXTENSION := $(RELEASE_STAGE_DIR)/zarrzuela.duckdb_extension
RELEASE_CARGO_TARGET_DIR ?= $(PROJ_DIR)/target

TEST_CMAKE_DIR := $(PROJ_DIR)/build/cmake/$(DUCKDB_VERSION)/test-controls
TEST_BUILT_EXT := $(TEST_CMAKE_DIR)/duckdb/extension/zarrzuela/zarrzuela.duckdb_extension
TEST_STAGE_DIR := $(PROJ_DIR)/build/test-controls/$(DUCKDB_VERSION)
TEST_EXTENSION := $(TEST_STAGE_DIR)/zarrzuela.duckdb_extension
TEST_CARGO_TARGET_DIR ?= $(PROJ_DIR)/build/cargo-test-controls

# Common portable CMake flags (no native CPU tuning).
COMMON_CMAKE_FLAGS := \
	-DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
	-DDUCKDB_SOURCE_DIR=$(DUCKDB_SOURCE_DIR) \
	-DDUCKDB_EXPLICIT_PLATFORM=$(DUCKDB_PLATFORM) \
	-DDUCKDB_EXPLICIT_VERSION=$(DUCKDB_TAG) \
	-DOVERRIDE_GIT_DESCRIBE=$(DUCKDB_TAG) \
	-DGIT_COMMIT_HASH=$(DUCKDB_COMMIT) \
	-DZARRZUELA_RUST_TARGET=$(RUST_TARGET) \
	-DNATIVE_ARCH=FALSE \
	-DDUCKDB_OPTIMIZATION_PROFILE=NONE \
	-DEXTENSION_STATIC_BUILD=ON \
	-DENABLE_EXTENSION_AUTOLOADING=OFF \
	-DENABLE_EXTENSION_AUTOINSTALL=OFF \
	-DBUILD_UNITTESTS=OFF \
	-DBUILD_SHELL=OFF \
	-DBUILD_EXTENSIONS=""

.PHONY: help prepare-runtime release test-build build-test-controls clean-version

help:
	@echo "Targets:"
	@echo "  prepare-runtime        Stage & verify pinned DuckDB $(DUCKDB_VERSION) source, ci-tools, and CLI"
	@echo "  release                Build release-clean extension (no test-controls) -> $(RELEASE_EXTENSION)"
	@echo "  test-build             Build opt-in test-controls extension -> $(TEST_EXTENSION)"
	@echo "  build-test-controls    Alias for test-build (isolated from release artifacts)"
	@echo "  test-offline           Run offline test suites against release (or EXTENSION=...) binary"
	@echo "  test-controls-offline  Run controlled loopback/ADC/bridge suites against $(TEST_EXTENSION)"
	@echo "  test-online            Run explicit PROFILE=era5|weathernext3 online gate"
	@echo "  clean-version          Remove build outputs for DUCKDB_VERSION=$(DUCKDB_VERSION)"
	@echo "Variables: DUCKDB_VERSION (default 2.0.1), BUILD_JOBS (default $(BUILD_JOBS))"

prepare-runtime:
	$(PYTHON) "$(RUNTIME_PREP)" --version "$(DUCKDB_VERSION)" --platform "$(DUCKDB_PLATFORM)"

release: prepare-runtime
	@mkdir -p "$(RELEASE_CMAKE_DIR)" "$(RELEASE_STAGE_DIR)"
	$(CMAKE) -S "$(PROJ_DIR)" -B "$(RELEASE_CMAKE_DIR)" \
		$(COMMON_CMAKE_FLAGS) \
		-DZARRZUELA_TESTING=OFF \
		-DZARRZUELA_CARGO_TARGET_DIR="$(RELEASE_CARGO_TARGET_DIR)"
	$(CMAKE) --build "$(RELEASE_CMAKE_DIR)" --config "$(BUILD_TYPE)" \
		--target zarrzuela_loadable_extension --parallel "$(BUILD_JOBS)"
	@test -f "$(RELEASE_BUILT_EXT)" || { echo "ERROR: missing built extension $(RELEASE_BUILT_EXT)" >&2; exit 1; }
	install -m 0755 "$(RELEASE_BUILT_EXT)" "$(RELEASE_EXTENSION)"
	@echo "Staged release extension: $(RELEASE_EXTENSION) (DuckDB $(DUCKDB_TAG), $(DUCKDB_PLATFORM), CPP ABI)"

test-build: prepare-runtime
	@mkdir -p "$(TEST_CMAKE_DIR)" "$(TEST_STAGE_DIR)"
	$(CMAKE) -S "$(PROJ_DIR)" -B "$(TEST_CMAKE_DIR)" \
		$(COMMON_CMAKE_FLAGS) \
		-DZARRZUELA_TESTING=ON \
		-DZARRZUELA_CARGO_TARGET_DIR="$(TEST_CARGO_TARGET_DIR)"
	$(CMAKE) --build "$(TEST_CMAKE_DIR)" --config "$(BUILD_TYPE)" \
		--target zarrzuela_loadable_extension --parallel "$(BUILD_JOBS)"
	@test -f "$(TEST_BUILT_EXT)" || { echo "ERROR: missing built test extension $(TEST_BUILT_EXT)" >&2; exit 1; }
	install -m 0755 "$(TEST_BUILT_EXT)" "$(TEST_EXTENSION)"
	@echo "Staged test-controls extension: $(TEST_EXTENSION) (DuckDB $(DUCKDB_TAG), $(DUCKDB_PLATFORM), CPP ABI)"

build-test-controls: test-build

clean-version:
	rm -rf "$(PROJ_DIR)/build/cmake/$(DUCKDB_VERSION)" "$(RELEASE_STAGE_DIR)" "$(TEST_STAGE_DIR)"

# --- Test targets (wired by T005 in test/integration/run.py) ---

TEST_PYTHON ?= $(shell if [ -x "$(PROJ_DIR)/.venv/bin/python" ]; then echo "$(PROJ_DIR)/.venv/bin/python"; else echo "$(PYTHON)"; fi)
PROFILE ?= all
ITERATIONS ?= 1
TEST_RUNNER := $(PROJ_DIR)/test/integration/run.py

.PHONY: test-offline test-controls-offline test-online

test-offline:
	$(TEST_PYTHON) "$(TEST_RUNNER)" \
		--mode offline \
		--duckdb-version "$(DUCKDB_VERSION)" \
		--profile "$(PROFILE)" \
		$(if $(EXTENSION),--extension "$(EXTENSION)") \
		$(if $(RUN_ARGS),$(RUN_ARGS))

test-controls-offline: test-build
	$(TEST_PYTHON) "$(PROJ_DIR)/test/integration/storage.py" \
		--duckdb-version "$(DUCKDB_VERSION)" \
		--extension "$(TEST_EXTENSION)"
	$(TEST_PYTHON) "$(PROJ_DIR)/test/integration/plans.py" \
		--duckdb-version "$(DUCKDB_VERSION)" \
		--extension "$(TEST_EXTENSION)"
	$(TEST_PYTHON) "$(PROJ_DIR)/test/integration/reports.py" \
		--duckdb-version "$(DUCKDB_VERSION)" \
		--extension "$(TEST_EXTENSION)"
	$(TEST_PYTHON) "$(PROJ_DIR)/test/integration/replay.py" \
		--duckdb-version "$(DUCKDB_VERSION)" \
		--extension "$(TEST_EXTENSION)"
	$(TEST_PYTHON) "$(PROJ_DIR)/test/integration/weathernext3.py" \
		--mode offline \
		--duckdb-version "$(DUCKDB_VERSION)" \
		--extension "$(TEST_EXTENSION)"

test-online:
	@if [ -z "$(PROFILE)" ] || [ "$(PROFILE)" = "all" ]; then \
		echo "ERROR: make test-online requires an explicit PROFILE=era5 or PROFILE=weathernext3" >&2; \
		exit 1; \
	fi
	$(TEST_PYTHON) "$(TEST_RUNNER)" \
		--mode online \
		--duckdb-version "$(DUCKDB_VERSION)" \
		--profile "$(PROFILE)" \
		--iterations "$(ITERATIONS)" \
		$(if $(EXTENSION),--extension "$(EXTENSION)") \
		$(if $(RUN_ARGS),$(RUN_ARGS))
