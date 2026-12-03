.PHONY: build build-slim header check-header test test-rust test-c test-cpp test-sanitizers test-slim test-data check-symbols style check-style clean

DATA_DIR = data
HF_TEST_REPO = hf-internal-testing/tokenizers-test-data
HF ?= hf
TESTS_RESOURCES = $(DATA_DIR)/gpt2.json $(DATA_DIR)/bert-base-uncased.json

CC ?= cc
CXX ?= c++
CARGO_FLAGS ?=

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    SHARED_EXT = dylib
    RPATH_FLAG = -Wl,-rpath,$(CURDIR)/target/debug
    STATIC_SYS_LIBS = -framework Security -framework CoreFoundation -liconv -lpthread -lm
    NM_EXPORTS = nm -gU
else
    SHARED_EXT = so
    RPATH_FLAG = -Wl,-rpath,$(CURDIR)/target/debug
    STATIC_SYS_LIBS = -lpthread -ldl -lm
    NM_EXPORTS = nm -D --defined-only
endif

C_FLAGS = -std=c99 -Wall -Wextra -Werror -Wpedantic -Wstrict-prototypes -Iinclude
CXX_FLAGS = -std=c++17 -Wall -Wextra -Werror -Iinclude

build:
	cargo build --release $(CARGO_FLAGS)

build-slim:
	cargo build --release --no-default-features --features bpe,normalizers $(CARGO_FLAGS)

header:
	cargo run --example gen_header $(CARGO_FLAGS)

check-header:
	cargo test --test header_sync $(CARGO_FLAGS)

test-data: $(TESTS_RESOURCES)

$(DATA_DIR)/%:
	mkdir -p $(DATA_DIR)
	@if [ -f ../wasm/data/$* ]; then \
		cp ../wasm/data/$* $@; \
	else \
		$(HF) download $(HF_TEST_REPO) $* --repo-type dataset --local-dir $(DATA_DIR); \
	fi

test-rust: test-data
	cargo test $(CARGO_FLAGS)

test-c: test-data
	cargo build $(CARGO_FLAGS)
	$(CC) $(C_FLAGS) tests/test_c_api.c -Ltarget/debug -ltokenizers $(RPATH_FLAG) -lpthread -o test_c_api
	./test_c_api $(DATA_DIR)/gpt2.json $(DATA_DIR)/bert-base-uncased.json
	rm -f test_c_api

test-cpp: test-data
	cargo build $(CARGO_FLAGS)
	$(CXX) $(CXX_FLAGS) tests/test_cpp_api.cpp -Ltarget/debug -ltokenizers $(RPATH_FLAG) -o test_cpp_api
	./test_cpp_api $(DATA_DIR)/gpt2.json
	rm -f test_cpp_api

test-sanitizers: test-data
	cargo build $(CARGO_FLAGS)
	$(CC) $(C_FLAGS) -g -O1 -fsanitize=address,undefined tests/test_c_api.c -Ltarget/debug -ltokenizers $(RPATH_FLAG) -lpthread -o test_c_api_asan
	./test_c_api_asan $(DATA_DIR)/gpt2.json $(DATA_DIR)/bert-base-uncased.json
	rm -rf test_c_api_asan test_c_api_asan.dSYM

test-slim:
	cargo test --no-default-features --features bpe,normalizers --lib $(CARGO_FLAGS)
	cargo build --release --no-default-features --features bpe,normalizers $(CARGO_FLAGS)

test: check-header test-rust test-c test-cpp test-sanitizers test-slim

check-symbols: build
	$(NM_EXPORTS) target/release/libtokenizers.$(SHARED_EXT)

style:
	cargo fmt

check-style:
	cargo fmt --check
	cargo clippy $(CARGO_FLAGS) --all-targets -- -D warnings

clean:
	cargo clean
	rm -f test_c_api test_cpp_api test_c_api_asan
