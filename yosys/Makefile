# Synthesis (Yosys) and place and route (nextpnr) for the Cologne Chip GateMate A1.
#
#   make            synthesis, resource report, place and route
#   make synth      synthesis only
#   make bit        as make, and write the bitstream
#   make sim        MNIST in the FPGA testbench with exactly the same parameters
#   make gen_rtl    only generate the headers and dma_storage.v into build/
#
# The parameters are in gatemate.mk. Yosys and nextpnr-himbaechel must be in PATH, or OSS_CAD_SUITE
# must name the folder of the OSS CAD Suite.
include gatemate.mk

ROOT_DIR := $(abspath ..)
HDL_DIR := $(ROOT_DIR)/hdl
TEST_DIR := $(ROOT_DIR)/test/cocotb_fpga
BUILD_DIR := $(abspath build)
TOP_MODULE := OpenEye_FPGA
TARGET_FPGA := CCGM1A1
CCF_FILE := olimex.ccf
FREQ_MHZ ?= 10
SEED ?= 1
# Further or other parameters, e.g. GATEMATE_EXTRA="QUANT_AMOUNT=16"
GATEMATE_EXTRA ?=

ifdef OSS_CAD_SUITE
TOOLS := $(OSS_CAD_SUITE)/bin/
endif
PYTHON ?= python3

# dma_storage.v depends on the configuration: use the one of build/, not that of the last simulation.
VERILOG_SRCS := $(filter-out $(HDL_DIR)/dma_storage.v $(HDL_DIR)/PE_simple.v $(HDL_DIR)/af_cluster.v $(HDL_DIR)/bano_cluster.v,$(sort $(wildcard $(HDL_DIR)/*.v)))
VERILOG_SRCS += $(BUILD_DIR)/dma_storage.v

TIMESTAMP ?= $(shell date +"%Y%m%d_%H%M%S")
TIMESTAMP := $(TIMESTAMP)
TRIAL_DIR := $(CURDIR)/runs/trial_$(TIMESTAMP)
SYNTH_SCRIPT := $(TRIAL_DIR)/synth.ys
OUT_JSON := $(TRIAL_DIR)/$(TOP_MODULE).json

MNIST_ENV := LAYER=MNIST MNIST_ALPHA=0.5 STRIDE=1

.PHONY: all bit clean gen_rtl synth hier_stat pnr sim

all: hier_stat pnr

gen_rtl:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && export $(GATEMATE_CONFIG) $(GATEMATE_EXTRA) TOPLEVEL=$(TOP_MODULE) REGMAP_DIR=$(TEST_DIR) VH_PATH=$(BUILD_DIR) \
		HDL_PATH=$(ROOT_DIR)/hdl PYTHONPATH=$(ROOT_DIR)/src && \
		$(PYTHON) -m open_eye.generator $(TEST_DIR) $(BUILD_DIR) $(BUILD_DIR) && \
		$(PYTHON) -m open_eye.vh_file_creator

$(SYNTH_SCRIPT): gen_rtl
	@mkdir -p $(TRIAL_DIR)
	@cp gatemate.mk $(BUILD_DIR)/*.vh $(TRIAL_DIR)/
	@for f in $(VERILOG_SRCS); do echo "read_verilog -D SYNTHESIS -D NO_TRACE -I $(BUILD_DIR) $$f"; done > $@
	@echo "hierarchy -check -top $(TOP_MODULE)" >> $@
	@echo "synth_gatemate -top $(TOP_MODULE) -luttree -nomx8" >> $@
	@echo "tee -o $(TRIAL_DIR)/stat.txt stat -top $(TOP_MODULE)" >> $@
	@echo "write_json $(OUT_JSON)" >> $@

# Yosys looks for include files in the current directory first, so it runs in build/.
synth: $(SYNTH_SCRIPT)
	cd $(BUILD_DIR) && $(TOOLS)yosys -q -l $(TRIAL_DIR)/yosys.log -s $(SYNTH_SCRIPT)

hier_stat: synth
	@$(PYTHON) scripts/hier_stat.py $(OUT_JSON) $(TOP_MODULE) > $(TRIAL_DIR)/hierarchy_stat.txt

pnr: synth
	$(TOOLS)nextpnr-himbaechel --device=$(TARGET_FPGA) --json $(OUT_JSON) \
		-o ccf=$(CCF_FILE) -o out=$(TRIAL_DIR)/impl.txt -o allow-unconstrained \
		--freq $(FREQ_MHZ) --seed $(SEED) --router router2 --placer-heap-cell-placement-timeout 0 \
		> $(TRIAL_DIR)/nextpnr.log 2>&1 || (tail -20 $(TRIAL_DIR)/nextpnr.log; exit 1)
	@grep -E "CPE_LT:|CPE_FF:|RAM_HALF:|Max frequency" $(TRIAL_DIR)/nextpnr.log

bit: all
	$(TOOLS)gmpack $(TRIAL_DIR)/impl.txt $(TRIAL_DIR)/$(TOP_MODULE).bit

sim:
	cd $(TEST_DIR) && $(MAKE) run $(GATEMATE_CONFIG) $(MNIST_ENV) $(GATEMATE_EXTRA) PYTHONPATH=$(ROOT_DIR)/src

clean:
	rm -rf runs build
