# Build Easy2Sound and stage a platform-specific bundle in ../release.
CARGO   = cargo
COPY    = cp -f
TARGET  = target/release
OUTDIR  = ../release

ifeq ($(OS),Windows_NT)
PLATFORM     = windows
EXE_EXT      = .exe
START_SCRIPT = start_e2s_studio.bat
else
HOST_OS := $(shell uname -s 2>/dev/null)
ifeq ($(HOST_OS),Darwin)
PLATFORM     = macos
EXE_EXT      =
START_SCRIPT = start_e2s_studio.sh
else ifeq ($(HOST_OS),Linux)
PLATFORM     = linux
EXE_EXT      =
START_SCRIPT = start_e2s_studio.sh
else
$(error Unsupported host OS '$(HOST_OS)'. Supported: Windows, Linux, macOS)
endif
endif

BIN_ARPABET      = english_dict_lookup$(EXE_EXT)
BIN_CH_DDY       = ch-ddy-ysq$(EXE_EXT)
BIN_IPA          = ipa-ysq$(EXE_EXT)
BIN_JP_DDY       = jp-ddy-ysq$(EXE_EXT)
BIN_XSAMPA_ZH    = zh-xsampa-ysq$(EXE_EXT)
BIN_XSAMPA_YUE   = yue-xsampa-ysq$(EXE_EXT)
BIN_XSAMPA_JA    = ja-xsampa-ysq$(EXE_EXT)
BIN_XSAMPA_EN    = en-xsampa-ysq$(EXE_EXT)
BIN_RESAMPLER    = resampler$(EXE_EXT)
BIN_E2S          = e2s$(EXE_EXT)
BIN_READ_E2S     = read_e2s$(EXE_EXT)
BIN_READ_MUE2S   = read_mue2s$(EXE_EXT)
BIN_UST2E2S      = ust2e2s$(EXE_EXT)
BIN_MIDI2E2S     = midi2e2s$(EXE_EXT)
BIN_OTO2ROMA     = oto_hira2roma$(EXE_EXT)
BIN_WAVTOOL      = wavtool$(EXE_EXT)
BIN_MAKE_LAB     = make_lab$(EXE_EXT)
BIN_OTO2TG       = oto2textgrid$(EXE_EXT)

DIR_E2S          = easy2sound
DIR_ARPABET      = arpabet
DIR_CH_DDY       = ch-ddy-ysq
DIR_IPA          = ipa-ysq-pack
DIR_JP_DDY       = jp-ddy-ysq
DIR_XSAMPA       = xsampa-ysq
DIR_RESAMPLER    = resampler_cilent

.PHONY: all release-dirs clean easy2sound arpabet ch-ddy ipa jp-ddy xsampa resampler studio phonemers

all: easy2sound studio phonemers resampler

release-dirs:
	mkdir -p $(OUTDIR)/Phonemers $(OUTDIR)/Resamplers $(OUTDIR)/Singers $(OUTDIR)/lang

easy2sound: release-dirs
	cd $(DIR_E2S) && $(CARGO) build --release
	$(COPY) $(DIR_E2S)/$(TARGET)/$(BIN_E2S) $(OUTDIR)/
	$(COPY) $(DIR_E2S)/$(TARGET)/$(BIN_READ_E2S) $(OUTDIR)/
	$(COPY) $(DIR_E2S)/$(TARGET)/$(BIN_READ_MUE2S) $(OUTDIR)/
	$(COPY) $(DIR_E2S)/$(TARGET)/$(BIN_UST2E2S) $(OUTDIR)/
	$(COPY) $(DIR_E2S)/$(TARGET)/$(BIN_MIDI2E2S) $(OUTDIR)/
	$(COPY) $(DIR_E2S)/$(TARGET)/$(BIN_OTO2ROMA) $(OUTDIR)/
	$(COPY) $(DIR_E2S)/$(TARGET)/$(BIN_WAVTOOL) $(OUTDIR)/
	$(COPY) $(DIR_E2S)/$(TARGET)/$(BIN_MAKE_LAB) $(OUTDIR)/
	$(COPY) $(DIR_E2S)/$(TARGET)/$(BIN_OTO2TG) $(OUTDIR)/

studio: release-dirs
	cd e2s_studio && $(CARGO) build --release
	$(COPY) e2s_studio/$(TARGET)/e2s_studio$(EXE_EXT) $(OUTDIR)/
	$(COPY) $(START_SCRIPT) $(OUTDIR)/
	$(COPY) e2s_studio/lang/*.json $(OUTDIR)/lang/
ifneq ($(PLATFORM),windows)
	chmod +x $(OUTDIR)/$(START_SCRIPT)
endif

phonemers: release-dirs arpabet ch-ddy ipa jp-ddy xsampa
	$(COPY) $(DIR_ARPABET)/$(TARGET)/$(BIN_ARPABET) $(OUTDIR)/Phonemers/
	$(COPY) $(DIR_ARPABET)/cmudict_SPHINX_40.txt $(OUTDIR)/Phonemers/
	$(COPY) $(DIR_CH_DDY)/$(TARGET)/$(BIN_CH_DDY) $(OUTDIR)/Phonemers/
	$(COPY) $(DIR_IPA)/$(TARGET)/$(BIN_IPA) $(OUTDIR)/Phonemers/
	$(COPY) $(DIR_JP_DDY)/$(TARGET)/$(BIN_JP_DDY) $(OUTDIR)/Phonemers/
	$(COPY) $(DIR_XSAMPA)/$(TARGET)/$(BIN_XSAMPA_ZH) $(OUTDIR)/Phonemers/
	$(COPY) $(DIR_XSAMPA)/$(TARGET)/$(BIN_XSAMPA_YUE) $(OUTDIR)/Phonemers/
	$(COPY) $(DIR_XSAMPA)/$(TARGET)/$(BIN_XSAMPA_JA) $(OUTDIR)/Phonemers/
	$(COPY) $(DIR_XSAMPA)/$(TARGET)/$(BIN_XSAMPA_EN) $(OUTDIR)/Phonemers/

arpabet:
	cd $(DIR_ARPABET) && $(CARGO) build --release

ch-ddy:
	cd $(DIR_CH_DDY) && $(CARGO) build --release

ipa:
	cd $(DIR_IPA) && $(CARGO) build --release

jp-ddy:
	cd $(DIR_JP_DDY) && $(CARGO) build --release

xsampa:
	cd $(DIR_XSAMPA) && $(CARGO) build --release

resampler: release-dirs
	cd $(DIR_RESAMPLER) && $(CARGO) build --release
	$(COPY) $(DIR_RESAMPLER)/$(TARGET)/$(BIN_RESAMPLER) $(OUTDIR)/Resamplers/

clean:
	cd $(DIR_E2S) && $(CARGO) clean
	cd $(DIR_ARPABET) && $(CARGO) clean
	cd $(DIR_CH_DDY) && $(CARGO) clean
	cd $(DIR_IPA) && $(CARGO) clean
	cd $(DIR_JP_DDY) && $(CARGO) clean
	cd $(DIR_XSAMPA) && $(CARGO) clean
	cd $(DIR_RESAMPLER) && $(CARGO) clean
	cd e2s_studio && $(CARGO) clean
	@echo "Build caches cleaned. release voicebank/model folders were preserved."
