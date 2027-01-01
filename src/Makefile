# Makefile for Easy2Sound Rust components
# Builds easy2sound, arpabet, ch-ddy-ysq, ipa-ysq-pack, jp-ddy-ysq, resampler_cilent, server_onnx_rs
# Output binaries are placed in current directory (src/)

CARGO   = cargo
RM      = rm -f
COPY    = cp -f
TARGET  = target/release
OUTDIR  = .

# Binary names
BIN_ARPABET      = english_dict_lookup.exe
BIN_CH_DDY       = ch-ddy-ysq.exe
BIN_IPA          = ipa-ysq.exe
BIN_JP_DDY       = jp-ddy-ysq.exe
BIN_RESAMPLER    = resampler.exe
BIN_SERVER_ONNX  = server_onnx_rs.exe

# Easy2Sound unified suite binaries
BIN_E2S          = e2s.exe
BIN_READ_E2S     = read_e2s.exe
BIN_READ_MUE2S   = read_mue2s.exe
BIN_UST2E2S      = ust2e2s.exe
BIN_MIDI2E2S     = midi2e2s.exe
BIN_OTO2ROMA     = oto_hira2roma.exe
BIN_WAVTOOL      = wavtool.exe
BIN_MAKE_LAB     = make_lab.exe
BIN_OTO2TG       = oto2textgrid.exe
BIN_WEBUI        = webui.exe

# Project directories
DIR_E2S          = easy2sound
DIR_ARPABET      = arpabet
DIR_CH_DDY       = ch-ddy-ysq
DIR_IPA          = ipa-ysq-pack
DIR_JP_DDY       = jp-ddy-ysq
DIR_RESAMPLER    = resampler_cilent
DIR_SERVER_ONNX  = server_onnx_rs
DIR_PYCACHE      = _pycache_

.PHONY: all clean easy2sound arpabet ch-ddy ipa jp-ddy resampler server-onnx studio

all: easy2sound arpabet ch-ddy ipa jp-ddy resampler server-onnx

easy2sound:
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
	$(COPY) $(DIR_E2S)/$(TARGET)/$(BIN_WEBUI) $(OUTDIR)/
	$(COPY) $(DIR_E2S)/$(TARGET)/$(BIN_WEBUI) ../

arpabet:
	cd $(DIR_ARPABET) && $(CARGO) build --release
	$(COPY) $(DIR_ARPABET)/$(TARGET)/$(BIN_ARPABET) $(OUTDIR)/

ch-ddy:
	cd $(DIR_CH_DDY) && $(CARGO) build --release
	$(COPY) $(DIR_CH_DDY)/$(TARGET)/$(BIN_CH_DDY) $(OUTDIR)/

ipa:
	cd $(DIR_IPA) && $(CARGO) build --release
	$(COPY) $(DIR_IPA)/$(TARGET)/$(BIN_IPA) $(OUTDIR)/

jp-ddy:
	cd $(DIR_JP_DDY) && $(CARGO) build --release
	$(COPY) $(DIR_JP_DDY)/$(TARGET)/$(BIN_JP_DDY) $(OUTDIR)/

resampler:
	cd $(DIR_RESAMPLER) && $(CARGO) build --release
	$(COPY) $(DIR_RESAMPLER)/$(TARGET)/$(BIN_RESAMPLER) $(OUTDIR)/

server-onnx:
	cd $(DIR_SERVER_ONNX) && $(CARGO) build --release
	$(COPY) $(DIR_SERVER_ONNX)/$(TARGET)/$(BIN_SERVER_ONNX) $(OUTDIR)/

studio:
	cd e2s_studio && $(CARGO) build --release

clean:
	cd $(DIR_E2S) && $(CARGO) clean
	cd $(DIR_ARPABET) && $(CARGO) clean
	cd $(DIR_CH_DDY) && $(CARGO) clean
	cd $(DIR_IPA) && $(CARGO) clean
	cd $(DIR_JP_DDY) && $(CARGO) clean
	cd $(DIR_RESAMPLER) && $(CARGO) clean
	cd $(DIR_SERVER_ONNX) && $(CARGO) clean
	cd e2s_studio && $(CARGO) clean
	-$(RM) $(OUTDIR)/$(BIN_E2S)
	-$(RM) $(OUTDIR)/$(BIN_READ_E2S)
	-$(RM) $(OUTDIR)/$(BIN_READ_MUE2S)
	-$(RM) $(OUTDIR)/$(BIN_UST2E2S)
	-$(RM) $(OUTDIR)/$(BIN_MIDI2E2S)
	-$(RM) $(OUTDIR)/$(BIN_OTO2ROMA)
	-$(RM) $(OUTDIR)/$(BIN_WAVTOOL)
	-$(RM) $(OUTDIR)/$(BIN_MAKE_LAB)
	-$(RM) $(OUTDIR)/$(BIN_OTO2TG)
	-$(RM) $(OUTDIR)/$(BIN_ARPABET)
	-$(RM) $(OUTDIR)/$(BIN_CH_DDY)
	-$(RM) $(OUTDIR)/$(BIN_IPA)
	-$(RM) $(OUTDIR)/$(BIN_JP_DDY)
	-$(RM) $(OUTDIR)/$(BIN_RESAMPLER)
	-$(RM) $(OUTDIR)/$(BIN_SERVER_ONNX)
	-$(RM) $(OUTDIR)/$(DIR_PYCACHE)
