# Makefile -- common commands

PY ?= python
export PYTHONPATH := .

.PHONY: help setup demo video eval all clean

help:
	@echo "Targets:"
	@echo "  setup   install dependencies and print asset instructions"
	@echo "  demo    run one text-driven demo"
	@echo "  video   record all demonstration videos"
	@echo "  eval    evaluate text-to-command module, policy and end-to-end pipeline"
	@echo "  all     eval + video"

setup:
	pip install -r requirements.txt
	@echo ""
	@echo "Additional assets required:"
	@echo "  1) clone the expert repository into third_party/go2_rl_gym"
	@echo "  2) download bge-base-zh-v1.5 into models/bge-base-zh"

demo:
	$(PY) src/demo.py --text "以0.8米每秒向前走"

video:
	bash scripts/record_video.sh

eval:
	bash scripts/evaluate.sh

all: eval video

clean:
	rm -rf results/metrics
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
