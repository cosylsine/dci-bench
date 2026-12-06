.PHONY: test status report

PY ?= /mnt/afs/250010100/miniconda/envs/dci-bench/bin/python

test:
	$(PY) -m pytest -q

status:
	$(PY) -m dci_bench --status --split test

report:
	$(PY) -m dci_bench --report --split test
