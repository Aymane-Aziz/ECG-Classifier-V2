PYTHON ?= python
export PYTHONPATH := src

.PHONY: data
data:
	$(PYTHON) -m ecg.data.build_beats
