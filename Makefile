PYTHON ?= python
export PYTHONPATH := src

.PHONY: data features
data:
	$(PYTHON) -m ecg.data.build_beats

features:
	$(PYTHON) -m ecg.feature_table
