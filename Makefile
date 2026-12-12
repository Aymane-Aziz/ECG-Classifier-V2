PYTHON ?= python
export PYTHONPATH := src

.PHONY: data features baseline
data:
	$(PYTHON) -m ecg.data.build_beats

features:
	$(PYTHON) -m ecg.feature_table

baseline:
	$(PYTHON) -m ecg.classical_tuning
	$(PYTHON) -m ecg.classical_ablation
	$(PYTHON) -m ecg.classical_calibration
	$(PYTHON) -m ecg.classical_final
	$(PYTHON) -m ecg.classical_test_calibration
