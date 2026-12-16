PYTHON ?= python
CNN_CONFIG ?= configs/cnn_base.yaml
export PYTHONPATH := src

.PHONY: data features baseline train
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

train:
	$(PYTHON) -m ecg.train --config "$(CNN_CONFIG)"
