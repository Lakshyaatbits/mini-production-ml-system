.PHONY: install data train evaluate monitor leakage robustness benchmark test serve report all
install:    ; pip install -r requirements-dev.txt
data:       ; python -m src.fetch_data
train:      ; python -m src.train
evaluate:   ; python -m src.evaluate
monitor:    ; python -m src.monitoring
leakage:    ; python -m src.leakage_experiment
robustness: ; python -m src.robustness
benchmark:  ; python -m src.benchmark --mode all
test:       ; python -m pytest -q
serve:      ; uvicorn src.serving.app:app --port 8000
report:     ; python -m src.build_report --repo-url $(REPO_URL)
all: data train evaluate monitor leakage robustness benchmark test
