PY  ?= ~/miniconda3/envs/personal/bin/python
PIP ?= ~/miniconda3/envs/personal/bin/pip

.PHONY: install sample ingest chunk index ask eval api ui test

install:
	$(PIP) install -r requirements.txt

sample:  # offline synthetic filing -> chunk -> index (no network/API needed)
	$(PY) -m src.ingest --sample
	$(PY) -m src.chunk --in data/processed/SAMPLE.jsonl
	$(PY) -m src.index --chunks data/processed/SAMPLE.chunks.jsonl

ingest:  # real 10-K: make ingest TICKER=AAPL UA="you <you@example.com>"
	$(PY) -m src.ingest --ticker $(TICKER) --user-agent "$(UA)"
	$(PY) -m src.chunk --in data/processed/$(TICKER).jsonl
	$(PY) -m src.index --chunks data/processed/$(TICKER).chunks.jsonl

ask:  # make ask Q="What are the main risk factors?"
	$(PY) -m src.pipeline "$(Q)"

eval:
	$(PY) -m src.evaluate

api:
	$(PY) -m uvicorn api.main:app --reload --port 8000

ui:
	$(PY) -m streamlit run app/streamlit_app.py

test:
	$(PY) -m pytest -q
