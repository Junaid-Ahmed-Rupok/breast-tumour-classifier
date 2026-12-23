.PHONY: install train figures app check

install:
	pip install -e ".[train,app,dev]"

train:
	bcdx train

figures:
	bcdx figures

app:
	streamlit run app.py

check:
	ruff check .
	ruff format --check .
	mypy
	pytest --cov
