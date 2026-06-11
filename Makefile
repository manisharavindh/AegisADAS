.PHONY: run test lint clean help

# Default target
help:
	@echo ""
	@echo "  AegisADAS — Makefile Commands"
	@echo "  ─────────────────────────────────────────"
	@echo "  make run       Run the driver monitoring system"
	@echo "  make test      Run all unit tests"
	@echo "  make install   Install Python dependencies"
	@echo "  make clean     Remove log files and __pycache__"
	@echo "  make help      Show this help message"
	@echo ""

# Run the main application
run:
	cd src && python main.py

# Run unit tests
test:
	python tests/test_detectors.py
	python tests/test_fairness.py
	python tests/test_esp32_bridge.py

# Install dependencies
install:
	pip install -r requirements.txt

# Clean generated files
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "Cleaned __pycache__ and .pyc files"
