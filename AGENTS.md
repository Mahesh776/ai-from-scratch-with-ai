# AI from Scratch — Dev Notes

## Commands

```bash
# Run the main entry point
python main.py

# Run tests (when available)
python -m pytest tests/ -v

# Type checking (when configured)
# python -m mypy .

# Linting (when configured)
# python -m ruff check .
```

## Conventions

- Every module has a docstring explaining its purpose.
- Public functions / methods have NumPy-style docstrings.
- Use `snake_case` for functions/variables, `PascalCase` for classes.
- Type hints everywhere; prefer `from __future__ import annotations`.
- Keep each file focused on one responsibility.
- No third-party model implementations — everything built from raw PyTorch.
