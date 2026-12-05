#!/usr/bin/env python3
"""Validate persisted sessions, Codex rollouts, and ATIF token accounting."""

try:
    from scripts.token_accounting_validation import main
except ModuleNotFoundError:
    from token_accounting_validation import main

if __name__ == "__main__":
    main()
