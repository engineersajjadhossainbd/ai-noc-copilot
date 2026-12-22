"""Offline AI copilot for telecom NOC incident triage."""
from .copilot import (RUNBOOKS, NocCopilot, make_incidents, evaluate)
__all__ = ["RUNBOOKS", "NocCopilot", "make_incidents", "evaluate"]
