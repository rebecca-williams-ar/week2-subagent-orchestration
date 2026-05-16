# Coordinator–Subagent Orchestration

A production-patterned multi-agent system built with the Claude API as part of CCA-F (Claude Certified Architect – Foundations) exam preparation. Extends the Week 1 agentic loop into a full coordinator–specialist architecture.

## What It Demonstrates

- Coordinator pattern: no-tools classification call routes questions to specialist agents
- HR and Security subagents with scoped tool sets — each agent can only access its domain
- Parallel subagent execution via ThreadPoolExecutor for independent tasks
- Sequential execution preserved when data dependency requires it
- Per-agent exception isolation — one failing agent does not cancel the other
- Response synthesis — coordinator merges specialist answers into one coherent response
- Full audit trail tagged by agent ID across the entire pipeline

## Architecture

```
User question
      ↓
  Coordinator (classifies — no tools, pure reasoning)
      ↓
   ┌──┴──┐  parallel dispatch
   ▼     ▼
  HR    Security
 Agent  Agent
   └──┬──┘
      ↓
  Synthesis (coordinator merges results)
      ↓
  Final answer
```

## Security Principles Applied

- All secret access centralized in `secrets.py` — swap to a real secrets manager by changing one file
- Subagent encapsulation — coordinator sees only final answers, never internal tool state
- Shared sandbox with path traversal prevention inherited from Week 1
- Per-future exception handling — isolated failure, minimum blast radius
- Full audit logging tagged per agent across the entire pipeline
- Unknown tool names rejected and logged as security violations

> Credentials are managed via `.env` locally (excluded from version control).
> Production deployments should use GCP Secret Manager or equivalent.
> See `.env.example` for required variables.

## Setup

1. Clone the repo alongside `week1-tool-use-loop` (shares the knowledge base)
2. Copy `.env.example` to `.env` and add your Anthropic API key
3. `pip install -r requirements.txt`
4. `python acme_coordinator.py`

## Stack

- Python 3.12
- Anthropic SDK
- python-dotenv
