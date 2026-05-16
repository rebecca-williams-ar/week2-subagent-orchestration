"""
Week 2 CCA-F Exercise: Coordinator–Subagent Orchestration
==========================================================
Demonstrates the multi-agent pattern:
  - Coordinator receives questions and routes to specialist subagents
  - HR subagent handles onboarding, benefits, and employee policy questions
  - Security subagent handles incident response and security policy questions
  - Each subagent has a scoped tool set — cannot access the other's domain
  - Subagent failures escalate to the coordinator, never directly to the user
  - Full audit trail across the entire pipeline
  - Parallel subagent execution via ThreadPoolExecutor (both-route only)
  - Isolated failure handling — one subagent failure does not kill the other
  - All Week 1 security patterns inherited: path traversal, sandbox, backoff, etc.
"""

import os
import json
import time
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from secrets import get_secret

# ---------------------------------------------------------------------------
# SECURITY: Load .env first, then retrieve credentials through secrets.py.
# All secret access is centralized there — to migrate to a real secrets
# manager (GCP, AWS, Vault), only secrets.py needs to change.
# ---------------------------------------------------------------------------
load_dotenv()
API_KEY = get_secret("ANTHROPIC_API_KEY")

# ---------------------------------------------------------------------------
# SECURITY: Shared sandbox — both subagents read from the same knowledge base.
# Path is resolved relative to this file, not the working directory.
# ---------------------------------------------------------------------------
SANDBOX_DIR = (Path(__file__).parent.parent / "week1-tool-use-loop" / "allowed_files").resolve()

# ---------------------------------------------------------------------------
# LIMITS
# ---------------------------------------------------------------------------
MAX_ITERATIONS = 8
MAX_TOOL_FAILURES = 3
API_MAX_RETRIES = 3
API_BACKOFF_BASE = 2

# ---------------------------------------------------------------------------
# AUDIT LOGGING — single log file covers coordinator + all subagents.
# Every entry is tagged with agent_id so you can trace the full pipeline.
# ---------------------------------------------------------------------------
logging.basicConfig(
    filename="audit.log",
    level=logging.INFO,
    format="%(asctime)s UTC | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("acme_pipeline")


def audit(agent_id: str, event: str, detail: dict) -> None:
    logger.info("%s | %s | %s", agent_id, event, json.dumps(detail))


# ---------------------------------------------------------------------------
# SECURITY: Path resolution shared by all subagents.
# ---------------------------------------------------------------------------
def _resolve_safe_path(filename: str) -> Path | None:
    safe_name = Path(filename).name
    candidate = (SANDBOX_DIR / safe_name).resolve()
    if not str(candidate).startswith(str(SANDBOX_DIR)):
        return None
    return candidate


# ---------------------------------------------------------------------------
# TOOL IMPLEMENTATIONS — shared, stateless, pure functions.
# ---------------------------------------------------------------------------
def tool_list_files(agent_id: str) -> str:
    files = [f.name for f in SANDBOX_DIR.iterdir() if f.is_file()]
    audit(agent_id, "TOOL_CALL", {"tool": "list_files", "count": len(files)})
    return "Available files:\n" + "\n".join(f"- {f}" for f in sorted(files))


def tool_read_file(agent_id: str, filename: str) -> str:
    if not isinstance(filename, str) or not filename.strip():
        return "Error: filename must be a non-empty string."
    path = _resolve_safe_path(filename)
    if path is None:
        return "Error: access denied."
    if not path.exists():
        return f"Error: '{filename}' not found."
    content = path.read_text(encoding="utf-8")
    audit(agent_id, "TOOL_CALL", {"tool": "read_file", "filename": filename, "bytes": len(content)})
    return content


def tool_search_file(agent_id: str, filename: str, keyword: str) -> str:
    if not isinstance(filename, str) or not filename.strip():
        return "Error: filename must be a non-empty string."
    if not isinstance(keyword, str) or not keyword.strip():
        return "Error: keyword must be a non-empty string."
    if len(keyword) > 200:
        return "Error: keyword too long."
    path = _resolve_safe_path(filename)
    if path is None:
        return "Error: access denied."
    if not path.exists():
        return f"Error: '{filename}' not found."
    lines = path.read_text(encoding="utf-8").splitlines()
    matches = [f"Line {i+1}: {line}" for i, line in enumerate(lines) if keyword.lower() in line.lower()]
    audit(agent_id, "TOOL_CALL", {"tool": "search_file", "filename": filename, "keyword": keyword, "matches": len(matches)})
    if not matches:
        return f"No matches for '{keyword}' in {filename}."
    return f"{len(matches)} match(es):\n" + "\n".join(matches)


# ---------------------------------------------------------------------------
# TOOL DEFINITIONS — scoped per subagent.
# HR agent only sees HR-relevant files; Security agent only sees security files.
# Same tool names, different descriptions that steer Claude's behavior.
# ---------------------------------------------------------------------------
HR_TOOLS = [
    {
        "name": "list_files",
        "description": "List available HR knowledge base files. Call this first.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "read_file",
        "description": "Read an HR policy or guide file. Use list_files first.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Exact filename to read."}
            },
            "required": ["filename"],
        },
    },
    {
        "name": "search_file",
        "description": "Search for a keyword in an HR file (case-insensitive line match).",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"},
                "keyword": {"type": "string"},
            },
            "required": ["filename", "keyword"],
        },
    },
]

SECURITY_TOOLS = [
    {
        "name": "list_files",
        "description": "List available security knowledge base files. Call this first.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "read_file",
        "description": "Read a security policy or playbook file. Use list_files first.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Exact filename to read."}
            },
            "required": ["filename"],
        },
    },
    {
        "name": "search_file",
        "description": "Search for a keyword in a security file (case-insensitive line match).",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"},
                "keyword": {"type": "string"},
            },
            "required": ["filename", "keyword"],
        },
    },
]

# ---------------------------------------------------------------------------
# SYSTEM PROMPTS — each subagent has a focused identity and scope.
# ---------------------------------------------------------------------------
HR_SYSTEM_PROMPT = (
    "You are the ACME Corp HR specialist. "
    "You answer questions about onboarding, benefits, IT setup, and employee procedures. "
    "Use your tools to find answers in the knowledge base. "
    "Answer only from the files — do not use outside knowledge. "
    "Be concise and direct. If the answer is not in the files, say so clearly."
)

SECURITY_SYSTEM_PROMPT = (
    "You are the ACME Corp Security specialist. "
    "You answer questions about security policy, incident response, and threat handling. "
    "Use your tools to find answers in the knowledge base. "
    "Answer only from the files — do not use outside knowledge. "
    "Be precise and cite specific policy sections where relevant."
)

COORDINATOR_SYSTEM_PROMPT = (
    "You are the ACME Corp assistant coordinator. "
    "Your job is to classify incoming questions and decide which specialist should handle them. "
    "Respond with a JSON object in exactly this format:\n"
    '{"agent": "hr", "reason": "one sentence explanation"}\n'
    "or\n"
    '{"agent": "security", "reason": "one sentence explanation"}\n'
    "or\n"
    '{"agent": "both", "reason": "one sentence explanation"}\n\n'
    "Use 'hr' for onboarding, benefits, IT setup, and general employee questions.\n"
    "Use 'security' for incidents, threats, policy violations, and credential questions.\n"
    "Use 'both' only when the question genuinely requires both perspectives.\n"
    "Return only the JSON — no other text."
)


# ---------------------------------------------------------------------------
# API RETRY — identical to Week 1, shared across all agents.
# ---------------------------------------------------------------------------
def call_api_with_retry(client: anthropic.Anthropic, **kwargs) -> anthropic.types.Message:
    for attempt in range(1, API_MAX_RETRIES + 1):
        try:
            return client.messages.create(**kwargs)
        except anthropic.RateLimitError:
            if attempt == API_MAX_RETRIES:
                raise
            wait = API_BACKOFF_BASE ** attempt
            print(f"  [Rate limited] Waiting {wait}s...")
            time.sleep(wait)
        except anthropic.APIConnectionError:
            if attempt == API_MAX_RETRIES:
                raise
            wait = API_BACKOFF_BASE ** attempt
            print(f"  [Connection error] Waiting {wait}s...")
            time.sleep(wait)


# ---------------------------------------------------------------------------
# SUBAGENT RUNNER
# A subagent is just a Claude API loop with a scoped system prompt and tool set.
# This single function runs either the HR or Security subagent depending on
# what's passed in — demonstrating that the pattern is the same regardless of domain.
# ---------------------------------------------------------------------------
def run_subagent(
    client: anthropic.Anthropic,
    agent_id: str,
    system_prompt: str,
    tools: list,
    question: str,
) -> str:
    """
    Run a specialist subagent to completion and return its answer as a string.

    The coordinator calls this function and gets back plain text — it never
    sees the subagent's internal tool calls or iteration count. This is
    encapsulation: the coordinator only knows the result, not the process.
    """
    messages = [{"role": "user", "content": question}]
    failure_count = [0]

    audit(agent_id, "SUBAGENT_START", {"question": question})

    for iteration in range(1, MAX_ITERATIONS + 1):
        if failure_count[0] >= MAX_TOOL_FAILURES:
            audit(agent_id, "SUBAGENT_ESCALATION", {"failures": failure_count[0]})
            return f"[{agent_id.upper()} AGENT ERROR] Too many tool failures — could not complete research."

        print(f"    [{agent_id}] Iteration {iteration}...")

        response = call_api_with_retry(
            client,
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=system_prompt,
            tools=tools,
            messages=messages,
        )

        if response.stop_reason == "end_turn":
            answer = next(
                (block.text for block in response.content if hasattr(block, "text")),
                "(no response)"
            )
            audit(agent_id, "SUBAGENT_END", {"iterations": iteration, "answer_length": len(answer)})
            return answer

        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})
            tool_results = []

            for block in response.content:
                if block.type != "tool_use":
                    continue
                try:
                    if block.name == "list_files":
                        result = tool_list_files(agent_id)
                    elif block.name == "read_file":
                        result = tool_read_file(agent_id, block.input.get("filename", ""))
                    elif block.name == "search_file":
                        result = tool_search_file(agent_id, block.input.get("filename", ""), block.input.get("keyword", ""))
                    else:
                        audit(agent_id, "SECURITY_VIOLATION", {"unknown_tool": block.name})
                        result = f"Error: unknown tool '{block.name}'."
                except Exception as exc:
                    failure_count[0] += 1
                    audit(agent_id, "TOOL_EXCEPTION", {"tool": block.name, "error": str(exc)})
                    result = f"Error: tool '{block.name}' failed unexpectedly: {exc}"

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })

            messages.append({"role": "user", "content": tool_results})
            continue

        audit(agent_id, "SUBAGENT_ERROR", {"unexpected_stop_reason": response.stop_reason})
        return f"[{agent_id.upper()} AGENT ERROR] Unexpected stop: {response.stop_reason}"

    audit(agent_id, "SUBAGENT_ERROR", {"reason": "max_iterations"})
    return f"[{agent_id.upper()} AGENT ERROR] Reached iteration limit without completing."


# ---------------------------------------------------------------------------
# COORDINATOR
# Step 1: Classify the question (which agent?)
# Step 2: Dispatch to one or both subagents
# Step 3: Synthesize results into a single answer
# ---------------------------------------------------------------------------
def run_coordinator(client: anthropic.Anthropic, question: str) -> str:
    audit("coordinator", "QUESTION_RECEIVED", {"question": question})

    # ------------------------------------------------------------------
    # STEP 1: CLASSIFY
    # Ask Claude (no tools, just reasoning) which specialist to route to.
    # ------------------------------------------------------------------
    print("\n[Coordinator] Classifying question...")

    classification_response = call_api_with_retry(
        client,
        model="claude-sonnet-4-6",
        max_tokens=200,
        system=COORDINATOR_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": question}],
    )

    raw = classification_response.content[0].text.strip()

    try:
        routing = json.loads(raw)
        agent = routing.get("agent", "").lower()
        reason = routing.get("reason", "")
        if agent not in {"hr", "security", "both"}:
            raise ValueError(f"Invalid agent value: {agent}")
    except (json.JSONDecodeError, ValueError) as exc:
        audit("coordinator", "ROUTING_ERROR", {"raw": raw, "error": str(exc)})
        return "Sorry — I was unable to classify your question. Please try rephrasing it."

    audit("coordinator", "ROUTING_DECISION", {"agent": agent, "reason": reason})
    print(f"[Coordinator] Routing to: {agent} ({reason})")

    # ------------------------------------------------------------------
    # STEP 2: DISPATCH
    # Run the appropriate subagent(s). When routing to "both", subagents
    # run sequentially here — Week 2 extension would parallelize with threads.
    # ------------------------------------------------------------------
    if agent == "hr":
        print("\n[HR Agent] Starting research...")
        result = run_subagent(client, "hr_agent", HR_SYSTEM_PROMPT, HR_TOOLS, question)
        return result

    if agent == "security":
        print("\n[Security Agent] Starting research...")
        result = run_subagent(client, "security_agent", SECURITY_SYSTEM_PROMPT, SECURITY_TOOLS, question)
        return result

    if agent == "both":
        # ------------------------------------------------------------------
        # PARALLEL DISPATCH
        # Both subagents run concurrently in separate threads. The coordinator
        # waits for both to finish before synthesizing — but neither blocks
        # the other from starting. For I/O-bound work (API calls), threads
        # give true parallelism because the GIL is released during network waits.
        #
        # SECURITY: Each subagent has its own local state (messages list,
        # failure_count). No shared mutable state between threads — no locks needed.
        #
        # RESILIENCE: Exceptions from one subagent are caught individually.
        # A failing HR agent does not kill the Security agent or vice versa.
        # The coordinator synthesizes with whatever results it has.
        # ------------------------------------------------------------------
        print("\n[Coordinator] Dispatching HR and Security agents in parallel...")
        start = time.time()

        with ThreadPoolExecutor(max_workers=2) as executor:
            hr_future = executor.submit(
                run_subagent, client, "hr_agent", HR_SYSTEM_PROMPT, HR_TOOLS, question
            )
            sec_future = executor.submit(
                run_subagent, client, "security_agent", SECURITY_SYSTEM_PROMPT, SECURITY_TOOLS, question
            )

            # Collect results — catch per-future so one failure doesn't hide the other
            try:
                hr_result = hr_future.result()
            except Exception as exc:
                audit("coordinator", "SUBAGENT_FAILURE", {"agent": "hr", "error": str(exc)})
                hr_result = f"[HR AGENT ERROR] Research failed: {exc}"

            try:
                sec_result = sec_future.result()
            except Exception as exc:
                audit("coordinator", "SUBAGENT_FAILURE", {"agent": "security", "error": str(exc)})
                sec_result = f"[SECURITY AGENT ERROR] Research failed: {exc}"

        elapsed = round(time.time() - start, 1)
        audit("coordinator", "PARALLEL_COMPLETE", {"elapsed_seconds": elapsed})
        print(f"\n[Coordinator] Both agents finished in {elapsed}s. Synthesizing...")

        # ------------------------------------------------------------------
        # STEP 3: SYNTHESIZE
        # Coordinator merges two subagent answers into one coherent response.
        # ------------------------------------------------------------------
        synthesis_prompt = (
            f"A user asked: {question}\n\n"
            f"HR specialist answered:\n{hr_result}\n\n"
            f"Security specialist answered:\n{sec_result}\n\n"
            "Combine these into a single, clear, well-organized response. "
            "Do not invent any information not present in the two answers above."
        )
        synthesis_response = call_api_with_retry(
            client,
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system="You are a senior ACME Corp assistant. Synthesize specialist answers clearly and concisely.",
            messages=[{"role": "user", "content": synthesis_prompt}],
        )
        final = synthesis_response.content[0].text.strip()
        audit("coordinator", "SYNTHESIS_COMPLETE", {"answer_length": len(final)})
        return final

    return "Error: unhandled routing state."


# ---------------------------------------------------------------------------
# ENTRY POINT — multi-turn conversation loop (same pattern as Week 1)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    client = anthropic.Anthropic(api_key=API_KEY)

    print("ACME Corp Assistant (Multi-Agent)")
    print("Type your question, or 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            print("Session ended.")
            break

        print(f"\n{'='*60}")
        answer = run_coordinator(client, user_input)
        print(f"\nAssistant: {answer}")
        print(f"\n{'='*60}\n")
