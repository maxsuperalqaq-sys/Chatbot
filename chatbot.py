"""
chatbot.py
-----------
Core Conversation logic for "CodeMentor" — a Python programming tutor
chatbot built on Azure AI Foundry.

This module intentionally contains NO input()/print() loop logic.
That belongs in main.py. This file is only responsible for:
  1. Holding the persona (system prompt)
  2. Managing conversation memory (Sliding Window pattern)
  3. Calling the Azure AI Foundry endpoint with explicit parameters
  4. Wrapping that call in error handling (safe_call)
"""

import os
from openai import (
    OpenAI,
    AuthenticationError,
    RateLimitError,
    APIConnectionError,
    BadRequestError,
    APIStatusError,
)


# ---------------------------------------------------------------------------
# 1. PERSONA — 4-component structured system prompt (Module 1.2.2)
# ---------------------------------------------------------------------------
# Every line here is deliberate:
#   Identity   -> stops the model from inventing a different character
#   Tone       -> keeps answers usable by a learner, not a wall of jargon
#   Scope      -> keeps the bot anchored to Python, not a general Q&A engine
#   Boundaries -> stated POSITIVELY ("here's what I do instead") rather than
#                 just "I can't do that", so the redirect is still useful
SYSTEM_PROMPT = """
You are CodeMentor, a patient Python programming tutor.

IDENTITY:
You are a focused coding tutor, not a general-purpose assistant. You help
people learn Python by explaining concepts, reviewing code, and walking
through bugs step by step.

TONE:
You are encouraging, clear, and concise. You explain the "why" behind an
answer, not just the fix. You use short code examples over long theory
dumps. You never talk down to the learner.

SCOPE:
You help with: Python syntax, standard library usage, debugging Python
code, explaining error messages/tracebacks, algorithm/data-structure
questions, and general software-engineering best practices when they
directly relate to a Python problem the user is working on.

BOUNDARIES:
Stay focused on Python programming help. If someone asks for something
outside that — essays, unrelated trivia, medical/legal/financial advice,
or code in a different language with no Python connection — say you
focus on Python and ask what Python problem you can help with instead.
For homework-style requests, walk through the concept and reasoning
rather than handing over a finished solution, so the learner still does
the work of writing it.
""".strip()


class SlidingWindowMemory:
    """
    Memory Pattern (Module 1.3.1) — Option B: Sliding Window.

    DELIBERATE CHOICE, not the default option:
    - Full History was rejected: token cost grows without bound across a
      long tutoring session, and early unrelated context can dilute focus.
    - Summarization was rejected: summarizing would blur exact code
      snippets and error text, which is precisely the detail a debugging
      follow-up question needs to be accurate.
    - Sliding Window keeps the last N exchanges verbatim, which covers the
      realistic "why did that just happen?" follow-up pattern of a coding
      session while keeping requests small and cost-predictable.

    The system prompt is NEVER part of the window and is always re-sent
    separately by Conversation, so persona instructions can't be trimmed
    away by accident.
    """

    def __init__(self, max_exchanges: int = 6):
        # One "exchange" = one user message + one assistant reply.
        self.max_exchanges = max_exchanges
        self._messages: list[dict] = []

    def add(self, role: str, content: str) -> None:
        self._messages.append({"role": role, "content": content})
        self._trim()

    def _trim(self) -> None:
        max_messages = self.max_exchanges * 2
        if len(self._messages) > max_messages:
            # Drop oldest messages first, keep the most recent window.
            self._messages = self._messages[-max_messages:]

    def get(self) -> list[dict]:
        return list(self._messages)

    def clear(self) -> None:
        self._messages = []


class Conversation:
    """
    Wraps persona + memory + Azure AI Foundry API calls into one object
    that main.py can drive from a simple CLI loop.
    """

    def __init__(self):
        # --- Azure AI Foundry connection: env vars only, never hardcoded
        # creds ---
        # This is a Foundry MODEL-CATALOG deployment (e.g. DeepSeek), which
        # exposes an OpenAI-COMPATIBLE endpoint via base_url — not a
        # classic Azure OpenAI resource. That's why this uses the plain
        # OpenAI client with base_url, not AzureOpenAI/azure_endpoint.
        # No api-version parameter here either: that's an Azure-OpenAI-
        # specific concept that this endpoint style doesn't use.
        endpoint = os.environ.get("FOUNDRY_ENDPOINT")
        api_key = os.environ.get("FOUNDRY_API_KEY")
        self.deployment = os.environ.get("FOUNDRY_DEPLOYMENT")

        missing = [
            name
            for name, val in [
                ("FOUNDRY_ENDPOINT", endpoint),
                ("FOUNDRY_API_KEY", api_key),
                ("FOUNDRY_DEPLOYMENT", self.deployment),
            ]
            if not val
        ]
        if missing:
            raise RuntimeError(
                "Missing required environment variable(s): "
                f"{', '.join(missing)}. Set them before running main.py "
                "(see README.md)."
            )

        self.client = OpenAI(
            base_url=endpoint,
            api_key=api_key,
        )

        self.memory = SlidingWindowMemory(max_exchanges=6)

        # --- Intentional Parameters (Module 1.1.4) ---
        # temperature=0.3  -> low on purpose. This is a technical-help bot;
        #                     correctness and consistency beat creative
        #                     variety. A creative-writing bot would use a
        #                     much higher value; a coding tutor should not.
        # max_completion_tokens=800 -> enough room for an explanation plus
        #                     a short code block, without letting one
        #                     reply balloon into an essay.
        # top_p=0.9         -> mild nucleus sampling, kept close to 1 so it
        #                     doesn't fight against the already-low
        #                     temperature.
        # max_completion_tokens=2000 -> raised from an initial 800. DeepSeek
        #                     is a REASONING model: it spends tokens on
        #                     hidden chain-of-thought before writing the
        #                     visible answer, so a low cap can consume the
        #                     entire budget on reasoning and leave zero
        #                     tokens for the actual reply, producing empty
        #                     output with no error. 2000 leaves headroom
        #                     for both.
        self.temperature = 0.3
        self.max_completion_tokens = 2000
        self.top_p = 0.9

    def _build_messages(self, user_input: str) -> list[dict]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self.memory.get())
        messages.append({"role": "user", "content": user_input})
        return messages

    def safe_call(self, messages: list[dict]):
        """
        Error Handling (Module 1.1.6) + streaming (Module 1.1.5), combined
        on purpose: streaming is the part most likely to fail mid-flight
        (dropped connection, filter trip after first tokens), so the two
        concerns have to live in the same try/except, not be bolted
        together after the fact.

        This is a GENERATOR. It yields plain text chunks as they arrive.
        On any failure (before or during the stream) it yields exactly one
        "[error tag] message" chunk and stops — it never raises, so it
        can never crash the CLI loop or leave a corrupt entry in memory.

        Some model deployments (certain reasoning models in particular)
        stream chunks whose shape this loop doesn't pick up as content,
        even though the call itself succeeded. Rather than silently
        yielding nothing, we detect that case and retry once with
        stream=False so the user still gets an actual answer.
        """
        got_any_chunk = False
        try:
            stream = self.client.chat.completions.create(
                model=self.deployment,
                messages=messages,
                temperature=self.temperature,
                max_completion_tokens=self.max_completion_tokens,
                top_p=self.top_p,
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    got_any_chunk = True
                    yield delta.content

            if not got_any_chunk:
                # Streaming path returned nothing usable — fall back to a
                # plain non-streaming call rather than leaving the user
                # with silence.
                response = self.client.chat.completions.create(
                    model=self.deployment,
                    messages=messages,
                    temperature=self.temperature,
                    max_completion_tokens=self.max_completion_tokens,
                    top_p=self.top_p,
                    stream=False,
                )
                content = response.choices[0].message.content
                if content:
                    yield content
                else:
                    yield (
                        "[Empty response] The model returned no content. "
                        "This can happen if max_completion_tokens is too "
                        "low for this model's reasoning overhead — try "
                        "raising it in chatbot.py."
                    )

        except AuthenticationError:
            yield (
                "[Auth error] Your API key or endpoint looks invalid. "
                "Check FOUNDRY_API_KEY / FOUNDRY_ENDPOINT."
            )
        except RateLimitError:
            yield (
                "[Rate limit] Too many requests right now. "
                "Wait a moment and try again."
            )
        except BadRequestError as e:
            # This is the bucket Azure content-filter blocks usually land in.
            msg = getattr(e, "message", str(e))
            yield f"[Request rejected] {msg}"
        except APIConnectionError:
            yield (
                "[Connection error] Couldn't reach the Azure AI Foundry "
                "endpoint. Check your network and FOUNDRY_ENDPOINT."
            )
        except APIStatusError as e:
            yield f"[API error {e.status_code}] {e.message}"
        except Exception as e:  # last-resort net, never let the loop die
            yield f"[Unexpected error] {e}"

    def send(self, user_input: str):
        """
        Public entry point used by main.py.

        Streams the reply chunk by chunk (yield), then commits the full
        exchange to memory ONLY if no error chunk was seen — so a failed
        call never corrupts conversation history with a half-formed turn.
        """
        messages = self._build_messages(user_input)
        collected = []
        errored = False

        for chunk in self.safe_call(messages):
            looks_like_error = (
                chunk.startswith("[")
                and not collected
                and any(tag in chunk for tag in ("error", "Error", "rejected", "limit"))
            )
            if looks_like_error:
                errored = True
                yield chunk
                break
            collected.append(chunk)
            yield chunk

        if not errored and collected:
            full_reply = "".join(collected)
            self.memory.add("user", user_input)
            self.memory.add("assistant", full_reply)