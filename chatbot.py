"""LangChain + Groq + Tavily logic. No Streamlit code lives here."""

import json
import logging
from datetime import date

import requests
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_tavily import TavilySearch

log = logging.getLogger(__name__)

MODEL_NAME = "groq:openai/gpt-oss-20b"
MAX_TOOL_ROUNDS = 4          # safety limit on search -> answer loops per question
MAX_CONTEXT_MESSAGES = 20    # how many past messages are sent to the model
MAX_TOOL_CHARS = 12000       # cap on search text sent back to the model

AUTH_HINTS = ("invalid api key", "invalid_api_key", "unauthorized", "authentication", "forbidden")
RATE_HINTS = ("rate limit", "rate_limit", "quota", "too many requests")
CONNECTION_HINTS = ("connection", "connecterror", "timed out", "timeout",
                    "name resolution", "network", "unreachable", "getaddrinfo")


class ChatbotError(Exception):
    """An error whose message is safe to show directly to the user."""


def explain_error(exc, service):
    """Turn any exception into a short, friendly message (no tracebacks)."""
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    text = f"{type(exc).__name__} {exc}".lower()
    if status in (401, 403) or any(h in text for h in AUTH_HINTS):
        return f"{service} rejected your API key. Please update it in the sidebar."
    if status == 429 or any(h in text for h in RATE_HINTS):
        return f"{service} rate limit reached. Please wait a moment and try again."
    if any(h in text for h in CONNECTION_HINTS):
        return f"Couldn't reach {service}. Please check your internet connection."
    log.warning("%s error: %r", service, exc)  # details go to the log, not the UI
    return f"{service} returned an error. Please try again."


def validate_keys(groq_key, tavily_key):
    """Check both keys using free 'who am I' style endpoints. Returns (ok, message)."""
    if not groq_key or not tavily_key:
        return False, "Please enter both the Groq and Tavily API keys."
    checks = (
        ("Groq", "https://api.groq.com/openai/v1/models", groq_key),
        ("Tavily", "https://api.tavily.com/usage", tavily_key),
    )
    for name, url, key in checks:
        try:
            r = requests.get(url, headers={"Authorization": f"Bearer {key}"}, timeout=10)
        except requests.exceptions.RequestException:
            return False, f"Couldn't reach {name}. Please check your internet connection."
        if r.status_code in (401, 403):
            return False, f"The {name} API key looks invalid. Please check it and try again."
    return True, "Connected"


def _text(content):
    """Model content is usually a string, but can be a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content or "")


class Chatbot:
    """Wraps the model + Tavily tool and runs the tool-calling loop."""

    def __init__(self, groq_key, tavily_key, max_results=2):
        # Keys are passed in directly, never written to disk or to environment variables.
        self.model = init_chat_model(MODEL_NAME, api_key=groq_key)
        search_tool = TavilySearch(max_results=max_results, tavily_api_key=tavily_key)
        self.tools = {search_tool.name: search_tool}   # name -> tool lookup
        self.model_with_tools = self.model.bind_tools(list(self.tools.values()))

    def _system_prompt(self):
        return (
            "You are a helpful AI Web Search Assistant. "
            f"Today's date is {date.today():%B %d, %Y}. "
            "Answer directly when you already know the answer. Use the web search tool only "
            "when you need current or specific information (news, recent events, prices, "
            "facts you are unsure about). You may search more than once if needed. "
            "If a search fails, say so and answer as best you can. "
            "Write answers in clean Markdown and mention sources when you use search results."
        )

    def _call(self, model, messages):
        try:
            return model.invoke(messages)
        except Exception as exc:
            raise ChatbotError(explain_error(exc, "Groq")) from exc

    def _run_tool(self, call, extras):
        """Execute one tool call and return a ToolMessage with the matching tool_call_id."""
        tool = self.tools.get(call["name"])
        args = call.get("args") or {}
        if tool is None:
            content = f"Error: unknown tool '{call['name']}'."
        else:
            if args.get("query"):
                extras["queries"].append(args["query"])
            try:
                output = tool.invoke(args)
                # langchain-tavily may return {"error": ...} instead of raising
                if isinstance(output, dict) and output.get("error"):
                    err = output["error"]
                    raise err if isinstance(err, Exception) else RuntimeError(str(err))
                if isinstance(output, dict):
                    for r in output.get("results", []):
                        if r.get("url") and all(s["url"] != r["url"] for s in extras["sources"]):
                            extras["sources"].append({"title": r.get("title") or r["url"], "url": r["url"]})
                content = json.dumps(output, default=str, ensure_ascii=False)[:MAX_TOOL_CHARS]
            except Exception as exc:
                msg = explain_error(exc, "Tavily")
                extras["warnings"].append(f"Web search failed: {msg}")
                content = f"The web search failed ({msg}). Tell the user and answer from your own knowledge."
        return ToolMessage(content=content, tool_call_id=call["id"])

    def ask(self, history):
        """history: list of {"role": "user"|"assistant", "content": str}. Returns a result dict."""
        messages = [SystemMessage(content=self._system_prompt())]
        for m in history[-MAX_CONTEXT_MESSAGES:]:
            if not m.get("content"):
                continue
            cls = HumanMessage if m["role"] == "user" else AIMessage
            messages.append(cls(content=m["content"]))

        extras = {"sources": [], "queries": [], "warnings": []}
        final = None
        for _ in range(MAX_TOOL_ROUNDS):
            ai = self._call(self.model_with_tools, messages)
            messages.append(ai)
            if not ai.tool_calls:          # model answered without (more) tools
                final = ai
                break
            for call in ai.tool_calls:     # supports several tool calls at once
                messages.append(self._run_tool(call, extras))
        if final is None:                  # hit the loop limit: force a plain answer
            final = self._call(self.model, messages)

        content = _text(final.content).strip() or "Sorry, I couldn't generate a response."
        return {"content": content, **extras}
