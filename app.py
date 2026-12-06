"""Streamlit UI. Chat logic is in chatbot.py, storage is in history_manager.py."""

import os
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

import history_manager as hm
from chatbot import Chatbot, ChatbotError, validate_keys

load_dotenv()

APP_NAME = "Groqle"
WELCOME = ("Hello! I'm your Groqle. Ask me anything, and I'll search the web "
           "whenever additional information is needed.")
MISSING_KEYS_MSG = "Please configure your Groq and Tavily API keys to start chatting."

st.set_page_config(page_title=APP_NAME, page_icon="🔎", layout="wide")

st.markdown("""
<style>
.block-container { max-width: 860px; padding-top: 2rem; }
/* User messages on the right, AI messages on the left */
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse; text-align: right;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def read_secret(name):
    """Look for a key in environment variables (.env) first, then Streamlit secrets."""
    value = os.getenv(name, "")
    if value:
        return value
    try:
        return str(st.secrets[name])
    except Exception:       # no secrets file or key missing
        return ""


def fmt_time(ts):
    try:
        return datetime.fromisoformat(ts).strftime("%b %d, %H:%M")
    except (TypeError, ValueError):
        return ""


def init_state():
    defaults = {"conv_id": None, "groq_key": "", "tavily_key": "", "configured": False,
                "editing_keys": False, "pending_conv": None, "error": None, "key_source": "session"}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    # First run only: pick up keys from .env / secrets so the user doesn't retype them
    if not st.session_state.get("env_checked"):
        st.session_state.env_checked = True
        g, t = read_secret("GROQ_API_KEY"), read_secret("TAVILY_API_KEY")
        if g and t:
            st.session_state.update(groq_key=g, tavily_key=t, configured=True, key_source="environment")


# ---------------------------------------------------------------- callbacks
def new_chat():
    st.session_state.conv_id = None   # the conversation is created on the first message
    st.session_state.error = None


def open_chat(cid):
    st.session_state.conv_id = cid
    st.session_state.error = None


def delete_chat(cid):
    hm.delete_conversation(cid)
    if st.session_state.conv_id == cid:
        st.session_state.conv_id = None


def rename_chat(cid):
    hm.rename_conversation(cid, st.session_state.get(f"rename_{cid}", ""))


def clear_current_chat():
    hm.clear_messages(st.session_state.conv_id)
    st.session_state.error = None


def edit_keys():
    st.session_state.editing_keys = True


def cancel_edit_keys():
    st.session_state.editing_keys = False


@st.dialog("Clear all conversations?")
def confirm_clear_all():
    st.write("This permanently deletes every saved conversation. This can't be undone.")
    yes, no = st.columns(2)
    if yes.button("Yes, delete all", type="primary", width="stretch"):
        hm.clear_all()
        st.session_state.conv_id = None
        st.rerun()
    if no.button("Cancel", width="stretch"):
        st.rerun()


# ---------------------------------------------------------------- sidebar
def connect_keys():
    """Validate the entered keys and keep them in session state only."""
    g = st.session_state.groq_input.strip() or st.session_state.groq_key or read_secret("GROQ_API_KEY")
    t = st.session_state.tavily_input.strip() or st.session_state.tavily_key or read_secret("TAVILY_API_KEY")
    with st.spinner("Verifying keys…"):
        ok, msg = validate_keys(g, t)
    if not ok:
        st.error(msg)
        return
    st.session_state.update(groq_key=g, tavily_key=t, configured=True, editing_keys=False,
                            key_source="session", error=None)
    st.rerun()


def render_api_section():
    st.markdown("#### 🔑 API Configuration")
    if st.session_state.configured and not st.session_state.editing_keys:
        st.success("🟢 Connected")
        if st.session_state.key_source == "environment":
            st.caption("Using keys from your environment / secrets.")
        st.button("Update API keys", on_click=edit_keys, width="stretch")
        return
    if not st.session_state.configured:
        st.error("🔴 Not connected")
    st.text_input("Groq API Key", type="password", key="groq_input", placeholder="gsk_…")
    st.caption("Required to access the Groq language model. [Get a Groq key](https://console.groq.com/keys)")
    st.text_input("Tavily API Key", type="password", key="tavily_input", placeholder="tvly-…")
    st.caption("Used to perform web searches. [Get a Tavily key](https://app.tavily.com/home)")
    if st.button("Save & Connect", type="primary", width="stretch"):
        connect_keys()
    if st.session_state.editing_keys:
        st.button("Cancel", on_click=cancel_edit_keys, width="stretch")


def render_sidebar():
    with st.sidebar:
        st.markdown("## 🔎 Groqle AI")
        render_api_section()
        st.slider("Tavily max results", 1, 10, 2, key="max_results",
                  help="How many web pages the model can read per search.")
        st.divider()

        st.button("＋ New Chat", on_click=new_chat, type="primary", width="stretch")
        search = st.text_input("Search chats", placeholder="🔍 Search conversations", label_visibility="collapsed")
        convs = hm.list_conversations(search)
        if not convs:
            st.caption("No matching conversations." if search else "No conversations yet.")
        for c in convs:
            cid, active = c["id"], c["id"] == st.session_state.conv_id
            col1, col2 = st.columns([5, 1], vertical_alignment="center")
            title = c["title"] if len(c["title"]) <= 26 else c["title"][:25] + "…"
            col1.button(("▸ " if active else "") + title, key=f"open_{cid}", on_click=open_chat, args=(cid,),
                        type="primary" if active else "secondary", width="stretch", help=c["title"])
            with col2.popover("⋯"):
                st.text_input("Rename", value=c["title"], key=f"rename_{cid}")
                st.button("Save name", key=f"save_{cid}", on_click=rename_chat, args=(cid,))
                st.button("🗑 Delete", key=f"del_{cid}", on_click=delete_chat, args=(cid,))
        if convs and st.button("Clear all history", width="stretch"):
            confirm_clear_all()

        st.divider()
        st.caption("Built with Streamlit · LangChain · Groq (GPT-OSS-20B) · Tavily")


# ---------------------------------------------------------------- main chat area
def render_message(msg):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for w in msg.get("warnings", []):
            st.caption(f"⚠️ {w}")
        if msg.get("queries"):
            st.caption("🔎 Searched: " + " · ".join(msg["queries"]))
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for s in msg["sources"]:
                    st.markdown(f"- [{s['title'].replace('[', '(').replace(']', ')')}]({s['url']})")
        st.caption(fmt_time(msg.get("timestamp")))


def render_chat_area():
    # Declared first so a submitted message is handled before anything is drawn.
    prompt = st.chat_input("Ask anything…", disabled=not st.session_state.configured)
    if prompt is not None:
        prompt = prompt.strip()
        if not prompt:
            st.toast("Please enter a message.")
        else:
            cid = st.session_state.conv_id
            if cid is None or hm.get_conversation(cid) is None:
                cid = hm.create_conversation()
                st.session_state.conv_id = cid
            hm.add_message(cid, "user", prompt)
            st.session_state.update(pending_conv=cid, error=None)
            st.rerun()   # redraw so the user's message shows immediately

    cid = st.session_state.conv_id
    conv = hm.get_conversation(cid) if cid else None
    if cid and conv is None:
        st.session_state.conv_id = cid = None
    messages = conv["messages"] if conv else []

    head, clear_col = st.columns([4, 1], vertical_alignment="center")
    head.subheader(conv["title"] if conv else "New chat")
    if messages:
        clear_col.button("Clear chat", on_click=clear_current_chat, width="stretch")

    if not messages:
        with st.chat_message("assistant"):
            st.markdown(WELCOME)
    for m in messages:
        render_message(m)

    if not st.session_state.configured:
        st.info(MISSING_KEYS_MSG)

    # Answer the newest user message if it is still waiting for a reply
    if st.session_state.pending_conv == cid and messages and messages[-1]["role"] == "user":
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    bot = Chatbot(st.session_state.groq_key, st.session_state.tavily_key,
                                  st.session_state.max_results)
                    history = [{"role": m["role"], "content": m["content"]} for m in messages]
                    reply = bot.ask(history)
                    hm.add_message(cid, "assistant", reply["content"], sources=reply["sources"],
                                   queries=reply["queries"], warnings=reply["warnings"])
                except ChatbotError as e:
                    st.session_state.error = str(e)
                except Exception:
                    st.session_state.error = "Something unexpected went wrong. Please try again."
                finally:
                    st.session_state.pending_conv = None
        st.rerun()

    if st.session_state.error:
        st.error(st.session_state.error)


init_state()
render_sidebar()
render_chat_area()
