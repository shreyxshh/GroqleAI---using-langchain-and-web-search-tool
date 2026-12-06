# AI Web Search Chatbot

Streamlit chatbot built with LangChain, Groq (`openai/gpt-oss-20b`) and Tavily web search.
The model decides on its own when a web search is needed.

## Setup (Windows, PowerShell)
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env    # optional: add your keys here
streamlit run app.py
```
Or skip `.env` and paste your keys into the sidebar, then click **Save & Connect**.
Keys typed in the UI live only in session memory and are never written to disk.

## How the files fit together
- `app.py`: the Streamlit UI (sidebar, chat area). Calls the other two modules.
- `chatbot.py`: LangChain logic. `Chatbot.ask()` sends the chat to the model, runs any
  Tavily tool calls, returns each result with the right `tool_call_id`, and gives back the final answer.
- `history_manager.py`: create / rename / delete / clear conversations in `chat_history.json`.
- `.streamlit/config.toml`: dark theme. `.env`: optional keys (git-ignored).
