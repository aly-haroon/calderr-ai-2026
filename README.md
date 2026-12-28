# CalderR agentic AI internship, 2026

Labs and projects from the first three weeks of my Agentic AI Engineering internship at CalderR.
Everything is in Python and uses Llama 3.3 70B through the Groq API.

| Project | What it does | Code |
|---|---|---|
| Data analysis agent | Upload a CSV and ask a question. It writes pandas code, runs it with restrictions, and returns a chart and a report. | [week-2](week-2) |
| Personal knowledge base | Command-line tool that answers questions from your own PDF, text and Markdown files, and names the files it used. | [week-3/project_personal_kb](week-3/project_personal_kb) |
| Research assistant | Splits a question into subtopics, looks at each one, and writes a report in a Streamlit app. | [week-1/research_assistant.py](week-1/research_assistant.py) |
| CalderBot | Football chatbot for the terminal that remembers the conversation. | [week-1/project_1_i_a.py](week-1/project_1_i_a.py) |

The smaller labs are listed in each week's README:

- [Week 1](week-1): prompts, chat history and a first tool-using agent
- [Week 2](week-2): structured output, tool calling, retries and fallbacks
- [Week 3](week-3): semantic search and retrieval-augmented generation (RAG)

## Setup

You need Python 3.11 or newer and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/aly-haroon/calderr-ai-2026.git
cd calderr-ai-2026
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
cp .env.example .env            # then put your key in .env
```

Each week has its own `requirements.txt`.
