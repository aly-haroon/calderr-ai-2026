# Week 1: prompts, memory and a first agent

| File | What it does |
|---|---|
| `lab1_1.py` | Chatbot that keeps the conversation history |
| `lab1_2.py` | Agent that picks between a calculator, a small fact lookup and a plain answer |
| `lab1_3.py` | Runs the same summarising task with five different prompts to compare them |
| `project_1_i_a.py` | CalderBot, a football chatbot with history and token counts |
| `research_assistant.py` | Streamlit app that plans, researches and writes a report |
| `test_groq.py` | Checks that the API key works |

## Running

```bash
pip install -r requirements.txt
python project_1_i_a.py
streamlit run research_assistant.py
```

CalderBot commands: `/history`, `/clear`, `/exit`.

## Limits

- The research assistant doesn't search the web. Its findings come from the model's own knowledge, and
  the model gives itself the confidence scores, so check anything important.
- `lab1_2.py` runs the model's maths with Python's `eval`. That's fine for a lab on your own machine
  and unsafe anywhere else.
