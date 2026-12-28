# Week 2: structured output, tools and a data analysis agent

## Data analysis agent

Upload a CSV and ask a question in plain English. The app asks the model for pandas code, checks it,
runs it, draws a chart and builds a report you can download.

```bash
pip install -r requirements.txt
streamlit run app.py
```

There's a sample file in `sample_data/`. Questions to try:

- What is the total revenue by region?
- Show me the trend of revenue over time.
- Which product category has the highest average unit price?

| File | Job |
|---|---|
| `app.py` | Streamlit page that connects the steps |
| `modules/schema_analyzer.py` | Reads columns, types and missing values |
| `modules/question_parser.py` | Checks the question |
| `modules/code_generator.py` | Asks the model for pandas code |
| `modules/code_executor.py` | Runs the code with restrictions |
| `modules/visualization.py` | Picks a chart type |
| `modules/report_builder.py` | Builds the Markdown report |

### Safety

Generated code is checked for things like file, system and network access before it runs. It then runs
on a copy of the data, with only a short list of Python built-ins and a 15-second limit. This all
happens inside the same Python process, so it's suitable for a demo. For untrusted users it would need
a container or something similar.

## Labs

| File | What it does |
|---|---|
| `lab2_1.py` | Pulls structured fields out of job postings with Pydantic |
| `lab2_2.py` | Agent that calls tools: calculator, date and a mock company database |
| `lab2_3.py` | Tool calls that retry with increasing waits; `agent_log.txt` is a sample log |
| `project_2_i_a.py` | Fills in an internship application form as structured data |
