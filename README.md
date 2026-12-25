# DeepEval Test

A small Python project demonstrating evaluation tests with DeepEval and pytest.

## Setup

Create and activate a virtual environment on Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set your OpenAI and Anthropic API keys for the current PowerShell session:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
$env:ANTHROPIC_API_KEY = "your-api-key"
```

Alternatively, create a `.env.local` file in the project root:

```env
OPENAI_API_KEY=your-api-key
ANTHROPIC_API_KEY=your-api-key
```

Never commit `.env.local` or add API keys to source files. Both `.env` and
`.env.local` are excluded by [.gitignore](.gitignore).

## Run the tests

$deepeval test run test_case_agent.py

## Check results in Confident AI

$deepeval login
$deepeval view

## Evaluations

`test_case_agent.py` uses:

- `AnswerRelevancyMetric` to judge whether the generated test cases address the prompt.
- `FaithfulnessMetric` to check whether the generated test cases are supported by the retrieval context.

The `TestCaseAgent` implementation is kept in `test_case_agent_impl.py` and imported by `test_case_agent.py`.

`test_example.py` uses `GEval` with a correctness criterion and expected output.

These metrics use `gpt-4o-mini` as the LLM judge.
