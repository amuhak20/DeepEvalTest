from deepeval.metrics import HallucinationMetric
from deepeval.test_case import LLMTestCase
from deepeval import evaluate

context=["A man with blond-hair, and a brown shirt drinking out of a public water fountain."]

actual_output="A blond drinking water in public."

test_case = LLMTestCase (
    input = "what was the blond doing?",
    actual_output = actual_output,
    context = context
)
metric = HallucinationMetric(threshold=0.8, model="gpt-4o-mini", include_reason=True)
evaluation = evaluate(test_cases=[test_case], metrics=[metric])