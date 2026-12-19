from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from test_case_agent_impl import TestCaseAgent


tc_agent = TestCaseAgent()


def test_case_agent():
    output = tc_agent.run(
        prompt="Generate 3 negative test cases for: login form, max 30 char password"
    )
    test_case = LLMTestCase(
        input="login form, minimum 8 chars and max 30 char password",
        actual_output=output,
        retrieval_context=["AC: password must be 8-30 chars, alphanumerical + symbol and should not contain unsupported characters"],
    )
    assert_test(test_case, [
        AnswerRelevancyMetric(threshold=0.8, model="gpt-4o-mini"),
        FaithfulnessMetric(threshold=0.7, model="gpt-4o-mini", include_reason=True)
    ]
    )