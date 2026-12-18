from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric


class TestCaseAgent:
    def run(self, prompt):
        return (
            "1. Password shorter than 8 characters; "
            "2. Password longer than 50 characters; "
            "3. Password containing unsupported characters"
        )


my_agent = TestCaseAgent()


def test_case_agent():
    output = my_agent.run(
        prompt="Generate 3 negative test cases for: login form, max 50 char password"
    )
    test_case = LLMTestCase(
        input="login form, minimum 8 chars and max 50 char password",
        actual_output=output,
        retrieval_context=["AC: password must be 8-50 chars, alphanum + symbol"]
    )
    assert_test(test_case, [
        AnswerRelevancyMetric(threshold=0.8, model="gpt-4o-mini"),
        FaithfulnessMetric(threshold=0.7, model="gpt-4o-mini", include_reason=True)
    ]
    )