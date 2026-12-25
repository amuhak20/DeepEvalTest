import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    
)
from chatbot import answer, POLICIES

JUDGE = "gpt-4o-mini"  # OpenAI model DeepEval uses to score the outputs

TEST_QUESTIONS = [
    {
        "question": "What is the refund window?",
        "expected": "Refunds are available within 30 days with the original receipt.",
    },
    {
        "question": "How big can my checked bag be?",
        "expected": "Checked bags can weigh up to 23 kg.",
    },
    {
        "question": "When does online check-in open?",
        "expected": "Online check-in opens 48 hours before departure.",
    },
]

@pytest.mark.parametrize("case", TEST_QUESTIONS, ids=lambda c: c["question"])
def test_chatbot_response_quality(case):
    result = answer(case["question"])

    test_case = LLMTestCase(
        input=case["question"],
        actual_output=result["answer"],
        expected_output=case["expected"],
        retrieval_context=result["retrieval_context"],
        context=result["retrieval_context"],  # used by the hallucination metric
    )

    metrics = [
        AnswerRelevancyMetric(threshold=0.7, model=JUDGE),
        FaithfulnessMetric(threshold=0.7, model=JUDGE),
        HallucinationMetric(threshold=0.7, model=JUDGE),
        ContextualPrecisionMetric(threshold=0.7, model=JUDGE),
        ContextualRecallMetric(threshold=0.7, model=JUDGE),
    ]
    assert_test(test_case, metrics)