import pytest
import os
from deepeval import evaluate
from deepeval.test_case import ConversationalTestCase, LLMTestCase, Turn
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ConversationCompletenessMetric,
)
from chatbot import answer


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
    result = evaluate(test_cases=[test_case], metrics=metrics)
    assert result.test_results[0].success


def test_chatbot_conversation_completeness():
    turns = []

    for case in TEST_QUESTIONS:
        response = answer(case["question"])
        turns.append(Turn(role="user", content=case["question"]))
        turns.append(
            Turn(
                role="assistant",
                content=response["answer"],
                retrieval_context=response["retrieval_context"],
            )
        )

    test_case = ConversationalTestCase(turns=turns)
    metric = ConversationCompletenessMetric(threshold=0.7, model=JUDGE)
    result = evaluate(test_cases=[test_case], metrics=[metric])

    assert result.test_results[0].success