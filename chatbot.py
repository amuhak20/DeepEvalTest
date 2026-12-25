import anthropic  # pyright: ignore[reportMissingImports]

client = anthropic.Anthropic()
MODEL = "claude-haiku-5-5"

# Small knowledge base the agent must answer from
POLICIES = {
    "refund": "Refunds are available within 30 days of purchase with the original receipt. "
              "Digital products are non-refundable once downloaded.",
    "baggage": "Each passenger may carry one 7 kg cabin bag and one 23 kg checked bag. "
               "Overweight bags cost an extra fee at check-in.",
    "check_in": "Online check-in opens 48 hours before departure and closes 1 hour before.",
}

def retrieve(question: str) -> list[str]:
    """Naive keyword retrieval: return policy texts whose topic appears in the question."""
    q = question.lower().replace("-", " ").replace("_", " ")
    return [text for topic, text in POLICIES.items() if topic.replace("_", " ") in q or topic in q]

def answer(question: str) -> dict:
    context = retrieve(question) or list(POLICIES.values())
    context_text = "\n".join(f"- {c}" for c in context)

    response = client.messages.create(
        model=MODEL,
        max_tokens=500,
        system=(
            "You are a customer support assistant for an airline and travel company. "
            "Answer ONLY using the policy context provided. If the context does not "
            "contain the answer, say you don't know and suggest contacting support."
        ),
        messages=[{
            "role": "user",
            "content": f"Policy context:\n{context_text}\n\nCustomer question: {question}",
        }],
    )
    return {
        "answer": response.content[0].text,
        "retrieval_context": context,
    }

if __name__ == "__main__":
    result = answer("How many kg can I check in?")
    print(result["answer"])