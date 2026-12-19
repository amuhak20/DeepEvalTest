import os
from openai import OpenAI


class TestCaseAgent:
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def run(self, prompt):
        response = self.client.responses.create(
            model="gpt-4.1-mini",
            instructions="Generate concise, accurate test cases.",
            input=prompt,
            temperature=0,
        )
        return response.output_text