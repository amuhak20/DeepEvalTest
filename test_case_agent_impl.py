class TestCaseAgent:
    def run(self, prompt):
        return (
            "1. Password shorter than 8 characters; "
            "2. Password longer than 50 characters; "
            "3. Password containing unsupported characters"
        )
