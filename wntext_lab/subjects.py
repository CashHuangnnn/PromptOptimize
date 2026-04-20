from __future__ import annotations

import json
from typing import List, Optional

from .utils import short_subject


SUBJECT_PROMPT = """You are assigning precise subjects for retrieval and adaptation.

Each subject should be specific enough to separate distinct solution patterns.
Prefer a format like:
"Domain: problem type using method"

Return a JSON list with one subject per question.
"""


class SubjectClassifier:
    def __init__(self, backend):
        self.backend = backend

    def classify(self, questions: List[str]) -> List[str]:
        prompt = [SUBJECT_PROMPT, "Questions:"]
        for idx, question in enumerate(questions, start=1):
            prompt.append(f"{idx}. {question}")
        prompt.append(f'Return exactly {len(questions)} items as JSON: ["subject 1", "subject 2"]')
        response = self.backend.generate_single("\n".join(prompt), max_new_tokens=256, temperature=0.1)
        if response:
            try:
                start = response.find("[")
                end = response.rfind("]") + 1
                if start >= 0 and end > start:
                    parsed = json.loads(response[start:end])
                    if isinstance(parsed, list) and len(parsed) == len(questions):
                        return [str(item).strip() for item in parsed]
            except Exception:
                pass
        return [short_subject(question) for question in questions]
