"""
Subject classifier: maps a list of questions to high-specificity subject strings.

Uses an OpenAI-compatible chat endpoint (e.g. vLLM serving Qwen3-8B) to produce
structured subject labels suitable for vector library retrieval.

Fallback: if the LLM call fails, the first 12 words of the question are used.
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.request
from typing import List, Optional

logger = logging.getLogger(__name__)

_CLASSIFY_PROMPT = """\
You are an expert at assigning precise, discriminative subjects to questions.

RULES
1. Subject format: "Domain: problem_type using method"
   Examples:
     "Combinatorics: counting grid arrangements using stars-and-bars"
     "Web Navigation: clicking dropdown menus using element ID matching"
     "Reading Comprehension: yes/no inference from passage using negation detection"
2. Be SPECIFIC enough that two questions with the same subject share the same
   solution strategy. Do NOT use vague labels like "Math" or "Reasoning".
3. Output a valid JSON array of strings, one subject per question, in order.
   No extra text outside the JSON.

QUESTIONS (numbered)
{numbered_questions}

JSON output:"""


class SubjectClassifier:
    """
    Classifies a batch of questions into high-specificity subject strings.

    Parameters
    ----------
    base_url:    OpenAI-compatible endpoint, e.g. "http://localhost:8001/v1"
    model_name:  Model identifier sent to the server.
    api_key:     API key (default "EMPTY" for local vLLM).
    temperature: Sampling temperature (low = deterministic).
    max_tokens:  Maximum tokens for the response.
    timeout:     HTTP timeout in seconds.
    max_retries: Number of retry attempts on failure.
    fallback_words: Words from question to use as subject when LLM fails.
    global_subject: When set, ALL questions get this fixed subject (ablation).
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8001/v1",
        model_name: str = "Qwen3-8B",
        api_key: str = "EMPTY",
        temperature: float = 0.1,
        max_tokens: int = 512,
        timeout: int = 60,
        max_retries: int = 3,
        fallback_words: int = 12,
        global_subject: Optional[str] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.fallback_words = fallback_words
        # Ablation: set to a non-None string to disable subject-conditioning
        self.global_subject = global_subject

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def classify(self, questions: List[str]) -> List[str]:
        """
        Classify a list of questions into subjects.

        Returns a list of the same length as `questions`.
        """
        if not questions:
            return []

        if self.global_subject is not None:
            return [self.global_subject] * len(questions)

        try:
            subjects = self._call_llm(questions)
            if subjects and len(subjects) == len(questions):
                return subjects
        except Exception as exc:
            logger.warning("Subject classification failed: %s", exc)

        # Fallback: truncated question text
        return [self._question_fallback(q) for q in questions]

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _call_llm(self, questions: List[str]) -> List[str]:
        numbered = "\n".join(f"{i+1}. {q[:300]}" for i, q in enumerate(questions))
        prompt = _CLASSIFY_PROMPT.format(numbered_questions=numbered)

        payload = json.dumps({
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        url = f"{self.base_url}/chat/completions"

        for attempt in range(self.max_retries):
            try:
                req = urllib.request.Request(url, data=payload, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    content = body["choices"][0]["message"]["content"].strip()
                    return self._parse_json_list(content, len(questions))
            except Exception as exc:
                if attempt < self.max_retries - 1:
                    time.sleep(1.0 * (attempt + 1))
                else:
                    raise exc

        return []

    @staticmethod
    def _parse_json_list(text: str, expected_len: int) -> List[str]:
        # Strip markdown code fences if present
        text = re.sub(r"^```[a-z]*\n?", "", text, flags=re.MULTILINE)
        text = re.sub(r"\n?```$", "", text, flags=re.MULTILINE)
        text = text.strip()

        # Find the first JSON array in the text
        match = re.search(r"\[.*?\]", text, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list) and len(parsed) == expected_len:
                return [str(s) for s in parsed]

        raise ValueError(f"Could not parse subject list from: {text[:200]}")

    def _question_fallback(self, question: str) -> str:
        words = question.split()
        return " ".join(words[: self.fallback_words])
