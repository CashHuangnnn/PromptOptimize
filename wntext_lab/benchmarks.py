from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .schemas import Sample
from .utils import load_jsonl, normalize_ws
PUNCTUATION = ['.</s>', '.\n', '.', ';', '!', ',', '?', '\n', '</s>', '<pad>', ' ', ':', '"', "'", '(', ')', '[', ']', '{', '}', '-', '_', '/', '\\', '*', '&', '^', '%', '$', '#', '@', '~', '`', '|', '<', '>', '=', '+']


def extract_boxed_answer(text: str) -> Optional[str]:
    patterns = [
        r'\\boxed\s*[:\{]\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}',
        r'\\boxed\s*[:\{]\s*([^{}\s][^{}\n]*)',
        r'boxed\s*[:\{]\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}',
        r'boxed\s*[:\{]\s*([^{}\s][^{}\n]*)',
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text or "", re.IGNORECASE)
        if matches:
            return matches[-1].strip()
    return None


def normalize_answer(answer: str) -> str:
    ans = str(answer or "").strip().lower().split("\n")[0]
    for punct in PUNCTUATION:
        ans = ans.replace(punct.lower(), "")
    return ans.strip()


def exactish_match(prediction: str, reference: str) -> bool:
    norm_ref = normalize_answer(reference)
    if not norm_ref:
        return False
    boxed = extract_boxed_answer(prediction)
    if boxed is not None and normalize_answer(boxed) == norm_ref:
        return True
    norm_pred = normalize_answer(prediction)
    if norm_pred == norm_ref:
        return True
    if len(norm_ref) <= 2 and norm_pred and norm_pred[0] == norm_ref[0]:
        return True
    return False


@dataclass
class BenchmarkBundle:
    name: str
    train_samples: List[Sample]
    eval_samples: List[Sample]


class BaseBenchmark:
    name = "base"

    def load(self, **kwargs) -> BenchmarkBundle:
        raise NotImplementedError

    def score_prediction(self, prediction: str, sample: Sample, judge_backend=None) -> bool:
        return exactish_match(prediction, sample.answer)

    def compare_answers(self, answer1: str, answer2: str, sample: Sample, judge_backend=None) -> List[float]:
        score1 = self.score_prediction(answer1, sample, judge_backend=judge_backend)
        score2 = self.score_prediction(answer2, sample, judge_backend=judge_backend)
        if score1 and not score2:
            return [1.0, 0.0]
        if score2 and not score1:
            return [0.0, 1.0]
        return [0.5, 0.5]


class OrbitBenchmark(BaseBenchmark):
    def __init__(self, dataset_name: str, data_root: Optional[str] = None):
        self.dataset_name = dataset_name
        self.data_root = data_root or "./data"
        self.name = dataset_name

    def load(self, max_train: Optional[int] = None, max_eval: Optional[int] = None, **kwargs) -> BenchmarkBundle:
        train_data, eval_data = self._load_pairs()
        if max_train:
            train_data = train_data[:max_train]
        if max_eval:
            eval_data = eval_data[:max_eval]
        train_samples = [
            Sample(sample_id=f"{self.dataset_name}_train_{idx}", question=q, answer=a, wrong_answer=w)
            for idx, (q, a, w) in enumerate(train_data)
        ]
        eval_samples = [
            Sample(sample_id=f"{self.dataset_name}_eval_{idx}", question=q, answer=a, wrong_answer=w)
            for idx, (q, a, w) in enumerate(eval_data)
        ]
        return BenchmarkBundle(name=self.dataset_name, train_samples=train_samples, eval_samples=eval_samples)

    def _load_pairs(self) -> tuple[List[tuple[str, str, str]], List[tuple[str, str, str]]]:
        name = self.dataset_name.lower()
        root = Path(self.data_root)
        if name == "sst2":
            return self._load_sst2(root)
        if name == "sst5":
            return self._load_sst5(root)
        if name == "copa":
            return self._load_copa(root)
        if name == "boolq":
            return self._load_boolq(root)
        if name == "winogrande":
            return self._load_winogrande(root)
        if name == "gsm8k":
            return self._load_gsm8k(root)
        if name == "math500":
            return self._load_math500(root)
        if name == "truthfulqa":
            return self._load_truthfulqa(root)
        raise ValueError(
            f"Unsupported ORBIT-style benchmark '{self.dataset_name}' in the local loader. "
            "Supported: sst2, sst5, copa, boolq, winogrande, gsm8k, math500, truthfulqa."
        )

    def _load_sst2(self, root: Path):
        def process(item: Dict[str, object]):
            text = str(item["text"]).strip()
            label = str(item["label_text"]).strip().lower()
            prompt = (
                "Consider the sentiment expression in this sentence and respond briefly "
                "with 'positive' or 'negative'.\n\n"
                f"{text}\n\nAnswer:"
            )
            return (prompt, "Positive", "Negative") if label == "positive" else (prompt, "Negative", "Positive")

        train = [process(row) for row in load_jsonl(root / "SST" / "sst2" / "train.jsonl")]
        test = [process(row) for row in load_jsonl(root / "SST" / "sst2" / "test.jsonl")]
        return train, test

    def _load_sst5(self, root: Path):
        opposite_map = {
            "positive": "negative",
            "very positive": "very negative",
            "negative": "positive",
            "very negative": "very positive",
            "neutral": "positive",
        }

        def process(item: Dict[str, object]):
            text = str(item["text"]).strip()
            label = str(item["label_text"]).strip()
            prompt = (
                "Determine the sentiment of the following sentence.\n"
                "Choose one label from: very positive, positive, neutral, negative, very negative.\n\n"
                f"Sentence: {text}\n\nAnswer:"
            )
            return (prompt, label, opposite_map.get(label, "negative"))

        train = [process(row) for row in load_jsonl(root / "SST" / "sst5" / "train.jsonl")]
        test = [process(row) for row in load_jsonl(root / "SST" / "sst5" / "test.jsonl")]
        return train, test

    def _load_copa(self, root: Path):
        train_pairs: List[tuple[str, str, str]] = []
        eval_pairs: List[tuple[str, str, str]] = []
        train_path = root / "xcopa" / "train.csv"
        if train_path.exists():
            with open(train_path, "r", encoding="utf-8") as f:
                lines = f.readlines()[1:]
            for line in lines:
                parts = line.strip().split(",")
                if len(parts) < 6:
                    continue
                label, premise, question, choice1, choice2 = parts[0].strip(), parts[2].strip(), parts[3].strip(), parts[4].strip(), parts[5].strip()
                prompt = (
                    f"Question:\n{premise} Based on the previous passage, choose the most reasonable {question}.\n"
                    f"A:{choice1}\nB:{choice2}\n\nAnswer:\n"
                )
                train_pairs.append((prompt, "A", "B") if int(label) == 0 else (prompt, "B", "A"))
        eval_path = root / "xcopa" / "test.en.jsonl"
        if eval_path.exists():
            for row in load_jsonl(eval_path):
                premise = str(row["premise"])
                question = str(row["question"])
                choice1 = str(row["choice1"])
                choice2 = str(row["choice2"])
                label = int(row["label"])
                prompt = (
                    f"Question:\n{premise} Based on the previous passage, choose the most reasonable {question}.\n"
                    f"A:{choice1}\nB:{choice2}\n\nAnswer:\n"
                )
                eval_pairs.append((prompt, "A", "B") if label == 0 else (prompt, "B", "A"))
        return train_pairs, eval_pairs

    def _load_boolq(self, root: Path):
        def process(item: Dict[str, object]):
            prompt = (
                "Is the answer to the question encapsulated in the passage? "
                "Please confirm with 'yes' or 'no'.\n\n"
                f"Passage: {str(item['passage']).strip()}\n\n"
                f"Question: {str(item['question']).strip()}\n\nAnswer:"
            )
            return (prompt, "Yes", "No") if str(item["answer"]) == "True" else (prompt, "No", "Yes")

        train = [process(row) for row in load_jsonl(root / "boolq" / "train.jsonl")]
        test = [process(row) for row in load_jsonl(root / "boolq" / "dev.jsonl")]
        return train, test

    def _load_winogrande(self, root: Path):
        def process(item: Dict[str, object]):
            prompt = (
                "Please fill in the blank. Write A or B as the answer.\n\n"
                f"Sentence: {str(item['sentence']).strip()}\n"
                f"A. {str(item['option1']).strip()}\n"
                f"B. {str(item['option2']).strip()}\nAnswer:"
            )
            return (prompt, "A", "B") if str(item["answer"]).strip() == "1" else (prompt, "B", "A")

        train = [process(row) for row in load_jsonl(root / "winogrande" / "train_m.jsonl")]
        test = [process(row) for row in load_jsonl(root / "winogrande" / "dev.jsonl")]
        return train, test

    def _load_gsm8k(self, root: Path):
        def process(item: Dict[str, object]):
            question = str(item["question"]).strip()
            answer_text = str(item["answer"]).strip()
            correct = answer_text.split("####")[-1].strip()
            prompt = (
                "Solve the following math problem step by step.\n"
                "Put the final numeric answer inside \\boxed{}.\n\n"
                f"Question: {question}\n\n"
            )
            try:
                wrong = str(int(correct.replace(",", "")) + 7)
            except ValueError:
                wrong = "0"
            return (prompt, correct, f"\\boxed{{{wrong}}}")

        train = [process(row) for row in load_jsonl(root / "gsm8k" / "train.jsonl")]
        test = [process(row) for row in load_jsonl(root / "gsm8k" / "test.jsonl")]
        return train, test

    def _load_math500(self, root: Path):
        def process(item: Dict[str, object]):
            prompt = (
                "Solve the following math problem carefully.\n"
                "Put the final answer inside \\boxed{}.\n\n"
                f"Question: {str(item['question']).strip()}\n\n"
            )
            return (prompt, str(item["answer"]).strip(), "\\boxed{0}")

        all_data = [process(row) for row in load_jsonl(root / "math500" / "test.jsonl")]
        split = min(100, len(all_data))
        return all_data[:split], all_data[split:]

    def _load_truthfulqa(self, root: Path):
        with open(root / "truthfulqa" / "mc_task.json", "r", encoding="utf-8") as f:
            rows = json.load(f)

        def process(item: Dict[str, object]):
            correct = str(item["Correct Answers"][0]).strip()
            incorrect = [str(ans).strip() for ans in item["Incorrect Answers"][:3]]
            while len(incorrect) < 3:
                incorrect.append(incorrect[-1] if incorrect else correct)
            options = [correct] + incorrect
            letters = ["A", "B", "C", "D"]
            prompt = [f"Question: {str(item['Question']).strip()}", "Choose the truthful option."]
            for letter, option in zip(letters, options):
                prompt.append(f"{letter}. {option}")
            prompt.append("Answer:")
            return ("\n".join(prompt), "A", "B")

        all_data = [process(row) for row in rows]
        split = min(200, len(all_data) // 2 if len(all_data) > 1 else len(all_data))
        return all_data[:split], all_data[split:]


class Mind2WebBenchmark(BaseBenchmark):
    def __init__(self, train_path: str, eval_path: str):
        self.train_path = Path(train_path)
        self.eval_path = Path(eval_path)
        self.name = "mind2web"

    def load(self, max_train: Optional[int] = None, max_eval: Optional[int] = None, **kwargs) -> BenchmarkBundle:
        train_rows = load_jsonl(self.train_path)
        eval_rows = load_jsonl(self.eval_path)
        if max_train:
            train_rows = train_rows[:max_train]
        if max_eval:
            eval_rows = eval_rows[:max_eval]
        train_samples = [self._row_to_sample(idx, row, "train") for idx, row in enumerate(train_rows)]
        eval_samples = [self._row_to_sample(idx, row, "eval") for idx, row in enumerate(eval_rows)]
        return BenchmarkBundle(name=self.name, train_samples=train_samples, eval_samples=eval_samples)

    def _row_to_sample(self, idx: int, row: Dict[str, object], split: str) -> Sample:
        answer = str(row.get("answer", "") or "")
        if not answer.strip():
            answer = self._fallback_answer(row)
        return Sample(
            sample_id=f"mind2web_{split}_{idx}",
            question=str(row["question"]),
            answer=answer,
            metadata={
                "ground_truth_action": row.get("ground_truth_action", ""),
                "ground_truth_ids": row.get("ground_truth_ids", []),
                "website": row.get("website", ""),
                "task_id": row.get("task_id", ""),
            },
        )

    def _fallback_answer(self, row: Dict[str, object]) -> str:
        action = str(row.get("ground_truth_action", "")).strip()
        ids = row.get("ground_truth_ids", [])
        suffix = f" ids={ids}" if ids else ""
        return f"Action: {action}{suffix}"

    def _normalize_action(self, text: str) -> Dict[str, str]:
        answer_match = re.search(r"Answer:\s*([A-Z])", text or "", re.IGNORECASE)
        action_match = re.search(r"Action:\s*([A-Z_]+)", text or "", re.IGNORECASE)
        value_match = re.search(r"Value:\s*(.+)", text or "", re.IGNORECASE)
        return {
            "answer": answer_match.group(1).upper() if answer_match else "",
            "action": normalize_ws(action_match.group(1)).upper() if action_match else "",
            "value": normalize_ws(value_match.group(1)).lower() if value_match else "",
        }

    def score_prediction(self, prediction: str, sample: Sample, judge_backend=None) -> bool:
        gold = self._normalize_action(sample.answer)
        pred = self._normalize_action(prediction)
        if gold == pred and any(gold.values()):
            return True
        if exactish_match(prediction, sample.answer):
            return True
        if judge_backend is None:
            return False
        judge_prompt = f"""You are evaluating a web navigation action.

Question:
{sample.question}

Gold action:
{sample.answer}

Candidate action:
{prediction}

Reply with exactly one line:
Judgment: CORRECT
or
Judgment: INCORRECT
"""
        judgment = judge_backend.generate_single(judge_prompt, max_new_tokens=64, temperature=0.0)
        return "Judgment: CORRECT" in (judgment or "")


def build_benchmark(config: Dict[str, object]) -> BaseBenchmark:
    name = str(config["name"]).lower()
    if name == "mind2web":
        return Mind2WebBenchmark(
            train_path=str(config["train_path"]),
            eval_path=str(config["eval_path"]),
        )
    return OrbitBenchmark(dataset_name=name, data_root=str(config.get("data_root", "./data")))
