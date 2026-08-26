import os
import yaml
from typing import Dict, Any, Tuple

DEFAULT_PRICING: Dict[str, Dict[str, float]] = {
    "gpt-4o-mini": {
        "input_cost_per_1k": 0.00015,
        "output_cost_per_1k": 0.00060,
    },
    "gpt-4o": {
        "input_cost_per_1k": 0.00250,
        "output_cost_per_1k": 0.01000,
    },
    "gemini-1.5-flash": {
        "input_cost_per_1k": 0.000075,
        "output_cost_per_1k": 0.000300,
    },
    "claude-3-5-sonnet": {
        "input_cost_per_1k": 0.00300,
        "output_cost_per_1k": 0.01500,
    },
    "openai/gpt-oss-120b": {
        "input_cost_per_1k": 0.00015,
        "output_cost_per_1k": 0.00060,
    },
    "openai/gpt-oss-20b": {
        "input_cost_per_1k": 0.000075,
        "output_cost_per_1k": 0.00030,
    },
    "groq-llama-3.3-70b": {
        "input_cost_per_1k": 0.00015,
        "output_cost_per_1k": 0.00060,
    },
    "simulator": {
        "input_cost_per_1k": 0.00015,
        "output_cost_per_1k": 0.00060,
    },
}


class CostCalculator:
    def __init__(self, config_path: str = "app/config/settings.yaml"):
        self.pricing = dict(DEFAULT_PRICING)
        self._load_config(config_path)

    def _load_config(self, config_path: str) -> None:
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    config = yaml.safe_load(f)
                    if config and "pricing" in config:
                        for model, rates in config["pricing"].items():
                            self.pricing[model] = {
                                "input_cost_per_1k": float(rates.get("input_cost_per_1k", 0.00015)),
                                "output_cost_per_1k": float(rates.get("output_cost_per_1k", 0.00060)),
                            }
            except Exception:
                pass

    def count_tokens(self, text: str, model: str = "gpt-4o-mini") -> int:
        if not text:
            return 0
        try:
            import tiktoken
            try:
                encoding = tiktoken.encoding_for_model(model)
            except KeyError:
                encoding = tiktoken.get_encoding("cl100k_base")
            return len(encoding.encode(text))
        except Exception:
            # Robust fallback: ~4 characters per token
            words = text.split()
            char_count = len(text)
            return max(len(words), int(char_count / 4.0))

    def calculate_cost(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int
    ) -> float:
        rates = self.pricing.get(model, self.pricing.get("gpt-4o-mini", {
            "input_cost_per_1k": 0.00015,
            "output_cost_per_1k": 0.00060
        }))

        input_rate = rates["input_cost_per_1k"] / 1000.0
        output_rate = rates["output_cost_per_1k"] / 1000.0

        total_cost = (prompt_tokens * input_rate) + (completion_tokens * output_rate)
        return round(total_cost, 8)

    def calculate_text_cost(
        self,
        model: str,
        prompt_text: str,
        completion_text: str
    ) -> Tuple[int, int, int, float]:
        prompt_tokens = self.count_tokens(prompt_text, model)
        completion_tokens = self.count_tokens(completion_text, model)
        total_tokens = prompt_tokens + completion_tokens
        cost_usd = self.calculate_cost(model, prompt_tokens, completion_tokens)
        return prompt_tokens, completion_tokens, total_tokens, cost_usd


# Global default instance
cost_calculator = CostCalculator()
