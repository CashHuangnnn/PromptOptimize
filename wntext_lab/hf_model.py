from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Union

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


class HFSteeringModel:
    LAYER_PATTERNS = {
        "llama": {
            "layers_template": "model.layers.{layer_idx}",
            "attn": "self_attn",
            "mlp": "mlp",
            "attn_out": "self_attn.o_proj",
            "mlp_act": "mlp.act_fn",
            "mlp_gate": "mlp.gate_proj",
            "mlp_up": "mlp.up_proj",
            "mlp_down": "mlp.down_proj",
        },
        "qwen": {
            "layers_template": "model.layers.{layer_idx}",
            "attn": "self_attn",
            "mlp": "mlp",
            "attn_out": "self_attn.o_proj",
            "mlp_act": "mlp.act_fn",
            "mlp_gate": "mlp.gate_proj",
            "mlp_up": "mlp.up_proj",
            "mlp_down": "mlp.down_proj",
        },
        "glm": {
            "layers_template": "transformer.encoder.layers.{layer_idx}",
            "attn": "self_attention",
            "mlp": "mlp",
            "attn_out": "self_attention.dense",
            "mlp_act": "mlp.activation_func",
            "mlp_gate": "mlp.dense_h_to_4h",
            "mlp_up": "mlp.dense_h_to_4h",
            "mlp_down": "mlp.dense_4h_to_h",
        },
        "gemma": {
            "layers_template": "model.layers.{layer_idx}",
            "attn": "self_attn",
            "mlp": "mlp",
            "attn_out": "self_attn.o_proj",
            "mlp_act": "mlp.act_fn",
            "mlp_gate": "mlp.gate_proj",
            "mlp_up": "mlp.up_proj",
            "mlp_down": "mlp.down_proj",
        },
    }

    def __init__(
        self,
        model_name: str,
        dtype: str = "bfloat16",
        device: str = "cuda",
    ):
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        self.model_name = model_name
        self.dtype = dtype_map.get(dtype, torch.bfloat16)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        model_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            "torch_dtype": self.dtype,
        }
        if self.device.type == "cuda":
            model_kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        first_param = next(self.model.parameters())
        self.device = first_param.device
        self._activations: Dict[str, torch.Tensor] = {}
        self.arch_name = self._detect_architecture()
        self.layer_pattern = self.LAYER_PATTERNS[self.arch_name]
        config = self.model.config
        self.num_layers = getattr(config, "num_hidden_layers", getattr(config, "num_layers", 32))
        self.hidden_size = getattr(config, "hidden_size", getattr(config, "d_model", 4096))

    def _detect_architecture(self) -> str:
        name = self.model_name.lower()
        if "qwen" in name:
            return "qwen"
        if "glm" in name or "chatglm" in name:
            return "glm"
        if "gemma" in name:
            return "gemma"
        return "llama"

    def render_prompt(self, question: str, system_prompt: Optional[str] = None) -> str:
        if not system_prompt:
            return question
        return f"{system_prompt.strip()}\n\n{question.strip()}"

    def format_prompt(self, question: str, answer: Optional[str]) -> str:
        return f"{question}{answer or ''}"

    def get_layer_name(self, layer_idx: int, component: str) -> str:
        base = self.layer_pattern["layers_template"].format(layer_idx=layer_idx)
        return f"{base}.{self.layer_pattern.get(component, component)}"

    def _get_module(self, name: str) -> nn.Module:
        module = self.model
        for part in name.split("."):
            if part.isdigit():
                module = module[int(part)]
            else:
                module = getattr(module, part)
        return module

    @staticmethod
    def _activation_hook(module: nn.Module, inputs: Any, output: Any, store: Dict[str, torch.Tensor], name: str) -> None:
        out = output[0] if isinstance(output, tuple) else output
        store[name] = out.detach()

    @contextmanager
    def register_hooks(self, layer_indices: List[int], components: List[str]):
        self._activations.clear()
        handles = []
        try:
            for layer_idx in layer_indices:
                for component in components:
                    name = self.get_layer_name(layer_idx, component)
                    module = self._get_module(name)
                    handle = module.register_forward_hook(
                        partial(self._activation_hook, store=self._activations, name=name)
                    )
                    handles.append(handle)
            yield self._activations
        finally:
            for handle in handles:
                handle.remove()
            self._activations.clear()

    @torch.no_grad()
    def generate(
        self,
        prompt: Union[str, List[str]],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 0.9,
        do_sample: bool = False,
        num_return_sequences: int = 1,
        repetition_penalty: float = 1.0,
    ) -> List[str]:
        prompts = [prompt] if isinstance(prompt, str) else prompt
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
        ).to(self.device)
        kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "num_return_sequences": num_return_sequences,
            "repetition_penalty": repetition_penalty,
            "do_sample": do_sample,
        }
        if do_sample:
            kwargs.update({"temperature": temperature, "top_p": top_p})
        outputs = self.model.generate(**inputs, **kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        responses: List[str] = []
        for output in outputs:
            text = self.tokenizer.decode(output[prompt_len:], skip_special_tokens=True)
            responses.append(text.strip())
        return responses

    @torch.no_grad()
    def get_activations(
        self,
        texts: Union[str, List[str]],
        layer_indices: List[int],
        components: List[str],
        token_position: int = -1,
    ) -> Dict[str, torch.Tensor]:
        single = isinstance(texts, str)
        model_inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
        ).to(self.device)
        result: Dict[str, torch.Tensor] = {}
        with self.register_hooks(layer_indices, components) as acts:
            self.model(**model_inputs)
            for name, tensor in acts.items():
                seq_len = tensor.shape[1]
                if token_position < 0:
                    actual_pos = token_position
                else:
                    actual_pos = min(token_position, seq_len - 1)
                if single:
                    result[name] = tensor[0, actual_pos, :].detach().cpu().float()
                else:
                    result[name] = tensor[:, actual_pos, :].detach().cpu().float()
        return result
