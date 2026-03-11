import json
import os
import re
from typing import Any, Sequence

from arcengine import FrameData, GameAction, GameState
from PIL import Image

from .agent import Agent

_PALETTE: list[tuple[int, int, int, int]] = [
    (0xFF, 0xFF, 0xFF, 0xFF),
    (0xCC, 0xCC, 0xCC, 0xFF),
    (0x99, 0x99, 0x99, 0xFF),
    (0x66, 0x66, 0x66, 0xFF),
    (0x33, 0x33, 0x33, 0xFF),
    (0x00, 0x00, 0x00, 0xFF),
    (0xE5, 0x3A, 0xA3, 0xFF),
    (0xFF, 0x7B, 0xCC, 0xFF),
    (0xF9, 0x3C, 0x31, 0xFF),
    (0x1E, 0x93, 0xFF, 0xFF),
    (0x88, 0xD8, 0xF1, 0xFF),
    (0xFF, 0xDC, 0x00, 0xFF),
    (0xFF, 0x85, 0x1B, 0xFF),
    (0x92, 0x12, 0x31, 0xFF),
    (0x4F, 0xCC, 0x30, 0xFF),
    (0xA3, 0x56, 0xD6, 0xFF),
]


def _validate_grid(grid: Sequence[Sequence[int]]) -> None:
    if len(grid) != 64 or any(len(row) != 64 for row in grid):
        raise ValueError("Grid must be 64x64.")
    if any(cell not in range(16) for row in grid for cell in row):
        raise ValueError("Grid values must be ints in [0, 15].")


def grid_to_image(grid: Sequence[Sequence[int]]) -> Image.Image:
    _validate_grid(grid)
    raw = bytearray()
    for row in grid:
        for idx in row:
            raw.extend(_PALETTE[idx])
    return Image.frombytes("RGBA", (64, 64), bytes(raw))


class LocalMultiModalAgent(Agent):
    """Local multimodal agent using a Hugging Face VLM (no OpenAI API)."""

    MAX_ACTIONS = 80
    MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
    MAX_NEW_TOKENS = 180
    TEMPERATURE = 0.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            from transformers import pipeline
        except ImportError as e:
            raise ImportError(
                "LocalMultiModalAgent requires `torch` and `transformers`."
            ) from e

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._vlm = pipeline(
            "image-text-to-text",
            model=self.MODEL,
            device_map="auto",
            model_kwargs={"torch_dtype": dtype, "trust_remote_code": True},
        )

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        return latest_frame.state is GameState.WIN

    def choose_action(
        self, frames: list[FrameData], latest_frame: FrameData
    ) -> GameAction:
        if latest_frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            return GameAction.RESET

        image = grid_to_image(latest_frame.frame[-1])
        prompt = self._build_prompt(latest_frame)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        result = self._vlm(
            text=messages,
            max_new_tokens=self.MAX_NEW_TOKENS,
            do_sample=self.TEMPERATURE > 0,
            temperature=self.TEMPERATURE,
        )
        raw_text = self._extract_text(result)
        parsed = self._extract_json(raw_text)
        action = self._to_action(parsed, latest_frame.available_actions)
        action.reasoning = {
            "model": self.MODEL,
            "raw": raw_text[:400],
            "parsed": parsed,
        }
        return action

    def _build_prompt(self, latest_frame: FrameData) -> str:
        actions = [a.name for a in latest_frame.available_actions]
        return (
            "You are playing an ARC game from this image.\n"
            "Choose exactly one next move and return only JSON.\n"
            f"Available actions: {actions}\n"
            "JSON schema:\n"
            "{\n"
            '  "action": "RESET|ACTION1|ACTION2|ACTION3|ACTION4|ACTION5|ACTION6|ACTION7",\n'
            '  "x": 0,\n'
            '  "y": 0,\n'
            '  "reasoning": "short reason"\n'
            "}\n"
            "Use x/y only for ACTION6 click coordinates in [0,63]."
        )

    def _extract_text(self, result: Any) -> str:
        if not isinstance(result, list) or not result:
            return str(result)

        first = result[0]
        generated = first.get("generated_text", "")
        if isinstance(generated, str):
            return generated

        if isinstance(generated, list) and generated:
            last = generated[-1]
            content = last.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                chunks: list[str] = []
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "text":
                        chunks.append(str(c.get("text", "")))
                return "\n".join(chunks).strip()
        return str(generated)

    def _extract_json(self, text: str) -> dict[str, Any]:
        fence = re.search(r"```json\s*(\{.*?\})\s*```", text, re.S | re.I)
        if fence:
            return json.loads(fence.group(1))
        fence = re.search(r"```\s*(\{.*?\})\s*```", text, re.S)
        if fence:
            return json.loads(fence.group(1))
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        return {"action": "ACTION5", "reasoning": "fallback"}

    def _to_action(
        self, parsed: dict[str, Any], available_actions: list[GameAction]
    ) -> GameAction:
        action_name = str(parsed.get("action", "ACTION5"))
        try:
            action = GameAction.from_name(action_name)
        except Exception:
            action = GameAction.ACTION5

        if action not in available_actions:
            if GameAction.ACTION5 in available_actions:
                action = GameAction.ACTION5
            elif available_actions:
                action = available_actions[0]
            else:
                action = GameAction.RESET

        if action.is_complex():
            x = max(0, min(int(parsed.get("x", 0)), 63))
            y = max(0, min(int(parsed.get("y", 0)), 63))
            action.set_data({"x": x, "y": y})

        return action
