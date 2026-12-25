import time

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.models.cache import make_prompt_cache
from mlx_vlm.utils import prepare_inputs
from PIL import Image
from shared.types.model_answer import ModelAnswer

MAX_ANSWER_TOKENS = 200


class VisionModel:
    """Run a vision language model step by step, so that every stage can be timed on its own."""

    def __init__(self, model_id: str, system_prompt: str) -> None:
        self._model, self._processor = load(model_id)
        self._system_prompt = system_prompt
        self._reused_cache = make_prompt_cache(self._model.language_model)
        self._reused_token_ids: list[int] = []

    def _prepare_inputs(self, image: Image.Image, instruction: str) -> dict:
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self._system_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {"type": "image"},
                ],
            },
        ]
        prompt = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        return prepare_inputs(self._processor, images=[image], prompts=prompt)

    def _count_reusable_tokens(self, token_ids: list[int]) -> int:
        count = 0
        for reused_id, token_id in zip(self._reused_token_ids, token_ids, strict=False):
            if reused_id != token_id or token_id == self._model.config.image_token_id:
                break
            count += 1
        return count

    def answer(
        self,
        image: Image.Image,
        instruction: str,
        *,
        is_prompt_reused: bool,
    ) -> ModelAnswer:
        started_at = time.perf_counter()
        inputs = self._prepare_inputs(image, instruction)
        input_ids = inputs["input_ids"]
        features = self._model.get_input_embeddings(
            input_ids,
            inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
        )
        mx.eval(
            features.inputs_embeds,
            features.deepstack_visual_embeds,
            features.position_ids,
        )
        vision_ended_at = time.perf_counter()

        token_ids = input_ids[0].tolist()
        reused_count = 0
        if is_prompt_reused:
            cache = self._reused_cache
            reused_count = self._count_reusable_tokens(token_ids)
            for layer_cache in cache:
                layer_cache.trim(layer_cache.offset - reused_count)
            self._reused_token_ids = token_ids
        else:
            cache = make_prompt_cache(self._model.language_model)
        logits = self._model.language_model(
            input_ids[:, reused_count:],
            inputs_embeds=features.inputs_embeds[:, reused_count:],
            cache=cache,
            position_ids=features.position_ids[:, :, reused_count:],
            visual_pos_masks=features.visual_pos_masks[:, reused_count:],
            deepstack_visual_embeds=features.deepstack_visual_embeds,
        ).logits
        token = mx.argmax(logits[:, -1], axis=-1)
        mx.eval(token)
        prompt_ended_at = time.perf_counter()

        next_position = int(features.position_ids.max().item()) + 1
        end_token_ids = set(self._processor.tokenizer.stopping_criteria.eos_token_ids)
        answer_ids: list[int] = []
        while len(answer_ids) < MAX_ANSWER_TOKENS:
            answer_ids.append(int(token.item()))
            if answer_ids[-1] in end_token_ids:
                break
            logits = self._model.language_model(
                token[:, None],
                cache=cache,
                position_ids=mx.full((3, 1, 1), next_position),
            ).logits
            token = mx.argmax(logits[:, -1], axis=-1)
            next_position += 1
        text = self._processor.tokenizer.decode(answer_ids, skip_special_tokens=True)
        return ModelAnswer(
            text=text,
            vision_s=vision_ended_at - started_at,
            prompt_s=prompt_ended_at - vision_ended_at,
            answer_s=time.perf_counter() - prompt_ended_at,
            prompt_token_count=len(token_ids) - reused_count,
            answer_token_count=len(answer_ids),
        )
