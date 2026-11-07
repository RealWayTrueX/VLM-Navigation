#!/usr/bin/env python3
"""Frozen Qwen2.5-VL-7B-Instruct judge for the stop verifier (SV record).

Greedy decoding, bf16, PyTorch SDPA attention, at most 640x480 pixels per image. The
pictures are given in order before the question; the prompt names them. Needs
Transformers >= 4.49, so it runs inside the verifier service, not the evaluator.
"""
MAX_PIXELS = 640 * 480
MAX_NEW_TOKENS = 256


class QwenJudge:
    def __init__(self, model_dir, device='cuda:0'):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch, self.device = torch, device
        self.processor = AutoProcessor.from_pretrained(model_dir, max_pixels=MAX_PIXELS)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, attn_implementation='sdpa').to(device).eval()

    def ask(self, prompt, images=()):
        content = [{'type': 'image'} for _ in images] + [{'type': 'text', 'text': prompt}]
        text = self.processor.apply_chat_template([{'role': 'user', 'content': content}],
                                                  tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=list(images) or None, return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                         temperature=None, top_p=None, top_k=None)
        reply = output[:, inputs['input_ids'].shape[1]:]
        return self.processor.batch_decode(reply, skip_special_tokens=True)[0].strip()
