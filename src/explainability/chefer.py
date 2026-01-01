import torch
import numpy as np
import cv2

class CheferViTExplainer:
    def __init__(self, model):
        self.model = model.eval()
        self.attentions = []
        self.gradients = []
        self.hooks = []
        self._register_hooks()

    def _save_attention(self, module, inp, out):
        self.attentions.append(out)

    def _save_gradient(self, module, gin, gout):
        self.gradients.append(gout[0])

    def _register_hooks(self):
        blocks = (
            self.model.vit.blocks
            if hasattr(self.model, "vit")
            else self.model.blocks
        )

        for block in blocks:
            if hasattr(block.attn, "attn_drop"):
                layer = block.attn.attn_drop
                self.hooks.append(layer.register_forward_hook(self._save_attention))
                self.hooks.append(layer.register_backward_hook(self._save_gradient))

    def generate(self, x, target_class=None):
        self.attentions.clear()
        self.gradients.clear()

        with torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_mem_efficient=False,
            enable_math=True
        ):
            out = self.model(x)

        if target_class is None:
            target_class = out.argmax(dim=1).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(out)
        one_hot[0, target_class] = 1
        out.backward(gradient=one_hot)

        rollout = torch.eye(self.attentions[0].shape[-1]).to(x.device)
        for attn, grad in zip(self.attentions, reversed(self.gradients)):
            cam = (attn * grad).clamp(min=0).mean(dim=1)
            rollout = rollout + cam @ rollout

        relevance = rollout[0, 0, 1:]
        size = int(np.sqrt(len(relevance)))
        heatmap = relevance.reshape(size, size).cpu().numpy()
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() + 1e-8)
        return cv2.resize(heatmap, (x.shape[3], x.shape[2]))

    def cleanup(self):
        for h in self.hooks:
            h.remove()
