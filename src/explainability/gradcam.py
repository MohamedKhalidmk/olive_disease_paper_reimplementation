import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_pil_image
import matplotlib.pyplot as plt

class SmoothGradCAM:
    def __init__(self, model, target_layer, n_samples=20, noise_level=0.1):
        self.model = model
        self.target_layer = target_layer
        self.n_samples = n_samples
        self.noise_level = noise_level
        self.activations = None
        self.gradients = None
        self.hooks = []

        self.hooks.append(
            target_layer.register_forward_hook(lambda m, inp, out: setattr(self, "activations", out.clone()))
        )
        self.hooks.append(
            target_layer.register_full_backward_hook(lambda m, grad_in, grad_out: setattr(self, "gradients", grad_out[0].clone()))
        )

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()

    def __call__(self, x, target_class):
        device = next(self.model.parameters()).device
        x = x.unsqueeze(0).to(device)
        x.requires_grad_()

        total_cam = 0
        for _ in range(self.n_samples):
            scale = x.detach().std()
            noise = torch.randn_like(x) * self.noise_level * scale
            noisy_input = x + noise
            noisy_input.requires_grad_()
            self.model.zero_grad()

            output = self.model(noisy_input)
            score = output[0, target_class]
            score.backward(retain_graph=True)

            grads = self.gradients
            acts = self.activations
            weights = torch.mean(grads, dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * acts, dim=1).squeeze(0)
            total_cam += cam.detach().cpu()

        avg_cam = total_cam / self.n_samples
        avg_cam = avg_cam - avg_cam.min()
        avg_cam = avg_cam / (avg_cam.max() + 1e-7)
        return avg_cam 