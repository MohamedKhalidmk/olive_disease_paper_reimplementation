from src.models.hybrid_model import HybridOliveModel
from src.explainability.chefer import CheferViTExplainer
from src.explainability.gradcam import plot_gradcam
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load Hybrid model
hybrid_model = HybridOliveModel(num_classes=3).to(device)
hybrid_model.load_state_dict(torch.load(
    "/content/drive/MyDrive/olive_paper_reimplementation/hybrid_vit/hybrid_vit_best.pth",
    map_location=device
))
hybrid_model.eval()