import os
import cv2
from PIL import Image
from torch.utils.data import Dataset

class OliveDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []

        self.class_map = {
            "Healthy": 0,
            "aculus_olearius": 1,
            "olive_peacock_spot": 2
        }

        for cls in os.listdir(root_dir):
            cls_dir = os.path.join(root_dir, cls)
            for img in os.listdir(cls_dir):
                self.images.append(os.path.join(cls_dir, img))
                self.labels.append(self.class_map[cls])

    def __len__(self):
        return len(self.images)

    def _median_filter(self, image):
        return cv2.medianBlur(image, 3)

    def __getitem__(self, idx):
        image = cv2.imread(self.images[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = self._median_filter(image)
        image = Image.fromarray(image)

        if self.transform:
            image = self.transform(image)

        return image, self.labels[idx]
