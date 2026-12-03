from torch.utils.data import Dataset
from torch import Tensor

from ann.environment import environment


class ImgDataset(Dataset):
    def __init__(self, imgs: list[Tensor], labels: list[int] | None = None, transform=None):
        self.imgs = imgs
        self.transform = transform
        self.labels = labels

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img = self.imgs[i].to(environment.device)
        if self.transform:
            img = self.transform(img)
        if self.labels is None:
            return img
        return img, self.labels[i]