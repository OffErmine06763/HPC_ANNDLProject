import os, logging, time
from collections import Counter
import numpy as np
import pandas as pd
import json
from PIL import Image
from sklearn.model_selection import train_test_split

import timm
import torch
from torch import nn, Tensor
from torch.utils.data import Dataset, DataLoader, Subset, random_split

import torchvision
from torchvision.transforms import v2 as transforms

from ann.config.config_train import *
from ann.train.image_dataset import ImgDataset
from ann.environment import environment
from ann.model_description import ModelDescription
from ann.train.fit import fit


def _get_train_augmentation(model_desc: ModelDescription, augmentations: list[AugmentationCfg]) -> tuple[transforms.Compose, transforms.Compose]:
    train_tfm = []
    eval_tfm  = []
    model_desc.normalized = False

    for aug in augmentations:
        match aug.root:
            case HorizontalFlipCfg(horizontal_flip=prob):
                train_tfm.append(transforms.RandomHorizontalFlip(prob))
            case VerticalFlipCfg(vertical_flip=prob):
                train_tfm.append(transforms.RandomVerticalFlip(prob))
            case AffineCfg(affine=affine):
                train_tfm.append(transforms.RandomAffine(degrees=(affine[0], affine[1]), scale=(affine[2], affine[3])))
            case JitterCfg(jitter=jitter):
                train_tfm.append(transforms.ColorJitter(brightness=jitter[0], contrast=jitter[1], saturation=jitter[2]))
            case NoiseCfg(noise=noise):
                train_tfm.append(transforms.GaussianNoise(mean=0, sigma=noise, clip=True))
            case NormalizeCfg(normalize=_):
                model_desc.normalized = True
                img_mean = model_desc.model_mean
                img_std  = model_desc.model_std
                train_tfm.append(transforms.Normalize(mean=img_mean, std=img_std))
                eval_tfm.append(transforms.Normalize(mean=img_mean, std=img_std))

    return transforms.Compose(train_tfm), transforms.Compose(eval_tfm)


def _get_train_images(dataset: str) -> tuple[list[Tensor], list[int]]:
    directory = environment.images_dir / dataset

    img_to_label_df = pd.read_csv(f'{directory}/train.csv')
    labels = img_to_label_df["label"].astype(np.int64).tolist()

    train_images = [Image.open(f"{directory}/train/{filename}.png").convert("RGB") for filename in img_to_label_df["id"]]
    train_tensors: list[Tensor] = [transforms.ToTensor()(img) for img in train_images]

    return train_tensors, labels


def _get_train_dataloaders(model_desc: ModelDescription, dataset: str, split: float, batch_size: int, augmentations: list[AugmentationCfg]) -> tuple[DataLoader, DataLoader]:
    logger = logging.getLogger(__name__)
    
    train_images, labels = _get_train_images(dataset)
    X_train, X_val, y_train, y_val = train_test_split(train_images, labels, test_size=split, random_state=environment.seed, stratify=labels)
    logger.info(f"Loaded {len(train_images)} images, tt split {split * 100}% ({len(X_train)} / {len(X_val)})")

    if model_desc.pretrained:
        stacked_images = torch.stack(X_train)
        list_mean = stacked_images.mean(dim=(0, 2, 3)).tolist()
        list_std  = stacked_images.std(dim=(0, 2, 3)).clamp(min=1e-7).tolist()
        model_desc.model_mean = (list_mean[0], list_mean[1], list_mean[2])
        model_desc.model_std  = (list_std [0], list_std [1], list_std [2])
    else:
        model_desc.model_mean = (0.485, 0.456, 0.406)
        model_desc.model_std  = (0.229, 0.224, 0.225)

    train_tfm, eval_tfm = _get_train_augmentation(model_desc, augmentations)
    logger.info("Augmentation prepared")

    train_ds = ImgDataset(X_train, y_train, transform=train_tfm)
    val_ds   = ImgDataset(X_val  , y_val,   transform=eval_tfm)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_dl   = DataLoader(val_ds, batch_size=batch_size, num_workers=0)

    # Compute weights for class imbalance, to optimize CrossEntropyLoss
    class_counts = Counter(labels)
    classes = sorted(class_counts.keys())
    model_desc.output_classes = len(classes)
    counts = np.array([class_counts[c] for c in classes])

    class_weights = len(labels) / (len(classes) * counts)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    model_desc.class_weights = class_weights

    return train_dl, val_dl


def _get_pretrained_model(model_desc: ModelDescription, model_name: str, dropout: float):
    models = {
        "convnext": "convnext_tiny"
    }
    if model_name not in models:
        logger = logging.getLogger(__name__)
        logger.error("Unknown pretrained model '%s'", model_name)
        raise RuntimeError(f"Unknown pretrained model {model_name}")

    model = timm.create_model(
            models[model_name], pretrained=True, 
            num_classes=model_desc.output_classes, drop_rate=dropout, drop_path_rate=0.2
        ).to(environment.device)

    return model


def _save_model(model, history, config: TrainingCfg, model_desc: ModelDescription):
    out_dir = environment.models_dir / config.name
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), out_dir / "weights.pt")
    with open(out_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=4)
    model_desc.save_yaml(out_dir / "model_description.yaml")


def do_training(config: TrainingCfg):
    logger = logging.getLogger(__name__)

    if config.model == "custom":
        logger.error("NO CUSTOM MODELS YET")
        exit(1)

    model_desc = ModelDescription()
    model_desc.description = config.desc
    model_desc.pretrained = (config.model != "custom")

    logger.info("Loading data")
    train_dl, val_dl = _get_train_dataloaders(model_desc, config.dataset, config.split, config.batch_size, config.augmentations)
    logger.info("Training data loaded")

    xb, yb = next(iter(train_dl))
    model_desc.input_shape = xb.shape

    criterion = nn.CrossEntropyLoss(weight=model_desc.class_weights.to(environment.device))

    model = _get_pretrained_model(model_desc, config.model, config.dropout)
    logger.info("Pretrained model created")


    head = list(model.get_classifier().parameters())
    head_ids = { id(p) for p in head }
    body = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW([
            {"params": body, "lr": config.fine_lr},
            {"params": head, "lr": config.lr}
        ], weight_decay=config.weight_decay)


    logger.info("Starting training")
    start_time = time.perf_counter()

    history = fit(model, train_dl, val_dl, criterion, optimizer, environment.device, 
                  config.epochs, metric='F1 score (weighted)', patience=config.patience, 
                  verbose=10, live=5)
    
    elapsed_time = time.perf_counter() - start_time
    minutes, seconds = divmod(elapsed_time, 60)
    logger.info(f"Training completed in {minutes}m {int(seconds)}s")

    _save_model(model, history, config, model_desc)