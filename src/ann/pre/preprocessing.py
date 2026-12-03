import os
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

from ann.config.config_pre import *
from ann.environment import environment
from ann.utils.utils import delete_dir_content
from ann.pre.magic_wand import magic_wand


def _get_excluded_filenames(to_remove_sources: list[str], radix: str):
    excluded_files: set[str] = set()
    for file in to_remove_sources:
        with open(f"data/{file}", "r") as f:
            excluded_files.update([f"{radix}{int(line.strip()):05d}" for line in f if line.strip()])
    return excluded_files


def _transform_image(image: Image.Image, transforms: list[PreTransformCfg]) -> Image.Image:
    for step in transforms:
        match step.root:
            case MagicWandCfg(magic_wand=params):
                image = magic_wand(image, tolerance=params.tolerance, decay=params.decay)
    
    return image


def _process_images(input_dir: Path, output_dir: Path, workflow: PreWorkflowCfg, radix: str, has_labels: bool):
    output_dir.mkdir(parents=True, exist_ok=True)

    excluded_files: set[str] = set()
    if workflow.remove:
        excluded_files = _get_excluded_filenames(workflow.remove, radix)

    for image_path in input_dir.iterdir():
        if image_path.is_file() and not str(os.path.splitext(image_path.name)[0]) in excluded_files:
            try:
                with Image.open(image_path) as img:
                    img = img.convert("RGB")

                    if workflow.transforms:
                        img = _transform_image(img, workflow.transforms)
                    
                    img.save(output_dir / image_path.name)

            except Exception as e:
                print(f"Error processing {image_path.name}: {e}")

    if has_labels:
        images = {
            os.path.splitext(f)[0]
            for f in os.listdir(output_dir)
            if os.path.isfile(os.path.join(output_dir, f))
        }
                
        img_to_label_df = pd.read_csv(input_dir.parent / f"{input_dir.name}.csv")
        img_to_label_df = img_to_label_df[img_to_label_df["id"].isin(images)]
        img_to_label_df.to_csv(output_dir.parent / f"{output_dir.name}.csv", index=False)

        

def do_preprocessing(config: PreprocessingCfg):
    src_dir = environment.images_dir / config.src
    dst_dir = environment.images_dir / config.dst
    dst_dir.mkdir(parents=True, exist_ok=True)
    delete_dir_content(dst_dir)


    if config.train and not config.train.skip:
        _process_images(src_dir / "train", dst_dir / "train", config.train, "train_", True)
    if config.test and not config.test.skip:
       _process_images(src_dir / "test", dst_dir / "test", config.test, "test_", False)

    with open(dst_dir / "description.txt", "w") as file:
        file.write(config.desc)