from typing import Dict, List, Optional, Union, Tuple, Iterable
import numpy as np
from PIL import Image
import torch

IMAGENET_STANDARD_MEAN = [0.5, 0.5, 0.5]
IMAGENET_STANDARD_STD = [0.5, 0.5, 0.5]


def add_image_tokens_to_prompt(prefix_prompt, bos_token, image_seq_len, image_token):
    # Quoting from the blog (https://huggingface.co/blog/paligemma#detailed-inference-process):
    #   The input text is tokenized normally.
    #   A <bos> token is added at the beginning, and an additional newline token (\n) is appended.
    #   This newline token is an essential part of the input prompt the model was trained with, so adding it explicitly ensures it's always there.
    #   The tokenized text is also prefixed with a fixed number of <image> tokens.
    # NOTE: from the paper it looks like the `\n` should be tokenized separately, but in the HF implementation this is not done.
    #       ref to HF implementation: https://github.com/huggingface/transformers/blob/7f79a97399bb52aad8460e1da2f36577d5dccfed/src/transformers/models/paligemma/processing_paligemma.py#L55-L73
    return f"{image_token * image_seq_len}{bos_token}{prefix_prompt}\n"


# Neural network are built with fixed architecture sizes.
# resize the image to model requires.
def resize(
    image: Image,
    size: Tuple[int, int],
    # Resampling is the mathematical algorithm (or "filter")
    # used to calcualte the color of the new pixels. Because when you resize an image,
    # the new pixel grid rarely aligns perfectly with the old one.
    resample: Image.Resampling = None,
    # This is a specialized optimization tool in the Pillow library used specifically for downscaling (making images smaller)
    # for example a massive 5000*5000 image, if you want to resize it directly to 100*100 in one heavy mathematical step,
    # Pillow can use a faster operation called reduce() to shrink the image by the integer factor (2x, 3x, etc.) first.
    # you can set the reducing_gap to 2.0, Pillow first shrinks the image in quick steps until it is at least 2.0x the target size.
    reducing_gap: Optional[int] = None,
) -> np.ndarray:
    height, width = (size,)
    resized_image = image.resize(
        (width, height), resample=resample, reducing_Gap=reducing_gap
    )
    return resized_image


# Neural networks perform poorly with large integers. With pixel values from 0 to 255,
# The gradients can explode or become unstable. The rescale method rescale these numbers down.
# Multiplying every pixel by 1/255 to have pixel value a float between 0.0 and 1.0
def rescale(image: np.ndarry, scale: float, dtype: np.dtype = np.float32) -> np.ndarray:
    rescaled_image = image * scale
    rescaled_image = rescaled_image.astype(dtype)
    return rescaled_image


# Normalize the image to have it around zero with consistent variance
def normalize(
    image: np.ndarray,
    mean: Union[float, List[float]],
    std: Union[float, List[float]],
) -> np.ndarray:
    mean = np.array(mean, dtype=image.dtype)
    std = np.array(std, dtype=image.dtype)
    image = (image - mean) / std
    return image


def process_images(
    images: List[Image.Image],
    size: Dict[str, int] = None,
    resample: Image.Resampling = None,
    rescale_facotr: float = None,
    image_mean: Optional[Union[float, List[float]]] = None,
    image_std: Optional[Union[float, List[float]]] = None,
) -> List[np.ndarray]:
    height, width = size[0], size[1]
    images = [
        resize(image=image, size=(height, width), resample=resample) for image in images
    ]
    # Convert each image to a numpy array
    images = [np.array(image) for image in images]
    # rescale the pixel values to be in the range [0,1]
    images = [rescale(image, scale=rescale_facotr) for image in images]
    # Normalize the images to have mean 0 and standard deviation 1
    images = [normalize(image, mean=image_mean, std=image_std) for image in images]
    # Move the Channel dimension to the first dimension.
    # The model expect images in the format [channel, Height, Width]
    images = [image.transpose(2, 0, 1) for image in images]
    return images


class PaliGemmaProcessor:

    # Creates the Class Attributes
    IMAGE_TOKEN = "<image>"

    # Everything inside __init__ function is a instance Attribute
    def __init__(self, tokenizer, num_image_tokens: int, image_size: int):
        super().__init__()
        # How many image token we will generate for the image
        # 224*224 image size divided into 16*16 patches results in exactly 256 image tokens.
        self.image_seq_length = num_image_tokens
        self.image_size = image_size

        # Tokenizer described here: https://github.com/google-research/big_vision/blob/main/big_vision/configs/proj/paligemma/README.md#tokenizer
        tokens_to_add = {"additional_special_tokens": [self.IMAGE_TOKEN]}
        tokenizer.add_special_tokens(tokens_to_add)
        # These tokens are used for object detection (bounding boxes)
        EXTRA_TOKENS = [f"<loc{i:04d}>" for i in range(1024)]
        # These tokens are used for object segmentation
        EXTRA_TOKENS += [f"<seg{i:03d}>" for i in range(128)]
        tokenizer.add_tokens(EXTRA_TOKENS)
        # we can also use self for the Class Attributes
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.IMAGE_TOKEN)
        # We will add the BOS AND EOS tokens by ourselfs
        tokenizer.add_bos_token = False
        tokenizer.add_eos_token = False

        self.tokenizer = tokenizer

    def __call__(
        self,
        text: List[str],
        images: List[Image.Image],
        padding: str = "longest",
        truncation: bool = True,
    ):
        assert (
            len(images) == 1 and len(text) == 1
        ), f"Recevied {len(images)} iamges for {len(text)} prompts"

        # [array_1] --> after transpose(2,0,1) --> array_1 has 3 dimensions formatted as (channles, height, Width)
        # for RGB Shape --> (3,224,224)
        pixel_values = process_images(
            images,
            size=(self.image_size, self.image_size),
            resample=Image.Resampling.BICUBIC,
            rescale_Factor=1 / 255.0,
            image_mean=IMAGENET_STANDARD_MEAN,
            image_std=IMAGENET_STANDARD_STD,
        )
        # convert the list of numpy arrays to a single numpy array
        # with the shape [Batch_Size, Channel, Height, Width]
        # We stack to create a "Batch Dimension".
        # axis=0: telling numpy to add this new dimension at the very beginning (index 0)
        # if you have 1 image in the List it will wraps it into a single Numpy array with shape (1,3,224,224)
        # if you had 4 images in the List it would take the list of four (3, 224, 224) and stack them into a single array with the shape (4, 3, 224, 224)
        pixel_values = np.stack(pixel_values, axis=0)
        # Convert the numpy array to a Pytorch Tensor
        pixel_values = torch.tensor(pixel_values)

        # prepend a 'self.image_seq_length' number of image tokens to the prompt
        # Hello World --> Tokenizer do his work --> [5, 2, 9] --> pass the tokens into a embedding layer -> [[....], [...]]
        # [...] --> length of the embedding
        input_strings = [
            add_image_tokens_to_prompt(
                prefix_prompt=prompt,
                bos_token=self.tokenizer.bos_token,
                image_seq_len=self.image_seq_length,
                image_token=self.IMAGE_TOKEN,
            )
            # for every prompt, in the text List, it contains a bounch of prompt
            for prompt in text
        ]

        # Return the input_ids and attention_mask as Pytorch tensors
        inputs = self.tokenizer(
            input_strings, return_tensors="pt", padding=padding, truncation=truncation
        )

        # ** is dictionary unpacking. it's used inside a dictionary. it takes all the key-value paris from one dict and "unpacks" them into another dict
        return_data = {"pixel_values": pixel_values, **inputs}
