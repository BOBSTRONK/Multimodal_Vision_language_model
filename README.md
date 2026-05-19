# Paligemma

Paligemma is a Vision language model

## What does each file contains?

1. [modeling_siglip.py](#modeling_siglip)
2. [processing_paligemma.py](#processing_paligemmapy)
3. [modeling_gemma.py](modeling_gemma.py)

### modeling_siglip.py

modeling_siglip.py contians implementation of a Vision Transformer Model. The role of Vision Transformer is: It will take raw iamges, extract patches, add positional encoding, and pass them through the transformer layers (Calculate the Attention Matrix between different Patches and weight sum them with Value Matrix) to create **contextualized image embeddings**.

### processing_paligemma.py

This Provide **PaliGemmaProcessor class**, which serves as the crucial bridge between the **raw inputs** (an image and a text prompt) and the **neural network**. Before language model (Gemma) and the Vision Model (SigLip) can work together, their **inputs need to be carefully aligned**. **PaliGemmaProcessor class** does:

1. process the raw image (Resize, rescale, normalize, transpose (Height, Width, Channel) original Image shape -> (Channel, Height, Width) Paligemma expected data shape).
1. prepend exact number of image_tokens to the prompt as placeholder.
1. Tokenization of the prompt using tokenizer thats coming from official paligemma (implmented by Google)

### modeling_gemma.py

This file handles the logic for decoding answers based on a user's text prompt and the provided input image.
