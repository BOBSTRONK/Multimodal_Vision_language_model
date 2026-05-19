import torch
from torch import nn
from typing import Optional, Tuple, List
from torch.nn import CrossEntropyLoss
import math
from modeling_siglip import SiglipVisionConfig, SiglipVisionModel


class GemmaConfig:
    """
    Configuration for the base Gemma language model.
    """

    def __init__(
        self,
        # Total number of unique tokens (words, subwords) the model knows.
        # This define the Number of emebeddings
        vocab_size,
        # Size of the embedding vector of each token
        hidden_size,
        # intermeidiate size of feed forward layer
        intermediate_size,
        # number of hidden layer of our transformer layer
        num_hidden_layers,
        # number of "query" heads used in multi-head attention mechanism
        num_attention_heads,
        # The number of "key" and "value" heads. If this number is smaller than num_attention_heads,
        # it means the model uses Grouped-Query Attention (GQA) to save memory during generation
        num_key_value_heads,
        head_dim=256,
        # maximum sequence length (context window) the model is designed to handle
        max_position_embeddings=8192,
        # normalization cosntant, used in the RMS layers to prevent division by zero
        rms_norm_eps=1e-6,
        # Base period used to calcualte the frequencies for the Rotary Positional Embeddings
        # This is how the model understands the order of words.
        rope_theta=10000.0,
        # A boolean (defaulting to False) that dictates whether to add a learnable bias term to the linear projections (Q,K,V, AND O) in the attention layer.
        attention_bias=False,
        attention_dropout=0.0,
        pad_token_id=None,
        **kwargs,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.num_key_value_heads = num_key_value_heads
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.pad_token_id = pad_token_id


class PaliGemmaConfig:
    def __init__(
        self,
        # Configuration of Vision Encoder (Siglip VisionTransformer)
        vision_config=None,
        # Configuration of Text encoder (Gemma)
        text_config=None,
        # used in training to ignore certain tokens, so the loss function will ignore certain tokens
        # When training in batches, all text sequences in a batch must be the exact same length. If you have a short sentence and a long sentence,
        # you add "padding" tokens to the end of the short one to make them equal.
        # Probelm 1 (Masking Padding Tokens): We don't want the model to learn that "the best word to predict after a sequence finishes is a padding token."
        # Solutoin: We set the target labels for all padding tokens to -100. The loss function skips them, ensuring the model only learns from the actual text.
        # Problem 2 (Masking the user's Prompt, instruction Tuning): When fine-tuning a model to be an assistant (like Gemma),
        # the training data consists of a user prompt followed by the ideal assistant response. The model's job is to generate the response, not to predict the user's prompt. If we don't mask the prompt,
        # the model gets penalized for not perfectly guessing the random question the user was going to ask.
        # The Solution: In the training labels, every token belonging to the user's prompt is replaced with -100. The model reads the prompt as input, but its loss is only calculated on how well it predicts the assistant's answer.
        # Problem 3 (Msking Image Placeholders in VLMS):In Vision-Language Models like PaliGemma, the text prompt is prefixed with a long string of <image> tokens.
        # The model is a text generator; it shouldn't be trying to predict the existence of placeholder image tokens.
        # The Solution: The target labels corresponding to those image tokens are set to -100 (the ignore_index), so the model focuses entirely on understanding the image features and predicting the subsequent text.
        # Essentially, ignore_index is a "do not grade this part of test" instruction for the neural network
        ignore_index=-100,
        # Tokenizer converts these <image> tokens into the image_token_index
        # Later, inside in _merge_input_ids_with_image_features function, the model searches the sequence for this exact index
        image_token_index=256000,
        # vocab_size of the model, total number of unique tokens (words, sub-words, and special tokens)
        # that the alnguage model component can recognize and generate
        vocab_size=2571252,
        # final dimension that image feature should be resized to before feeding to the language model
        # basically output_size of linear layer
        projection_dim=2048,
        # embedding size of the language model
        hidden_size=2048,
        # specific integer used to identify padding tokens, which are added to sequence to ensure all inputs in a batch have a uniform length.
        pad_token_id=None,
        **kwargs,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.image_token_index = image_token_index
        self.vocab_size = vocab_size
        self.projection_dim = projection_dim
        self.hidden_size = hidden_size
        self.vision_config = vision_config
        # Hardcodes that PaliGemma OPerates as a decoder-only (casual) architecture
        # rather than a traditional encoder-decoder sequence model.
        self.is_encoder_decoder = False
        self.pad_token_id = pad_token_id

        self.vision_config = SiglipVisionConfig(**vision_config)
        self.text_config = text_config

        self.text_config = GemmaConfig(**text_config, pad_token_id=pad_token_id)
        self.vocab_size = self.text_config.vocab_size
        # number of image token， basically how many patch you get for each image.
        self.text_config.num_image_tokens = (
            self.vision_config.image_size // self.vision_config.patch_size
        ) ** 2
        self.vision_config.projection_dim = projection_dim


class KVCache:
    pass


class PaliGemmaForConditionalGeneration(nn.Module):
    def __init__(self, config: PaliGemmaConfig):
        super().__init__()
        self.config = config
        self.vision_tower = SiglipVisionModel(config.vision_config)
        self.multi_modal_projector = PaliGemmaMultiModalProjector(config)
        self.vocab_size = config.vocab_size

        language_model = GemmaForCasualLM(config.text_config)
        self.language_model = language_model

        self.pad_token_id = (
            self.config.pad_token_id if self.config.pad_token_id is not None else -1
        )

    def tie_weights(self):
        return self.language_model.tie_weights()

    # when a method starts with "_" this means internal use only
    def _merge_input_ids_with_image_features(
        self,
        # image_feature extract from the vision encoder
        image_features: torch.Tensor,
        # input embeddings extracted from the language model which contains <image> placeholders
        inputs_embeds: torch.Tensor,
        # The raw sequence of integer IDs representing the text prompt, generated by the tokenizer.
        # Shpae: [Batch_Dim, Sequence_Length]
        input_ids: torch.Tensor,
        # A binary mask (composed of 1s and 0s) that usually tells the model which tokens are real data and which are just padding
        attention_mask: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
    ):
        """Merge the special image placeholder <image> with real image features extracted from Vision Model"""
        # resized embedding dimension of image feature
        _, _, embed_dim = image_features.shape
        # batch_size = completely separate prompts or sequence it is processing at the exact same time.
        # sequence_length = Tells the model the total number of tokens in the prompt, including the text, the special <image> placeholders, and any added padding.
        # because input_ids are raw sequence of integer IDs.
        batch_size, sequence_length = input_ids.shape
        dtype, device = inputs_embeds.dtype, inputs_embeds.device

        # Normalizes the incoming visual data. It's same kind of scaling we use in attention mechanism
        # it scales the variance of the image embeddings. This ensures mathematical magnitude of the image data rougly matches the text data.
        # preventing one from overpower the other when they are pushed through the model's layers.
        # Shape: [Batch_size, Seq_Len, Hidden_Size]
        scaled_image_features = image_features / (self.config.hidden_size**0.5)

        # create a "blank canvas" tensor entirely filled with zeros.
        # shape [Batch_size, Sequence_Length, Embedding_Dimension]. exact same what the language model expects to receive
        final_embedding = torch.zeros(
            # *size = positional arguments, this will collect all the arguments (that is not a keyword argument) into a tuple.
            # so the shape will be what we described.
            batch_size,
            sequence_length,
            embed_dim,
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device,
        )
        # To know where to paint the data onto "blank canvas", the code looks at the input_ids (raw sequence of token numbers)
        # and categorizes every single position into one of three buckets

        # It Flags a position as True if the token is neither an image placeholder nor a padding token.
        # Shape: [Batch_Size, Seq_Len], Example:
        # input_ids: [256000, 256000, 256000, 1, 68, 78, 99, 21, 11] 256000 is the image_token placeholder
        # text_mask: [0, 0, 0, 0, 1, 1, 1, 1, 1]
        text_mask = (input_ids != self.config.image_token_index) & (
            input_ids != self.pad_token_id
        )
        # It flags a position as True if the token ID matches the special <image> placeholder token index
        image_mask = input_ids == self.config.image_token_index

        # It flags a position as True if it is a padding token
        pad_mask = input_ids == self.pad_token_id

        # because the final_embedding canvas is 3D ([Batch_size, Sequence_Length, Embedding_Dimension]), a 2D mask won't work mathemtically.
        # unsqueeze(-1) command adds a 3rd dimension to the mask --> shape [Batch_Size, Seq_Len, 1].
        # and .expand(-1,-1, embed_dim) stretches that True/False value across the entire embedding vector.
        # example of .expand(): for example: we have mask of shape [1,3] --> [[False,True,False]]
        # unsquezze(-1): [[[False], [True], [False]]] --> expand (Like broadcasting)-->  [[[False,False,False], [True,True,True], [False,False,False]]]
        # Now, instead of just saying "Token 5 is an image token", the mask says "All 204 numbers inside the vector for Token 5 belong to an image token"
        text_mask_expanded = text_mask.unsqueeze(-1).expand(-1, -1, embed_dim)
        pad_mask_expanded = pad_mask.unsqueeze(-1).expand(-1, -1, embed_dim)
        image_mask_expanded = image_mask.unsqueeze(-1).expand(-1, -1, embed_dim)

        # torch.where(condition(condition, x, y)
        # Look at the text_mask_expanded (condition). If it is True, take the value from inputs_embeds (x).
        # If it is False, take the value from fianl_embedding (y).
        # after this line of code, the "balnk canvas" is partially filled canvas. t holds all the correct text embeddings in their proper sequence order
        # but it has massive "holes" (blocks of zeros) exactly where the visual data needs to be inserted.
        final_embedding = torch.where(
            text_mask_expanded, inputs_embeds, final_embedding
        )
        # Taking the actaul image data and inserting it into the sequence
        # We can't use torch.where like we did for the text because torch.where is strict: it requires the shape of the source data to match the shape of the target canvas.
        # scaled_image_features only contains the raw visual data, it is shorter. input_embeds has the image_placeholder, so the shape is exactly equal to the canvas.
        # canvas (final_embedding) has the length of the entire prompt (image_placeholders + Text)
        # image_data only has length of the image patch.
        # masked_scatter(mask,srouce): takes elements from source (scaled_image_features) into self (final_embedding)
        # at position where mask (image_mask_expanded) is True.
        final_embedding = final_embedding.masked_scatter(
            image_mask_expanded, scaled_image_features
        )

        final_embedding = torch.where(
            pad_mask_expanded, torch.zeros_like(final_embedding), final_embedding
        )

        ## Create The Attention Mask ##
        dtype, device = inputs_embeds.dtype, inputs_embeds.device
        # Calculates the absolute lowest possible negative number for this data type.
        # this massive negative number is used to completely block attention for padding
        # finfo is go-to tool for checking the “physical limits".
        min_dtype = torch.finfo(dtype).min
        # extract the length of "Query" (The current seqeunce of tokens being processed)
        # inputs_embeds'shape is (Batch_size, Seq_Length, Hidden_Size)
        q_len = inputs_embeds.shape[1]

        ### prefilling phase ###
        # this triggers when the model first reads the user's prompt.
        # The KV Cache is empty because no tokens have been generated yet or it's simply None.
        if kv_cache is None or kv_cache.num_items() == 0:
            # Do not mask any token, because we're in the prefill phase
            # This only works when we have no padding
            causal_mask = torch.full(
                (batch_size, q_len, q_len),
                # adding 0 does nothing. This means there is no mask.
                # Every token in the prompt is allowed to attend to every other token
                fill_value=0,
                dtype=dtype,
                device=device,
            )
        else:
            # Since we are generating tokens, the qeury must be one single token
            assert q_len == 1
            kv_len = kv_cache.num_items() + q_len
            causal_mask = torch.full(
                (batch_size, q_len, kv_len), fill_value=0, dtype=dtype, device=device
            )

    def forward(
        self,
        # input_ids extract by the PaliGemmaProcessor
        # {<image> * image_seq_len}{bos_token}{prefix_prompt}\n
        input_ids: torch.LongTensor = None,
        # image extracted by the PaliGemmaProcessor (all-preprocessing done)
        # Goal: take the image and feed it to the Vision Encoder to extract the image tokens
        pixel_values: torch.FloatTensor = None,
        # provided by tokenizer， because we are not using any padding (hidding future from present)
        # the attention_mask will be a series of 1s
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: optional[KVCache] = None,
    ) -> Tuple:
        assert torch.all(attention_mask == 1), "The input can not be padded"

        # 1. Convert the tokens (which currently contain the text tokens and empty "placeholders" for the image)
        # to a rich mathemtical vector (using Embedding layer).
        # shape: (Batch_size, Seq_Length, Hidden_Size)
        inputs_embeds = self.language_model.get_input_embeddings()(input_ids)

        # 2. The Raw image pixel values are passed through the Vision Encoder to extract visual patches/features
        # [Batch_Size, Channels, Height, Width] -> [Batch_Size, Num_Patches, Embed_Dim]
        selected_image_features = self.vision_tower(
            pixel_values.to(inputs_embeds.dtype)
        )

        # Resize the image embeddings into the same size of the language model's embeddings
        # [Batch_Size, Num_Patches, Embed_Dim] --> [Batch_Size, Num_Patches, Hidden_Size]
        image_features = self.multi_modal_projector(selected_image_features)

        # replace the empty <image> placeholder in the text sequence with the freshly processed visual features.
        # Merge the input features (image and text)
        inputs_embeds, attention_mask, position_ids = (
            self._merge_input_ids_with_image_features(
                # image_feature extract from the vision encoder
                image_features,
                # input embeddings extracted from the language model which contains <image> placeholders
                inputs_embeds,
                # original tokens fed to the language model
                input_ids,
                # A binary mask (composed of 1s and 0s) that usually tells the model which tokens are real data and which are just padding.
                attention_mask,
                kv_cache,
            )
        )

        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            kv_cache=kv_cache,
        )
        return outputs
