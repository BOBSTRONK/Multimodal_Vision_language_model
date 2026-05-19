import torch
import torch.nn as nn
from typing import Optional, Tuple


class SiglipVisionConfig:

    def __init__(
        self,
        # size of embedding vector
        hidden_size=768,
        # Size of Linear layer thats going to be used as feed-forward network
        intermediate_size=3072,
        num_hidden_layers=12,
        # number of heads in the multi-attention
        num_attention_heads=12,
        # RGB
        num_channels=3,
        image_size=224,
        patch_size=16,
        layer_norm_eps=1e-6,
        attention_dropout=0.0,
        # How many image embeddings we will have for each image
        # produced by VIT. for example image_size of 224 and patch_size is 16.
        # You can fit 14 patches across the width (224/16) and 14 patches down the height.
        # 14 * 14 = 196 total patches. Therefore, the model will generate 196 images tokens
        num_image_tokens: int = None,
        **kwargs,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.image_size = image_size
        self.attention_dropout = attention_dropout
        self.layer_norm_eps = layer_norm_eps
        self.num_image_tokens = num_image_tokens


class SiglipVisionEmbeddings(nn.Module):

    def __init__(self, config: SiglipVisionConfig):
        """
        Responsible for Taking raw image(pixel values), extracting the patches, flattening them, and adding positional encodings.
        """
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size

        self.patch_embedding = nn.Conv2d(
            in_channels=config.num_channels,
            # the convolution directly outputs the initial embedding vectors for the patches
            out_channels=self.embed_dim,
            # The kernel size and stride （step size of kernel）are set to the patch size,
            # which means that the convolution will be applied to non-overlapping patches of the image.
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding="valid",  # This means that the convolution will only be applied to valid patches of the image, without any padding.
        )

        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches
        # learnable position embeddings for each patch in the image.
        # This allows the model to understand the spatial relationships between the patches.
        # Learned because these Embeddings will change according to the need of the model during training,
        # and they will be updated to better capture the positional information of the patches in the image.
        self.position_embeddings = nn.Embedding(self.num_positions, self.embed_dim)
        # register a buffer to hold the position ids for each patch.
        # This will be used to generate the position embeddings for each patch during the forward pass.
        self.register_buffer(
            "position_ids",
            # torch.arange(self.num_positions) creates a standard 1-Dimensional tensor containing the IDs for each patch
            # .expand(1,-1) reshapes this 1D tensor into a 2D tenosr, (1,-1) --> 1 adds a "batch" dimension of size 1 at the front, -1 is a placeholder that tells PyTorch to keep the existing size of the original dimension
            torch.arange(self.num_positions).expand((1, -1)),
            persistent=False,
        )

    def forward(self, pixel_values: torch.FloatTensor) -> torch.Tensor:
        _, _, height, width = (
            pixel_values.shape
        )  # [Batch_Size, Channels, Height, Width]
        # Convolve the 'patch_size' kernel over the image, with no overlapping patches
        # The output of the convolution will have shape -> [Batch_Size, Embed_Dim, Num_Patches_Height, Num_Patches_Width]
        patch_embeds = self.patch_embedding(pixel_values)
        # [Batch_Size, Embed_Dim, Num_Patches_Height, Num_Patches_Width] -> [Batch_Size, Embed_Dim, Num_Patches_Height * Num_Patches_Width] -> [Batch_Size, Embed_Dim, Num_Patches]
        # 2 = starting dimension of the height and width dimensions,
        # which we want to flatten into a single dimension representing the number of patches.
        embeddings = patch_embeds.flatten(2)
        # [Batch_Size, Embed_Dim, Num_Patches] -> [Batch_Size, Num_Patches, Embed_Dim]
        # we want the embedding dimension to be the last dimension, because that's the format that the transformer encoder expects.
        embeddings = embeddings.transpose(1, 2)
        # Add position embeddings to the image tokens.
        # self.position_ids = [1,196] because of .expand(1,-1). nn.Embedding operates as a look up table. When you passs a tenosr of integer indices into it, it replaces every single integer
        # with a vector of size embed_dim. The result = [1, 196, 768] = [Batch_Size, Num_Patches, Embed_Dim]
        embeddings = embeddings + self.position_embeddings(self.position_ids)
        # [Batch_Size, Num_Patches, Embed_Dim]
        return embeddings


class SiglipAttention(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        # the scale element in the attention formula
        self.scale = self.head_dim**-0.5  # Equivalent to 1 / sqrt(self.head_dim)
        self.dropout = config.attention_dropout

        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # hidden_states: [Batch_Size, Num_Patches, Embed_Dim]
        batch_size, seq_len, _ = hidden_states.size()

        query_states = (
            # Do the Projection -> [Batch_Size, Num_Patches, Embed_Dim]
            self.q_proj(hidden_states)
            # Splitting the Embed_Dim dimension into smaller parts (Head Dimension)
            # [Batch_Size, Num_Patches, Num_Heads, Head_Dims]
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            # Tranpose to trick Pytorch into treating "num_heads" as just another batch dimension.
            # Pytorch is heavily optimized to process batch dimensions in parallel on GPU
            # For any tensor with 3 or more dimensions.Only last 2 dimensions contain the core mathematical shapes.
            # Every dimensions to the left of them is a Batch.
            .transpose(1, 2)
        )
        key_states = (
            self.k_proj(hidden_states)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        value_states = (
            self.v_proj(hidden_states)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        # Calculate the attention using the formula Q*K^T / sqrt(d_k).
        # query = [Batch_Size, Num_Heads, Num_Patches, Head_Dims] * key = [Batch_Size, Num_Heads, Head_Dims, Num_Patches]
        # Inner dimensions cancel out --> attn_weights: [Batch_Size, Num_Heads, Num_Patches, Num_Patches]
        attn_weights = (
            torch.matmul(query_states, key_states.transpose(-2, -1)) * self.scale
        )

        # Check if the attention weights have the expected shape before applying softmax.
        if attn_weights.size() != (batch_size, self.num_heads, seq_len, seq_len):
            raise ValueError(
                f"Attention weights should be of size {(batch_size, self.num_heads, seq_len, seq_len)}, but got {attn_weights.size()}"
            )
        # Apply the softmax row-wise. attn_weights: [Batch_size, Num_heads, Num_patches, Num_Patches]
        attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
            query_states.dtype
        )
        # apply dropout only during training
        attn_weights = nn.functional.dropout(
            attn_weights, p=self.dropout, training=self.training
        )

        # Multiply the attention Weights by the value_states,
        # attn_output: [Batch_Size, Num_Heads, Num_Patches, Head_Dim]
        attn_output = torch.matmul(attn_weights, value_states)

        # Check the Shpae of the attn_output before doing the transposition
        if attn_output.size() != (batch_size, self.num_heads, seq_len, self.head_dim):
            raise ValueError(
                f"Attention weights should be of size {(batch_size, self.num_heads, seq_len, self.head_dim)}, but got {attn_weights.size()}"
            )

        attn_output = (
            # [Batch_Size, Num_Heads, Num_Patches, Head_Dim] -> [Batch_Size, Num_Patches, Num_Heads, Head_Dim]
            attn_output.transpose(1, 2)
            # contigous: Pack the memory tighly together, instead of fragments the memory
            # reshape: merge the Num_heads with Head_dim
            # [Batch_Size, Num_Patches, Num_Heads, Head_Dim] -> [Batch_Size, Num_Patches, Embed_Dim]
            .contiguous().reshape(batch_size, seq_len, self.embed_dim)
        )
        attn_output = self.out_proj(attn_output)

        return attn_output, attn_weights


class SiglipMLP(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # [Batch_Size, Num_Patches, Embed_Dim] -> [Batch_Size, Num_Patches, Intermediate_size]
        # Because the linear layer interprets the last dimension of the input tensor.
        # nn.Linear will apply independently to the Embed_Dim dimension for each element in the Num_patches and Batch_sizes.
        hidden_states = self.fc1(hidden_states)
        # hidden_states : [Batch_Size, Num_Patches, Intermiediate_size]
        hidden_states = nn.functional.gelu(hidden_states, approximate="tanh")
        # [Batch_Size, Num_Patches, Intermediate_size] -> [Batch_Size, Num_Patches, Embed_Dim]
        hidden_states = self.fc2(hidden_states)

        return hidden_states


class SiglipEncoderLayer(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.self_attn = SiglipAttention(config)
        self.layer_norm1 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.mlp = SiglipMLP(config)
        self.layer_norm2 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # residual: [Batch_size, Num_Patches, Embed_dim]
        # Saving the input tensor into a variable
        # before passing it into the normalization and attention blocks
        residual = hidden_states
        # [Batch_size, Num_Patches, Embed_Dim] -> [Batch_Size, Num_Patches, Embed_Dim]
        hidden_states = self.layer_norm1(hidden_states)
        # [Batch_size, Num_Patches, Embed_Dim] -> [Batch_Size, Num_Patches, Embed_Dim]
        # Feed the Embedding and gives you the contextualized embeddings
        hidden_states, _ = self.self_attn(hidden_states=hidden_states)
        # Residual Connections
        # [Batch_size, Num_Patches, Embed_Dim]
        hidden_states = residual + hidden_states
        # Save the residual for the 2nd skip connections
        residual = hidden_states
        # [Batch_Size, Num_Patches, Embed_Dim] -> [Batch_Size, Num_Patches, Emebed_Dim]
        hidden_states = self.layer_norm2(hidden_states)
        # [Batch_Size, Num_Patches, Embed_Dim] -> [Batch_Size, Num_Patches, Emebed_Dim]
        # MLP allows us to increase the parameter of the model; So the model has more degrees of freedoom
        # to learn whatever its trying to learn. MLP prepare the sequence of patches for the next layer.
        # If the next layer expect these patches to be different. MLP will transform them (also adds non-linearity).
        hidden_states = self.mlp(hidden_states)
        # 2nd Skip Connection, [Batch_Size, Num_Patches, Embed_Dim]
        hidden_states = residual + hidden_states

        return hidden_states


class SiglipEncoder(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            [SiglipEncoderLayer(config) for _ in range(config.num_hidden_layers)]
        )

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        # Input embeds: [Batch_Size, Num_Patches, Embed_Dim]
        hidden_states = inputs_embeds

        for encoder_layer in self.layers:
            # [Batch_Size, Num_Patches, Embed_Dim] -> [Batch_Size, Num_Patches, Embed_Dim]
            hidden_states = encoder_layer(hidden_states)

        return hidden_states


class SiglipVisionTransformer(nn.Module):
    def __init__(self, config: SiglipVisionConfig):
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size
        # responsible for taking the raw image, extracting the patches, flattening them, and adding positional encodings.
        self.embeddings = SiglipVisionEmbeddings(config)
        # A series of Transformer layers (Multi-head attentoin and Feed-forward networks) that will contextualize the patches.
        self.encoder = SiglipEncoder(config)
        # embed_dim = normalized_shape -> Exact dimensions of the data chunk that i want you to calcualte
        # the mean and the variance for, and then normalize. embed_dim is a single integer, this means
        # you are telling pytorch to : "Look at the very last dimension of the incoming tensor"
        self.post_layernorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # Convert the input images into image tokens (embeddings).
        # pixel_values: [Batch_Size, Channels, Height, Width] --> [Batch_Size, Num_Patches, Embed_Dim]
        embedding_output = self.embeddings(pixel_values=pixel_values)
        # Process the image tokens through the transformer encoder to get the final image embeddings.
        encoder_outputs = self.encoder(embedding_output)
        # Apply layer normalization to the output of the encoder.
        sequence_output = self.post_layernorm(encoder_outputs)
        return sequence_output


class SiglipVisionModel(nn.Module):
    def __init__(self, config: SiglipVisionConfig, **kwargs):
        super().__init__()
        self.config = config
        self.vision_model = SiglipVisionTransformer(config)

    def forward(self, pixel_values) -> Tuple:
        # Take a Batch of Image and give us a batch of list of embeddings for each image.
        # [Batch_Size, Channels, Height, Width] --> [Batch_Size, Num_Patches, Embed_Dim]
        return self.vision_model(pixel_values=pixel_values)
