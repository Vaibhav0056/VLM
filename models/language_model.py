import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

class LanguageModel(nn.Module):

    def __init__(
        self,
        model_name="HuggingFaceTB/SmolLM-135M-Instruct"
    ):
        super().__init__()

        self.llm = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32
        )

        self.hidden_dim = self.llm.config.hidden_size

        # Initially freeze the LLM
        self.llm.requires_grad_(False)

        self.llm.eval()

    def forward(
        self,
        visual_embeddings,
        input_ids,
        attention_mask,
        labels=None
    ):

        # Convert token IDs to embeddings
        text_embeddings = (
            self.llm.get_input_embeddings()(input_ids)
        )

        visual_embeddings = visual_embeddings.to(
            text_embeddings.dtype
        )

        # Combine visual and text embeddings
        inputs_embeds = torch.cat(
            [visual_embeddings, text_embeddings],
            dim=1
        )

        B, N, D = visual_embeddings.shape

        # Attention mask for visual tokens
        visual_mask = attention_mask.new_ones(B, N)

        combined_mask = torch.cat(
            [visual_mask, attention_mask],
            dim=1
        )

        combined_labels = None

        if labels is not None:

            # Ignore visual tokens in loss
            visual_labels = labels.new_full(
                (B, N), -100
            )

            combined_labels = torch.cat(
                [visual_labels, labels],
                dim=1
            )

        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=combined_mask,
            labels=combined_labels,
            use_cache=False
        )
    def enable_lora(self, rank=8, alpha=16):

        config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=0.05,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj"
            ],
            bias="none",
            task_type="CAUSAL_LM"
        )

        self.llm = get_peft_model(
            self.llm, config
        )

        self.llm.print_trainable_parameters()