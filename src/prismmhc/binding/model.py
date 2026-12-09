from __future__ import annotations
import torch
from torch import nn
from prismmhc.resources import resource

class AttentionPooling(nn.Module):
    """
    Learnable attention-weighted pooling over sequence positions.

    A single linear projection maps each token embedding to a scalar score.
    Scores are masked (PAD/EOS/BOS excluded), normalised with softmax, then
    used to compute a weighted sum of the embeddings.

    Args:
        d_model: Embedding dimension.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.attn_proj = nn.Linear(d_model, 1, bias=False)

    def forward(
        self,
        embeddings: torch.Tensor,  
        mask: torch.Tensor,        
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:  
        """
        Args:
            embeddings: Token embeddings of shape (B, L, d_model).
            mask: Boolean mask of shape (B, L); True = valid position.

        Returns:
            Attention-pooled tensor of shape (B, d_model).
        """
        scores = self.attn_proj(embeddings).squeeze(-1)       
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)                
        
        weights = torch.nan_to_num(weights, nan=0.0)
        pooled = (embeddings * weights.unsqueeze(-1)).sum(dim=1)  
        if return_weights:
            return pooled, weights
        return pooled

class BindingModel(nn.Module):
    """Region-separated pooling with the final EL and BA prediction heads."""
    def __init__(self,config):
        super().__init__()
        self._family=config['family'];self.d_model=config['d_model']
        self.pooling_mode='sep_concat'
        if self._family=='esm2':
            from transformers import EsmModel,EsmConfig,AutoTokenizer
            folder=resource('binding/esm2_tokenizer')
            self.backbone=EsmModel(EsmConfig.from_pretrained(folder,local_files_only=True),add_pooling_layer=False)
            self._tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
            self._chain_break_id=self._tokenizer.eos_token_id
        elif self._family=='esmc':
            from esm.models.esmc import ESMC
            from esm.tokenization import EsmSequenceTokenizer
            self._tokenizer=EsmSequenceTokenizer()
            layers,heads=(30,15) if self.d_model==960 else (36,18)
            self.backbone=ESMC(d_model=self.d_model,n_heads=heads,n_layers=layers,tokenizer=self._tokenizer,use_flash_attn=False)
            self.backbone.sequence_head=nn.Identity()
            self._chain_break_id=self._tokenizer.chain_break_token_id
        else:raise ValueError('Unknown backbone family')
        self._pool_pad_id=self._pad_id=self._tokenizer.pad_token_id
        self._pool_eos_id=self._eos_id=self._tokenizer.eos_token_id
        self.mhc_attention_pool=AttentionPooling(self.d_model)
        self.pep_attention_pool=AttentionPooling(self.d_model)
        def head():
            return nn.Sequential(nn.LayerNorm(7*self.d_model),nn.Linear(7*self.d_model,config['hidden_dim']),nn.GELU(),nn.Dropout(.1),nn.Linear(config['hidden_dim'],1))
        self.classifier=head();self.ba_head=head()

    @property
    def tokenizer(self):return self._tokenizer

    def build_pooling_mask(self, sequence_tokens: torch.Tensor) -> torch.Tensor:
            """Return the pooling mask used for non-special, non-padding tokens."""
            mask = (sequence_tokens != self._pool_pad_id) & (sequence_tokens != self._pool_eos_id)
            mask[:, 0] = False  
            return mask

    def _build_separate_masks(
            self, sequence_tokens: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Build separate boolean masks for MHC and peptide token regions.

            Layout: [CLS] MHC_tokens [CHAIN_BREAK] Pep_tokens [EOS] [PAD...]
            Returns:
                mhc_mask: (B, L) True for MHC token positions
                pep_mask: (B, L) True for peptide token positions
            """
            B, L = sequence_tokens.shape
            device = sequence_tokens.device

            cb_pos = (sequence_tokens == self._chain_break_id).int().argmax(dim=1)  

            col_idx = torch.arange(L, device=device).unsqueeze(0)  
            cb_pos_expanded = cb_pos.unsqueeze(1)  

            mhc_mask = (col_idx > 0) & (col_idx < cb_pos_expanded)
            mhc_mask = mhc_mask & (sequence_tokens != self._pad_id) & (sequence_tokens != self._chain_break_id)

            pep_mask = (col_idx > cb_pos_expanded)
            pep_mask = pep_mask & (sequence_tokens != self._eos_id) & (sequence_tokens != self._pad_id) & (sequence_tokens != self._chain_break_id)

            return mhc_mask, pep_mask

    def extract_features_from_embeddings(
            self,
            sequence_tokens: torch.Tensor,
            embeddings: torch.Tensor,
            return_details: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
            """
            Pool features from precomputed token embeddings.

            Args:
                sequence_tokens: (B, L) token IDs including BOS/EOS.
                embeddings: (B, L, d_model) token embeddings from the backbone.
                return_details: If True, return pooling intermediates needed for
                    explainability.

            Returns:
                feats: (B, feat_dim)
                details (optional): dict with pooling mask / weights / embeddings.
            """
            cls_embedding = embeddings[:, 0, :]  
            mask = self.build_pooling_mask(sequence_tokens)
            attn_weights: torch.Tensor | None = None

            mhc_mask, pep_mask = self._build_separate_masks(sequence_tokens)

            parts = [cls_embedding]
            for region_mask, attn_pool in [
                (mhc_mask, self.mhc_attention_pool),
                (pep_mask, self.pep_attention_pool),
            ]:
                rm_f = region_mask.unsqueeze(-1).float()
                denom = rm_f.sum(dim=1).clamp(min=1.0)
                mean_p = (embeddings * rm_f).sum(dim=1) / denom
                masked_e = embeddings.masked_fill(~region_mask.unsqueeze(-1), float("-inf"))
                max_p = masked_e.max(dim=1).values
                max_p = torch.nan_to_num(max_p, nan=0.0, posinf=0.0, neginf=0.0)
                attn_p = attn_pool(embeddings, region_mask)
                parts.extend([mean_p, max_p, attn_p])

            feats = torch.cat(parts, dim=-1)  

            if return_details:
                details = {
                    "embeddings": embeddings,
                    "mask": mask,
                    "cls_embedding": cls_embedding,
                    "attention_pool_weights": attn_weights,
                }
                return feats, details
            return feats

    def extract_features(
            self,
            sequence_tokens: torch.Tensor,
            return_details: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | None]]:

            if self._family == "esm2":
                attn = (sequence_tokens != self._pool_pad_id).long()
                embeddings = self.backbone(
                    input_ids=sequence_tokens, attention_mask=attn
                ).last_hidden_state
            else:
                embeddings = self.backbone(sequence_tokens=sequence_tokens).embeddings
            return self.extract_features_from_embeddings(
                sequence_tokens, embeddings, return_details=return_details
            )
