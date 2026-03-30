"""
GraphSAGE model implementation for basket prediction.

This module implements a GraphSAGE-like model adapted for the existing
user-basket-item recommendation pipeline. It follows the same style as
MITGNNModel and includes configurable prediction heads (dot_product or mlp).
"""

import logging
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_model import BaseModel
from .components import GraphConvolution
from utils.config import Config

logger = logging.getLogger(__name__)


class GraphSAGEModel(BaseModel):
    """
    GraphSAGE variant for basket recommendation.

    This model uses multiple GraphConvolution layers to compute node embeddings
    over a combined heterogeneous user-basket-item adjacency structure and then
    scores items by user+basket context.
    """

    def __init__(self, config: Config, data_config: Dict[str, Any]):
        self.adj_type = config.model.adj_type
        self.prediction_method = getattr(config.model, 'prediction_method', 'dot_product')
        self.agg_method = getattr(config.model, 'aggregator', 'mean')
        self.adj_matrices = data_config.get('adj_matrices', {})

        # initialize BaseModel (embeddings + _init_variant_components)
        super(GraphSAGEModel, self).__init__(config, data_config)

        logger.info(
            f"GraphSAGEModel initialized: layers={self.layer_sizes}, "
            f"agg_method={self.agg_method}, prediction_method={self.prediction_method}"
        )

    def _init_variant_components(self) -> None:
        """Initialize GraphSAGE-specific layers."""
        # Build sequential graph conv layers
        self.sage_layers = nn.ModuleList()
        in_dim = self.embed_size
        for out_dim in self.layer_sizes:
            self.sage_layers.append(
                GraphConvolution(
                    in_features=in_dim,
                    out_features=out_dim,
                    activation='relu',
                    dropout=self.dropout
                )
            )
            in_dim = out_dim

        # Prediction head
        final_dim = self.layer_sizes[-1] if self.layer_sizes else self.embed_size
        if self.prediction_method == 'mlp':
            self.prediction_head = nn.Sequential(
                nn.Linear(final_dim * 3, final_dim * 2),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(final_dim * 2, final_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(final_dim, 1)
            )
        else:
            self.prediction_head = None

        # Preprocess adjacency
        self._process_adjacency_matrices()

        logger.info("GraphSAGE components initialized")

    def _process_adjacency_matrices(self) -> None:
        """Convert adjacency matrices to torch sparse tensors."""
        self.sparse_adj = {}

        combined = self.adj_matrices.get('norm_adj_combined') or self.adj_matrices.get('adj_combined')
        if combined is not None:
            self.sparse_adj['norm_adj_combined'] = self._create_sparse_tensor(combined)
            logger.info("GraphSAGE using pretrained norm_adj_combined from data_config")
        else:
            self.sparse_adj['norm_adj_combined'] = None
            logger.warning("No combined adjacency matrix found; GraphSAGE will use identity adjacency")

    def _create_sparse_tensor(self, scipy_sparse_matrix):
        """Convert scipy sparse matrix to PyTorch sparse tensor."""
        coo_matrix = scipy_sparse_matrix.tocoo()
        indices = torch.stack([
            torch.from_numpy(coo_matrix.row.astype('int64')),
            torch.from_numpy(coo_matrix.col.astype('int64'))
        ])
        values = torch.from_numpy(coo_matrix.data.astype('float32'))
        sparse_tensor = torch.sparse_coo_tensor(
            indices, values, coo_matrix.shape, dtype=torch.float32
        )
        return sparse_tensor.coalesce()

    def _get_combined_adjacency(self, num_nodes: int):
        adj = self.sparse_adj.get('norm_adj_combined')
        if adj is not None:
            return adj
        return torch.eye(num_nodes, device=self.user_embedding.weight.device).to_sparse()

    def _apply_graphsage(self) -> Dict[str, torch.Tensor]:
        """Run GraphSAGE-like message passing to get enhanced embeddings."""
        user_emb = self.user_embedding.weight
        basket_emb = self.basket_embedding.weight
        item_emb = self.item_embedding.weight

        combined = torch.cat([user_emb, basket_emb, item_emb], dim=0)
        adj = self._get_combined_adjacency(combined.size(0))

        layer_outputs = [combined]
        x = combined

        for layer in self.sage_layers:
            x = layer(x, adj)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            layer_outputs.append(x)

        final_emb = torch.mean(torch.stack(layer_outputs, dim=0), dim=0)

        enhanced_user_emb = final_emb[: self.n_users]
        enhanced_basket_emb = final_emb[self.n_users : self.n_users + self.n_baskets]
        enhanced_item_emb = final_emb[self.n_users + self.n_baskets :]

        return {
            'user': enhanced_user_emb,
            'basket': enhanced_basket_emb,
            'item': enhanced_item_emb
        }

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        user_ids = batch.get('user_id')
        basket_ids = batch.get('basket_id')
        item_ids = batch.get('item_id')
        neg_item_ids = batch.get('neg_item_id')

        if user_ids is None or basket_ids is None or item_ids is None:
            raise ValueError("Batch must contain user_id, basket_id, and item_id")

        enhanced = self._apply_graphsage()

        user_emb = enhanced['user'][user_ids]
        basket_emb = enhanced['basket'][basket_ids]
        item_emb = enhanced['item'][item_ids]

        if self.prediction_method == 'dot_product':
            ctx = user_emb + basket_emb
            predictions = torch.sum(ctx * item_emb, dim=-1)
        else:
            combined = torch.cat([user_emb, basket_emb, item_emb], dim=-1)
            predictions = self.prediction_head(combined).squeeze(-1)

        output = {
            'predictions': predictions,
            'logits': predictions,
            'user_embeddings': user_emb,
            'basket_embeddings': basket_emb,
            'item_embeddings': item_emb,
            'enhanced_embeddings': enhanced
        }

        if neg_item_ids is not None:
            neg_item_emb = enhanced['item'][neg_item_ids]
            if self.prediction_method == 'dot_product':
                neg_scores = torch.sum((user_emb + basket_emb) * neg_item_emb, dim=-1)
            else:
                neg_combined = torch.cat([user_emb, basket_emb, neg_item_emb], dim=-1)
                neg_scores = self.prediction_head(neg_combined).squeeze(-1)
            output.update(pos_scores=predictions, neg_scores=neg_scores, neg_item_embeddings=neg_item_emb)

        return output

    def get_all_item_scores(self, user_ids: torch.Tensor, basket_ids: torch.Tensor) -> torch.Tensor:
        enhanced = self._apply_graphsage()
        user_emb = enhanced['user'][user_ids]
        basket_emb = enhanced['basket'][basket_ids]
        all_item_emb = enhanced['item']

        ctx = user_emb + basket_emb
        if self.prediction_method == 'dot_product':
            return torch.matmul(ctx, all_item_emb.transpose(0, 1))

        # MLP path is more expensive; compute per chunk
        batch_size = user_emb.size(0)
        n_items = all_item_emb.size(0)
        chunk_size = 512
        all_scores = []
        for i in range(0, n_items, chunk_size):
            item_chunk = all_item_emb[i : i + chunk_size]
            user_expand = user_emb.unsqueeze(1).expand(-1, item_chunk.size(0), -1)
            basket_expand = basket_emb.unsqueeze(1).expand(-1, item_chunk.size(0), -1)
            item_expand = item_chunk.unsqueeze(0).expand(batch_size, -1, -1)

            flat = torch.cat([
                user_expand.reshape(-1, user_emb.size(-1)),
                basket_expand.reshape(-1, basket_emb.size(-1)),
                item_expand.reshape(-1, item_emb.size(-1))
            ], dim=-1)
            chunk_scores = self.prediction_head(flat).squeeze(-1)
            all_scores.append(chunk_scores.view(batch_size, -1))

        return torch.cat(all_scores, dim=1)


if __name__ == "__main__":
    # quick sanity check
    from pathlib import Path
    import sys

    sys.path.append(str(Path(__file__).parent.parent))

    dummy_config = Config(
        model=dict(variant='graphsage', embed_size=32, layer_sizes=[32, 32], adj_type='norm', prediction_method='dot_product'),
        data=dict(data_path='data', datagroup='grocery', dataset='groceries'),
        training=dict(lr=0.001, dropout=0.1, loss_type='bpr'),
        evaluation=dict(),
        system=dict()
    )

    data_config = {'n_users': 10, 'n_baskets': 20, 'n_items': 100, 'adj_matrices': {}}
    model = GraphSAGEModel(dummy_config, data_config)

    batch = {
        'user_id': torch.randint(0, 10, (8,)),
        'basket_id': torch.randint(0, 20, (8,)),
        'item_id': torch.randint(0, 100, (8,))
    }
    out = model(batch)
    print('GraphSAGEModel output keys:', list(out.keys()))
    print('predictions shape:', out['predictions'].shape)
