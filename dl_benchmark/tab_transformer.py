"""A supervised PyTorch TabTransformer with a train-fitted tabular encoder."""

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class TabTransformer(nn.Module):
    def __init__(self, cardinalities, numeric_width, width, layers, dropout):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(size, width) for size in cardinalities])
        layer = nn.TransformerEncoderLayer(width, nhead=4, dim_feedforward=2 * width,
                                           dropout=dropout, activation="gelu", batch_first=True)
        self.attention = nn.TransformerEncoder(layer, num_layers=layers)
        self.final = nn.Sequential(nn.LayerNorm(len(cardinalities) * width + numeric_width),
                                   nn.Linear(len(cardinalities) * width + numeric_width, 2 * width),
                                   nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * width, 1))

    def forward(self, categories, numeric):
        tokens = torch.stack([embedding(categories[:, column]) for column, embedding in enumerate(self.embeddings)], dim=1)
        context = self.attention(tokens).flatten(1)
        return self.final(torch.cat([context, numeric], dim=1)).squeeze(1)


class TabTransformerModel:
    def __init__(self, categorical, numeric, classification, params, seed, device):
        self.categorical = list(categorical)
        self.numeric = list(numeric)
        self.classification = classification
        self.params = params
        self.seed = seed
        self.device = device

    def _tensors(self, frame):
        categories = [frame[name].astype("string").map(levels).fillna(0).to_numpy(dtype=np.int64)
                      for name, levels in zip(self.categorical, self.categories_)]
        numeric = frame[self.numeric].to_numpy(dtype=np.float32, na_value=np.nan)
        missing = ~np.isfinite(numeric)
        scaled = (np.where(missing, self.medians_, numeric) - self.means_) / self.scales_
        numeric = np.concatenate([scaled, missing.astype(np.float32)], axis=1)
        return torch.from_numpy(np.stack(categories, axis=1)), torch.from_numpy(numeric.astype(np.float32))

    def fit(self, frame, target):
        self.categories_ = [{value: index + 1 for index, value in enumerate(sorted(frame[name].astype("string").dropna().unique()))}
                            for name in self.categorical]
        numeric = frame[self.numeric].replace([np.inf, -np.inf], np.nan).astype(float)
        self.medians_ = numeric.median().fillna(0).to_numpy(dtype=np.float32)
        filled = numeric.fillna(pd.Series(self.medians_, index=self.numeric)).to_numpy(dtype=np.float32)
        self.means_ = filled.mean(axis=0)
        self.scales_ = np.where(filled.std(axis=0) > 1e-6, filled.std(axis=0), 1)
        categories, numbers = self._tensors(frame)
        y = np.asarray(target, dtype=np.float32)
        self.target_mean_ = 0.0 if self.classification else float(y.mean())
        self.target_scale_ = 1.0 if self.classification else max(float(y.std()), 1e-6)
        y = (y - self.target_mean_) / self.target_scale_

        torch.manual_seed(self.seed)
        if self.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.network_ = TabTransformer([len(levels) + 1 for levels in self.categories_], numbers.shape[1],
                                       self.params["width"], self.params["layers"], self.params["dropout"]).to(self.device)
        optimizer = torch.optim.AdamW(self.network_.parameters(), lr=self.params["lr"], weight_decay=0.015)
        if self.classification:
            positive_weight = (len(y) - y.sum()) / y.sum() if self.params.get("balanced") else 1.0
            loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(positive_weight), device=self.device))
            self.classes_ = np.array([0, 1])
        else:
            loss = nn.SmoothL1Loss()
        batches = DataLoader(TensorDataset(categories, numbers, torch.from_numpy(y)), batch_size=64,
                             shuffle=True, generator=torch.Generator().manual_seed(self.seed))
        self.network_.train()
        for _ in range(self.params["epochs"]):
            for batch_categories, batch_numbers, labels in batches:
                optimizer.zero_grad(set_to_none=True)
                logits = self.network_(batch_categories.to(self.device), batch_numbers.to(self.device))
                loss(logits, labels.to(self.device)).backward()
                optimizer.step()
        self.network_ = self.network_.eval().cpu()
        return self

    def _output(self, frame):
        categories, numeric = self._tensors(frame)
        with torch.inference_mode():
            return self.network_(categories, numeric)

    def predict_proba(self, frame):
        probability = torch.sigmoid(self._output(frame)).numpy()
        return np.column_stack([1 - probability, probability])

    def predict(self, frame):
        if self.classification:
            return (self.predict_proba(frame)[:, 1] >= 0.5).astype(int)
        return self._output(frame).numpy() * self.target_scale_ + self.target_mean_
