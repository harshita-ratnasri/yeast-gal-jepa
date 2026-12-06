"""CPU-sized trainable JEPA and its architecture-matched direct control."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn.functional import mse_loss


class ProfilePredictor(nn.Module):
    def __init__(self, profile_size, gene_count):
        super().__init__()
        latent_size = 4
        self.encoder = nn.Sequential(
            nn.Linear(profile_size, 32), nn.GELU(), nn.Linear(32, latent_size)
        )
        self.predictor = nn.Sequential(
            nn.Linear(gene_count * (latent_size + 1), 32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.GELU(),
            nn.Linear(32, latent_size),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, 32), nn.GELU(), nn.Linear(32, profile_size)
        )

    def predict_embedding(self, single_profiles, interventions):
        context = self.encoder(single_profiles).flatten(start_dim=1)
        return self.predictor(torch.cat((context, interventions), dim=1))

    def forward(self, single_profiles, interventions):
        return self.decoder(self.predict_embedding(single_profiles, interventions))


def fit_neural_models(train_inputs, train_profiles, query_inputs, fraction_scales, seed):
    """Return paired predictions using the same initialization and validation rows."""
    context, actions = (torch.as_tensor(part, dtype=torch.float32) for part in train_inputs)
    queries = tuple(torch.as_tensor(part, dtype=torch.float32) for part in query_inputs)
    outcomes = torch.as_tensor(train_profiles, dtype=torch.float32)
    weights = torch.as_tensor(fraction_scales, dtype=torch.float32)
    indices = torch.randperm(len(outcomes), generator=torch.Generator().manual_seed(seed))
    validation_size = len(outcomes) // 10
    val_rows, train_rows = indices[:validation_size], indices[validation_size:]

    predictions = {}
    for name in ("Trainable JEPA", "Matched direct"):
        torch.manual_seed(seed)
        model = ProfilePredictor(outcomes.shape[1], actions.shape[1])
        teacher = deepcopy(model.encoder).requires_grad_(False) if name == "Trainable JEPA" else None
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0001)
        batch_rng = torch.Generator().manual_seed(seed + 100)
        best_error = float("inf")
        best_weights = deepcopy(model.state_dict())
        stale_epochs = 0

        for _ in range(160):
            model.train()
            order = torch.randperm(len(train_rows), generator=batch_rng)
            for batch in train_rows[order].split(256):
                target = outcomes[batch]
                predicted = model.predict_embedding(context[batch], actions[batch])
                if teacher is None:
                    loss = mse_loss(model.decoder(predicted), target)
                else:
                    with torch.no_grad():
                        target_embedding = teacher(target)
                    # The target-side reconstruction trains the readout. A
                    # variance floor discourages shrinking the latent scale.
                    online_target = model.encoder(target)
                    reconstruction = model.decoder(online_target)
                    deviation = (online_target.var(dim=0, correction=0) + 1e-4).sqrt()
                    variance_penalty = (0.5 - deviation).clamp_min(0).mean()
                    loss = (
                        mse_loss(predicted, target_embedding)
                        + mse_loss(reconstruction, target)
                        + 0.1 * variance_penalty
                    )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if teacher is not None:
                    with torch.no_grad():
                        parameters = zip(teacher.parameters(), model.encoder.parameters())
                        for target_param, online_param in parameters:
                            target_param.lerp_(online_param, 0.01)

            model.eval()
            with torch.no_grad():
                validation = model(context[val_rows], actions[val_rows])[:, :2]
                error = ((validation - outcomes[val_rows, :2]).abs() * weights).mean().item()
            if error < best_error - 0.00001:
                best_error = error
                best_weights = deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs == 25:
                    break

        model.load_state_dict(best_weights)
        with torch.no_grad():
            predictions[name] = model(*queries).numpy()
    return predictions
