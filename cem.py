import torch
import torch.nn as nn
import utils
import torch.nn.functional as F

class CEM(nn.Module):
    def __init__(self, obs_shape):
        super().__init__()
        self.feature_extractor = nn.Sequential(
                        nn.Conv2d(obs_shape[0], 32, 3, stride=2),  # 41 x 41
                        nn.ReLU(),
                        nn.Conv2d(32, 32, 3, stride=1),  # 39 x 39
                        nn.ReLU(),
                        nn.Conv2d(32, 32, 3, stride=1),  # 37 x 37
                        nn.ReLU(),
                        nn.Conv2d(32, 32, 3, stride=1),  # 35 x 35
                        )
        self.apply(utils.weight_init)

    def forward(self, obs, prob):
        batch = obs.shape[0]
        embedding = self.feature_extractor(obs)
        embedding = embedding.reshape(batch, -1)


        positive_embedding = embedding[:, :int(embedding.shape[1] / 2)]
        negative_embedding = embedding[:, int(embedding.shape[1] / 2):]

        prob = prob.float()
        concept_embedding = positive_embedding * prob + negative_embedding * (1 - prob)  # [batch, dim / 2]

        one_hot = F.one_hot(prob.detach().long().reshape(-1), num_classes=2)
        concept_embedding = torch.cat([concept_embedding, one_hot], dim=-1)

        return concept_embedding, positive_embedding


class CEMEncoder(nn.Module):
    def __init__(self, obs_shape, object_num, output_channel=16):
        super().__init__()
        self.output_channel = output_channel
        self.repr_dim = 16 * 35 * 35 + 2

        self.cem = nn.ModuleList([CEM(obs_shape) for _ in range(object_num)])

    def forward(self, obs, prob, activation):
        # [batch, channel, H, W]
        obs = obs / 255.0 - 0.5
        concept_embeddings = []
        positive_embeddings = []

        for i in range(len(self.cem)):
            concept_embedding, positive_embedding = self.cem[i](obs, prob[:, [i]])
            concept_embeddings.append(concept_embedding * activation[:, [i]])
            positive_embeddings.append(positive_embedding)

        concept_embeddings = torch.stack(concept_embeddings, dim=1)  # [batch, obj_num, dim]
        concept_embeddings = torch.sum(concept_embeddings, dim=1)  # [batch, dim]
        positive_embeddings = torch.stack(positive_embeddings, dim=1) # # [batch, obj_num, dim]

        return concept_embeddings, positive_embeddings

