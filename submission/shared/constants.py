import torch

EN_MEAN = torch.tensor([32.92863583] * 3).view(1, 3, 1, 1, 1)
EN_STD = torch.tensor([50.41129447] * 3).view(1, 3, 1, 1, 1)
