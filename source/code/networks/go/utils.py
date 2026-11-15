import numpy as np
import torch
import source

from ... import rl
from ...simulators import go_env

def choose_action(policy, board, T=0):
    board_tensor = torch.as_tensor(board).long().unsqueeze(0)
    with torch.no_grad():
        logits = policy(board_tensor)[0]
    legal = go_env.legal_mask(board)
    legal_tensor = torch.as_tensor(legal, dtype=torch.bool, device=logits.device)
    masked_logits = logits.clone()
    masked_logits[~legal_tensor] = float("-inf")
    return rl.utils.sample_action(masked_logits, T=T)
