import pip
try:
  __import__("lightning")
except ImportError:
  pip.main(['install', "lightning"]) 

import torch
import torch.nn as nn 
import torch.nn.functional as F
import lightning as L

from torch.optim import Adam
from torch.utils.data import TensorDataset, DataLoader

token_to_id = {'what' : 0, 'is' : 1, 'bhaiya' : 2,
               'brilliant' : 3, 'pleasant' : 4, 'not bad' : 5, 'very good' : 6, '<EOS>' : 7,
               }
id_to_token = dict(map(reversed, token_to_id.items()))

inputs = torch.tensor([[token_to_id["what"], 
                        token_to_id["is"], 
                        token_to_id["bhaiya"], 
                        token_to_id["<EOS>"]], 
                       
                       [token_to_id["bhaiya"], 
                        token_to_id["is"], 
                        token_to_id["what"], 
                        token_to_id["<EOS>"]]])
