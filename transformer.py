import torch
import torch.nn as nn 
import torch.nn.functional as F
import lightning as L

from torch.optim import Adam
from torch.utils.data import TensorDataset, DataLoader

token_to_id = {'what' : 0, 'is' : 1, 'bhaiya' : 2,
               'brilliant' : 3, 'pleasant' : 4, 'not bad' : 5, 'very good' : 6, '<EOS>' : 7,
               } #Dictionary mapping tokens 
id_to_token = dict(map(reversed, token_to_id.items())) # Reverse mapping from id to token

inputs = torch.tensor([[token_to_id["what"], 
                        token_to_id["is"], 
                        token_to_id["bhaiya"], 
                        token_to_id["<EOS>"],
                        token_to_id["brilliant"]], 
                       
                       [token_to_id["bhaiya"], 
                        token_to_id["is"], 
                        token_to_id["what"], 
                        token_to_id["<EOS>"],
                        token_to_id["brilliant"]]]) # Input tensor of shape (2, 5)

labels = torch.tensor([[token_to_id["is"], 
                        token_to_id["bhaiya"], 
                        token_to_id["<EOS>"], 
                        token_to_id["brilliant"],
                        token_to_id["<EOS>"]], 

                       [token_to_id["is"], 
                        token_to_id["what"],
                        token_to_id["<EOS>"],
                        token_to_id["brilliant"], 
                        token_to_id["<EOS>"]]]) # Labels tensor of shape (2, 5)
dataset = TensorDataset(inputs, labels) # Creating a dataset from input and label tensors 
dataloader = DataLoader(dataset) # Creating a dataloader from the dataset

class PositionEncoding(nn.Module):
    
    def __init__(self, d_model = 2, max_len = 6): # d_model is embedding dimension, max_len is maximum length of input sequence

        super().__init__()
        pe = torch.zeros(max_len, d_model) # Positional encoding matrix of shape (max_len, d_model)    
        position = torch.arange(start = 0, end = max_len, step = 1).float().unsqueeze(1) # Shape (max_len, 1)
        embedding_index = torch.arange(start = 0, end = d_model, step = 2).float() # Shape (d_model/2,)
        div_term = 1 / torch.tensor(10000.0) ** (embedding_index / d_model)  # Computes the positional encodings using sine and cosine functions
        pe[ :, 0 :: 2] = torch.sin(position * div_term) 
        pe[ :, 1 :: 2] = torch.cos(position * div_term) 
        self.register_buffer('pe', pe) # Registering pe as a buffer so that it is saved and moved with the model

    def forward(self, word_embeddings): # word_embeddings is of shape (seq_len, d_model)
        return word_embeddings + self.pe[ : word_embeddings.size(0), :]
    
class Attention(nn.Module): 
    
    def __init__(self, d_model = 2): # d_model is the dimension of the model (embedding dimension)
        super().__init__()
        self.d_model = d_model # Storing d_model as an instance variable
        self.W_q = nn.Linear(in_features = d_model, out_features = d_model, bias = False) 
        self.W_k = nn.Linear(in_features = d_model, out_features = d_model, bias = False)
        self.W_v = nn.Linear(in_features = d_model, out_features = d_model, bias = False)
        self.row_dim = 0
        self.col_dim = 1

        
    def forward(self, encodings_for_q, encodings_for_k, encodings_for_v, mask = None): # encodings_for_q, encodings_for_k, encodings_for_v are of shape (seq_len, d_model)
        q = self.W_q(encodings_for_q)
        k = self.W_k(encodings_for_k)
        v = self.W_v(encodings_for_v)
        sims = torch.matmul(q, k.transpose(dim0 = self.row_dim, dim1 = self.col_dim)) # Shape (seq_len, seq_len)
        scaled_sims = sims / torch.tensor(k.size(self.col_dim) ** 0.5) # Scaling the similarity scores
        
        if mask is not None:
            scaled_sims = scaled_sims.masked_fill(mask = mask, value = -1000000000) # Masking out the positions where mask is True by assigning a large negative value

        attention_percents = F.softmax(scaled_sims, dim = self.col_dim)
        attention_scores = torch.matmul(attention_percents, v)   
        return attention_scores
    
class DecoderOnlyTransformer(L.LightningModule):
    
    def __init__(self, num_tokens = 7, d_model = 2, max_len = 6): # num_tokens is the size of the vocabulary, d_model is the embedding dimension, max_len is the maximum length of input sequence
        super().__init__()
        self.we = nn.Embedding(num_embeddings = num_tokens, embedding_dim = d_model) # Word embedding layer    
        self.pe = PositionEncoding(d_model = d_model, max_len = max_len) # Positional encoding layer
        self.self_attention = Attention(d_model = d_model) # Self-attention layer
        self.fc_layer = nn.Linear(in_features = d_model, out_features = num_tokens) # Fully connected layer to project to vocabulary size
        self.loss = nn.CrossEntropyLoss() # Cross-entropy loss for language modeling
 
    def forward(self, token_ids):
        word_embeddings = self.we(token_ids)  
        position_encoded = self.pe(word_embeddings)        
        mask = torch.tril(torch.ones((token_ids.size(dim=0), token_ids.size(dim=0)), device=self.device))
        mask = mask == 0
        self_attention_values = self.self_attention(position_encoded,
                                                    position_encoded,
                                                    position_encoded,
                                                    mask = mask)
        residual_connection_values = position_encoded + self_attention_values 
        fc_layer_output = self.fc_layer(residual_connection_values)  
        return fc_layer_output
    
    def configure_optimizers(self):
        return Adam(self.parameters(), lr = 0.1)

    def training_step(self, batch, batch_idx):
        input_tokens, label_tokens = batch
        output = self.forward(input_tokens[0])
        loss = self.loss(output, labels[0])
        return loss

model = DecoderOnlyTransformer(num_tokens = len(token_to_id), d_model = 2, max_len = 6)

trainer = L.Trainer(max_epochs = 10)
trainer.fit(model, train_dataloaders = dataloader)

model_input = torch.tensor([token_to_id["what"], 
                            token_to_id["is"], 
                            token_to_id["bhaiya"], 
                            token_to_id["<EOS>"]])
input_length = model_input.size(dim = 0)
predictions = model(model_input)
predicted_id = torch.tensor([torch.argmax(predictions[-1, : ])])
predicted_ids = predicted_id
max_length = 6

for i in range(input_length, max_length):
    if (predicted_id == token_to_id["<EOS>"]):
        break

    model_input = torch.cat((model_input, predicted_id)) 
    predictions = model(model_input) 
    predicted_id = torch.tensor([torch.argmax(predictions[-1, : ])])
    predicted_ids = torch.cat((predicted_ids, predicted_id))

print("\n\nPredicted Tokens:")
print("\t" + " ".join([id_to_token[id.item()] 
                       for id in predicted_ids]))
print("\n\n")



                                                                     