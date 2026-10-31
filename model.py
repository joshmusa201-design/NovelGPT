import pandas as pd
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import json
import math

# loading the dataset
train_1 = pd.read_parquet('C:\\Users\\LENOVO\\Desktop\\Athen_ai\\train-00000-of-00004-2d5a1467fff1081b.parquet')
train_2 = pd.read_parquet("C:\\Users\\LENOVO\\Desktop\\Athen_ai\\train-00001-of-00004-5852b56a2bd28fd9.parquet")
validation = pd.read_parquet("C:\\Users\\LENOVO\\Desktop\\Athen_ai\\validation-00000-of-00001-869c898b519ad725.parquet")

embeddings_layer = np.random.rand(50000, 64) 
position_embeddings = np.random.rand(256, 64)
weight_query = np.random.randn(64, 32) * 0.02
weight_key = np.random.randn(64, 32) * 0.02
weight_value = np.random.randn(64, 32)* 0.02


print(weight_query)
print()
print(weight_key)


# Create a new BPE tokenizer
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()

trainer = BpeTrainer(special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"], vocab_size=50000)

# Stream the actual story text from both training datasets
def story_iterator():
    for df in (train_1, train_2):
        for text in df["text"].dropna():
            yield str(text)
            
# Train the tokenizer
tokenizer.train_from_iterator( story_iterator(), trainer=trainer, length=len(train_1) + len(train_2))


# Save the trained tokenizer
tokenizer.save( r"C:\Users\LENOVO\Desktop\Athen_ai\novelgpt_tokenizer.json")



tokenizer = Tokenizer.from_file(r"C:\Users\LENOVO\Desktop\Athen_ai\novelgpt_tokenizer.json")

# Test it
encoded = tokenizer.encode("nigeria is located at where?")
token_id = np.array(encoded.ids)
tokens = encoded.tokens

#generating the position for each token
position = np.arange(len(token_id))

# retrieving the corresponding vectors
token_vector = embeddings_layer[token_id]
position_vector = position_embeddings[position]

#combinie tokens and positional information
combine_embeddings = token_vector + position_vector

print("tokens", tokens)
print()
print("token ids", token_id)
print()
print("token_vector", token_vector)
print()
print("position_vector", position_vector)
print()
print("embeddings", embeddings_layer)
print()
print("position layer", position_embeddings)
print()
print("combine_embeddings", combine_embeddings)


print("Vocabulary size:", tokenizer.get_vocab_size())

class transformer:
    def __init__(self, embeddings):
        self.embeddins = embeddings
    # embedding layer has 64 dimension(row for each token) and 50,000 column which is the same number as the vocabulary size(token)
    def embeddings_position(self):
        token_id = np.array(encoded.ids)
        tokens = encoded.tokens

        #generating the position for each token
        position = np.arange(len(token_id))

        # retrieving the corresponding vectors
        token_vector = embeddings_layer[token_id]
        position_vector = position_embeddings[position]

        #combinie tokens and positional information
        combine_embeddings = token_vector + position_vector
        return combine_embeddings  
    def attention_layer(self, q: float,  k: float, v : float):
        # getting the Q, V , K using Q = XWq, V = XWv, K = XWk
        nb = -0.
        query = combine_embeddings @ q
        key = combine_embeddings @ k
        value = combine_embeddings @ v
        # TRANSPOSING K AND GETTING THE ATTENSION SCORE YH
        k_transpose = np.transpose(key)
        attention_score = query @ k_transpose
        key_root = math.sqrt(len(k_transpose))
        scaled_scores = attention_score / key_root
        masking = np.triu(np.ones_like(scaled_scores), k=1)
        mask = np.where(masking, -np.inf, scaled_scores)
        #row_max = np.max(mask, axis=1, keepdims=True)
        #shifted_mask = mask - row_max

        exponent = np.exp(mask)
        softmax = exponent / np.sum(exponent, axis=1, keepdims=True)
        #applying softmax
        #exponent = np.exp()
        #softmax =  np.sum(exponent, axis=1, keepdims=True)
        return f"softmax{softmax}\nMASK_SCORE {mask}\n EXPONENT {exponent}" #ROW MASK{row_max}\n SHIFTED MASK {shifted_mask}\n EXPONENT{exponent}"
    
    
    def attention_2layer(self):
        pass
    def forward_pass(self):
        pass
    def output(self):
        pass

processing = transformer(13)
attention = processing.attention_layer(weight_query, weight_key, weight_value)
print(attention)

