import pandas as pd
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import math
import matplotlib.pyplot as plt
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
    def __init__(self, d_model=64, num_heads=4):
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        assert d_model % num_heads == 0
        
        # Each head gets independent Q, K and V weights
        self.q_weights = [
            np.random.randn(d_model, self.head_dim) * 0.02
            for _ in range(num_heads)
        ]
        
        self.k_weights = [
            np.random.randn(d_model, self.head_dim) * 0.02
            for _ in range(num_heads)
        ]
        
        self.v_weights = [
            np.random.randn(d_model, self.head_dim) * 0.02
            for _ in range(num_heads)
        ]

        self.w_o = np.random.randn(d_model, d_model) * 0.02
        
        
# embedding layer has 64 dimension(row for each token) and 50,000 column which is the same number as the vocabulary size(token)
    def embeddings_position(self):
        token_id = np.array(encoded.ids)

        #generating the position for each token
        position = np.arange(len(token_id))

        # retrieving the corresponding vectors
        token_vector = embeddings_layer[token_id]
        position_vector = position_embeddings[position]

        #combinie tokens and positional information
        combine_embeddings = token_vector + position_vector

        plt.figure(figsize=(12, 6))
        plt.imshow(combine_embeddings, aspect="auto", cmap="viridis")
        plt.colorbar(label="Embedding value")
        plt.xlabel("Embedding dimensions")
        plt.ylabel("Token position")
        plt.title("Combined Token + Positional Embeddings")

        plt.show()
        return combine_embeddings 
    
    def attention_layer(self, q, k, v, combine_embeddings=combine_embeddings):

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

        # applying softmax

        exponent = np.exp(mask)
        softmax = exponent / np.sum(exponent, axis=1, keepdims=True)
        #getting the attention weight/output i.e attention output = softmax(QK^T/ square root of the lenght of k transpose)*V

        attention_output = softmax @ value
        return attention_output
    
    def multi_head(self, combine_embeddings=combine_embeddings):
        head_output = []
        for i in range(self.num_heads):
             output = self.attention_layer(
                self.q_weights[i],
                self.k_weights[i],
                self.v_weights[i]
            )
             head_output.append(output)

        concatenated = np.concatenate(head_output, axis=1)
        
        self.final_output = concatenated @ self.w_o
        return self.final_output

    def forward_pass(self):
        W1 = np.random.randn(64, 256) * 0.02
        W2 = np.random.randn(256, 64) * 0.02
        b1 = np.zeros(256)
        b2 = np.zeros(64)
        
        expanding = self.final_output @ W1 + b1
        gelu = expanding/2 * (1 + np.tanh(np.sqrt(2/np.pi) * (expanding + 0.044715 * expanding**3)))
        returning_back_to_original = gelu @ W2 + b2
        return returning_back_to_original

    def layer_normalization(self):
        forward_pass_output = self.forward_pass()
        mean = np.mean(forward_pass_output, axis=-1, keepdims=True)
        variance = np.var(forward_pass_output, axis=-1, keepdims=True)
        normalized = (forward_pass_output - mean) / (np.sqrt(variance + 1e-8))
        gama = np.ones(64)
        beta = np.zeros(64)
        scaled = normalized * gama 
        layer_normalized_output = scaled + beta
        return f"layer_normalized_output: {layer_normalized_output}\nlayer_normalized_output shape: {layer_normalized_output.shape}\n normalized: {normalized}\n normalized shape: {normalized.shape}\n mean: {mean}\n variance: {variance}"
    def output(self):
        pass
    def backpropagation(self):
        pass

processing = transformer()
one_head = processing.attention_layer(weight_query, weight_key, weight_value)
heads = processing.multi_head()
embeddings = processing.embeddings_position()
lord = processing.forward_pass()
#print("ONE HEAD", one_head)
#print("HEADS", heads)
#print("FINAL OUTPUT", lord)
layer_normalized = processing.layer_normalization()
print(layer_normalized)