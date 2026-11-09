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

print(validation["text"][0])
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
encoded = tokenizer.encode("she just want the best for her family and she will do anything to make sure they are safe and happy")
token_id = np.array(encoded.ids)
tokens = encoded.tokens
target_ids= lambda x: x[1:]
target = target_ids(token_id)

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

        # feed forward layer weights
        self.W1 = np.random.randn(d_model, 256) * 0.02
        self.W2 = np.random.randn(256, d_model) * 0.02
        self.b1 = np.zeros(256)
        self.b2 = np.zeros(d_model)

        # Layer normalization parameters
        self.gamma1 = np.ones(d_model)
        self.beta1 = np.zeros(d_model)

        self.gamma2 = np.ones(d_model)
        self.beta2 = np.zeros(d_model)

# embedding layer has 64 dimension(row for each token) and 50,000 column which is the same number as the vocabulary size(token)
    def embeddings_position(self):
        token_id = np.array(encoded.ids)
        input_tokens = token_id[:-1]

        
        target = token_id[1:]

        #generating the position for each token
        position = np.arange(len(input_tokens))

        # retrieving the corresponding vectors
        token_vector = embeddings_layer[input_tokens]
        position_vector = position_embeddings[position]

        #combinie tokens and positional information
        self.combine_embeddings = token_vector + position_vector

        return self.combine_embeddings

    def layer_normalization(self, combine_embeddings, gamma, beta):
        mean = np.mean(combine_embeddings, axis=-1, keepdims=True)
        variance = np.var(combine_embeddings, axis=-1, keepdims=True)

        normalized = (combine_embeddings - mean) / np.sqrt(variance + 1e-8)

        return normalized * gamma + beta
    
    def attention_layer(self, q, k, v, combine_embeddings):
        query = combine_embeddings @ q
        key = combine_embeddings @ k
        value = combine_embeddings @ v

        # TRANSPOSING K AND GETTING THE ATTENSION SCORE YH
        k_transpose = key.T  # np.transpose(key)
        attention_score = query @ k_transpose

        # scaling the attention score by the square root of head dimension to prevent large values which can lead to vanishing gradients during training
        
        scaled_scores = attention_score / np.sqrt(self.head_dim)

        #masking
        masking = np.triu(np.ones_like(scaled_scores), k=1)
        mask = np.where(masking, -np.inf, scaled_scores)

        # applying softmax
        exponent = np.exp(mask)
        softmax = exponent / np.sum(exponent, axis=1, keepdims=True)
        
        #getting the attention weight/output i.e attention output = softmax(QK^T/ square root of the lenght of k transpose)*V
        attention_output = softmax @ value
        return attention_output
    
    def multi_head(self, normalized):
        head_output = []
        for i in range(self.num_heads):
             output = self.attention_layer(
                self.q_weights[i],
                self.k_weights[i],
                self.v_weights[i],
                normalized
                
            )
             head_output.append(output)

        concatenated = np.concatenate(head_output, axis=1)
        
        final_output = concatenated @ self.w_o
        return final_output
    
    def forward_pass(self):
        combine_embeddings = self.embeddings_position()

        # First LayerNorm
        normalized = self.layer_normalization(
            combine_embeddings, self.gamma1, self.beta1
        )

        # Multi-head attention
        multi_head_output = self.multi_head(normalized)

        # First residual connection
        residual_output = combine_embeddings + multi_head_output

        # Second LayerNorm
        normalized = self.layer_normalization(
            residual_output, self.gamma2, self.beta2
        )

        # FFN
        expanding = normalized @ self.W1 + self.b1

        gelu = 0.5 * expanding * (
            1 + np.tanh(
                np.sqrt(2 / np.pi) *
                (expanding + 0.044715 * expanding**3)
            )
        )

        returning_back_to_original = gelu @ self.W2 + self.b2

        # Second residual connection
        final_output = residual_output + returning_back_to_original

        return final_output
print("TARGET", target)
processing = transformer()
trans_output = processing.forward_pass()

class Train:
    def __init__(self, learning_rate=0.001, epoch=100, batch_size=10,tokenizer_vocabulary=50000, model_dimension=64):
        self.d_model = model_dimension
        self.learning_rate = learning_rate
        self.epoch = epoch
        self.batch_size = batch_size
        self.tokenizer_vocabulary = tokenizer_vocabulary
        self.w_vocab = np.random.randn( self.d_model, self.tokenizer_vocabulary) * 0.02

    def logits(self, trans_output):
        vocabulary_score = trans_output @ self.w_vocab
        return vocabulary_score

    def softmax(self, logits):
        exponent = np.exp(logits)
        softmax_output = exponent / np.sum(exponent, axis=1, keepdims=True)
        return softmax_output
    def cross_entropy_loss(self, softmax_output, target_tokens):
        correct_probabilities = softmax_output[
            np.arange(len(target_tokens)), target_tokens
        ]

        losses = -np.log(np.clip(correct_probabilities, 1e-12, 1.0))

        mean_loss = np.mean(losses)

        return f"Correct Probabilities: {correct_probabilities}, Losses: {losses}, Mean Loss: {mean_loss}"
     
    def next_token_prediction(self):
        logits = self.logits(trans_output)
        softmax_output = self.softmax(logits)
        loss = self.cross_entropy_loss(softmax_output, target)
        return loss

    def vocab_backward(self, trans_output, softmax_output, target_tokens):
        N = len(target_tokens)
        # Create one-hot targets
        Y = np.zeros_like(softmax_output)
        Y[np.arange(N), target_tokens] = 1

        # Gradient of loss with respect to logits
        dZ = (softmax_output - Y) / N

        # Gradient of vocabulary weights
        dW_vocab = trans_output.T @ dZ

        # Gradient flowing back into Transformer
        dH = dZ @ self.w_vocab.T

        return dW_vocab, dH
    def ffn_backward_second_layer(self, gelu_output, dY):
        # Gradient for W2
        dW2 = gelu_output.T @ dY

    # Gradient for b2
        db2 = np.sum(dY, axis=0)

    # Gradient flowing back into GELU
        dG = dY @ self.W2.T

        return dW2, db2, dG

training = Train()
training_output = training.next_token_prediction()





if __name__ == "__main__":
    # Example usage
    transformer_model = transformer()
    output = transformer_model.forward_pass()
    training_output = training.next_token_prediction()
    print("Transformer output:", output)
    print("training output:", training_output)