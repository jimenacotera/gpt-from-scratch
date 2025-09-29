import torch
import torch.nn as nn
from torch.nn import functional as F

# Hyperparameters 
block_size = 256 # define max context length to predict n+1 th char
split_ratio = 0.9 # train vs eval
batch_size = 64
max_iters = 5000
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
eval_interval = 500
n_embed = 64 # number of embedding dimensions

torch.manual_seed(1234)

n_head = 6
# head_size = n_embed//n_head # size of the head of self-attention 
n_layers = 3
dropout = 0.2


## 1. Data Input
# Using the quijote as data
with open('quijote.txt', 'r', encoding='utf-8') as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab_size = len(chars)


## 2. Character Encoding
# TODO possible extension BPE tokeniser like tiktoken
# mapping from char to int
chartoi = {ch:i for i,ch in enumerate(chars)}
# mapping from int to char
itochar = {i:ch for i,ch in enumerate(chars)}
# define encoder and decoder
encode = lambda s: [chartoi[char] for char in s]
decode = lambda l: ''.join([itochar[i] for i in l])

# encode dataset
data = torch.tensor(encode(text), dtype=torch.long)

# split data
split = int(split_ratio*len(data)) #training vs eval
train_data = data[:split]
val_data = data[split:]


# ## 3. Batch Training
def get_batch(split):
    '''
    Generate small bunch of data and return inputs x and targets y
    ''' 
    data = train_data if split == 'train' else val_data
    #first generate random offsets ix to generate chunks with those offsets
    ix = torch.randint(len(data) - block_size, (batch_size, ))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    # we stack them into rows in a 4x8 tensor
    x, y = x.to(device), y.to(device)
    return x,y



@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval() 
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x_eval, y_eval = get_batch(split)
            logits, loss = model(x_eval, y_eval)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out



'''
implementing a single self-attention head
Key,Query and value implemented in linear layers

Implementing a decoder block
Information should only flow from the previous context to the current time step 
Future information not taken into account

without softmax the weights range from negative to positive high values
we want the weights to lie between 0 and 1 so we use softmax

nodes at the nth position will not want to aggregate anything 
from n + m positions for all possible m
so we mask the upper right  triangle
we normalise the distribution with softmax

weights tells us how much to aggregate of past tokens


weights to be divided by 1/sqrt(head size)
we want the weights to be diffuse especially at initialisation 

if the weights have very positive or very negative values initially, softmax will end up 
resembling a one hot encoding

Feedforward layer: multi layer perceptron

'''


class Head(nn.Module):
    def __init__(self, head_size): 
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        # Assign buffer to module object
        self.register_buffer('tril', torch.tril(torch.ones(block_size,block_size)))
        self.dropout = nn.Dropout(dropout)
    def forward(self,x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        # weights represents the affinities between tokens
        # also known as attention scores 
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5
        # decoder block so attention is only 
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        #apply the weights to obtain output
        out = wei @ self.value(x)
        return out

'''
Basically multiple heads of self attention in parallel
'''
class MultipleHeadAttention(nn.Module):
    def __init__(self,num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size*num_heads,n_embed)
        self.dropout = nn.Dropout(dropout)
    def forward(self,x):
        out =  torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out)) #projection is just linear transformation of outcome of heads
        return out

'''
Feedforward module:
linear layer + nonlinear layer

Inner layers multiplied by 4 in terms of channel sizes
Dimension of inner layer is scaled up by 4
Dropout 
'''
class Feedforward(nn.Module):
    def __init__(self, n_embed):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed,4 *n_embed), #So going to ffw multiply by 4
            nn.ReLU(),
            #projection layer going back into residual pathway
            nn.Linear(4 * n_embed,n_embed), # multiply input by 4 which is scaled down
            nn.Dropout(dropout),
        )
        
    def forward(self,x):
        return self.net(x)

'''
Rightmost part of the AAYN paper diagram 
excluding cross-attention.
Intersperses communication and then computation

Residual connections implemented by addition in forward()

Layernorm applied before transformation
instead of after like in AAYN paper
'''
class Block(nn.Module):
    def __init__(self, n_embed, num_heads):
        super().__init__()
        head_size = n_embed//num_heads
        self.sa = MultipleHeadAttention(num_heads, head_size)
        self.ffwd = Feedforward(n_embed)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self,x):
        x = x + self.sa(self.ln1(x)) 
        x = x + self.ffwd(self.ln2(x))
        return x



'''
Bigram Language Model with multi-headed self attention
'''
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # bigram pairs pre-defined in embedding table
        # each token
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        # embed the positoins 
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        # self attention head
        # self.sa_heads = MultipleHeadAttention(4, n_embed//4)
        # self.ffwd = Feedforward(n_embed)
        self.blocks = nn.Sequential(*[Block(n_embed,num_heads=n_head)for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(n_embed)
        # linear layer needed to go from token embedding to logics
        self.lm_head = nn.Linear(n_embed, vocab_size) # Linear layer of interaction

    def forward(self, idx, targets = None):
        '''
        Returns (B x T x C) torch.nn.Embedding object
        B (batch) = batch size = 4
        T (time) = block size = 8
        C (channels) = vocab size

        Using negative log likelihood for loss
        '''
        # we don't get logits 
        B, T = idx.shape
        token_embedding =  self.token_embedding_table(idx)  #dims B x T x C 
        #create T x C positional embedding table
        position_embedding = self.position_embedding_table(torch.arange(T, device=device))
        # x to hold token identities and the positions at which they occurr
        x = token_embedding + position_embedding # B x T x C
        # once we've encoded information with token and pos embeddings,
        # we feed it into self attention head
        # output of that goes into the decoder (language modelling head)
        # and created the logits
        # x = self.sa_heads(x)
        # x = self.ffwd(x)
        x = self.blocks(x)
        logits = self.lm_head(x) # dims B x T x vocab_size
    
        if targets is None: 
            loss = None
        else:
            # Pytorch functional cross entropy requires C x B x T dimension
            # so here we transform it
            B,T,C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss
    
    def generate(self,idx, max_new_tokens):
        '''
        idx: context of some characters in a batch of dimension B x T
        generates tokens iteratively 

        idx will be cropped to block_size length 
        '''
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond) # get predictions given the context
            last_logits = logits[:, -1, :] # get logits at last time step of dims B x C
            probabilities = F.softmax(last_logits, dim= -1 )
            idx_next = torch.multinomial(probabilities, num_samples=1) # sample a B x 1 tensor
            # append sampled tensor
            idx = torch.cat((idx, idx_next), dim = 1) 
        return idx

 


##

x_train, y_train = get_batch('train')
# print(x_train.shape)
# print(x_train)


model = BigramLanguageModel()
m = model.to(device)
logits, loss = m(x_train, y_train)
# print(logits.shape)
# print(loss) # we expect the loss to be around 1/ln(vocab_size), we may get higher loss right now


# ### 4.1 Bigram generation

# 0 1x1 tensor
context = torch.zeros((1,1) , dtype=torch.long)
max_new_tokens = 100

generation = m.generate(context, max_new_tokens)[0]
# print(decode(generation.tolist()))



# ### 4.2 Bigram Model Training
# Using Adam Optimiser for convergence

optimiser = torch.optim.AdamW(m.parameters(), lr = learning_rate)


for iter in range(max_iters):

    if iter % eval_interval == 0: 
        loss = estimate_loss()
        print(f"[INFO] step {iter}: train loss is: {loss['train']}, validation loss is: {loss['val']}.")
    #sample one batch 
    xb, yb = get_batch('train')
    # find loss
    logits, loss = m(xb, yb)
    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    optimiser.step()

print(loss.item())


# Generate some text with trained bigram model
context = torch.zeros((1,1) , dtype=torch.long, device=device)
max_new_tokens = 300
generation = m.generate(context, max_new_tokens)[0]
print(decode(generation.tolist()))




