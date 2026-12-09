import torch


def load_data(path="input.txt"):
    # Open the File and Read
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # Get the characters
    chars = sorted(set(text))

    # Create lookup tables
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}

    # Tokenize the Text
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

    # Split the Data for Train
    n = int(0.9 * len(data))

    # return the dataset
    return {
        "train": data[:n],
        "val": data[n:],
        "vocab_size": len(chars),
        "encode": lambda s: [stoi[c] for c in s],
        "decode": lambda ids: "".join(itos[i] for i in ids),
    }


def get_batch(data, batch_size, sequence_length, generator):
    
    starts = torch.randint(len(data) - sequence_length - 1, (batch_size,), generator=generator)
    
    # input sequence 
    x = torch.stack([data[s: s + sequence_length]  for s in starts]) # shape: (batch_size, sequence_length)
    
    # target
    y = torch.stack([data[s + 1 : s + sequence_length + 1] for s in starts])
    
    return x,y
    