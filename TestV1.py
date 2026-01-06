# ============================================================
# Tiny Instruction-to-Code LLM (TRM-inspired, unlimited dataset)
# ============================================================

import re
import time
import random
import requests
from urllib.parse import urlparse
from bs4 import BeautifulSoup

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# Tokenizer
# ============================================================

class TinyTokenizer:
    def __init__(self):
        self.special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
        self.keywords = [
            "def", "return", "for", "while", "if", "else", "elif",
            "import", "from", "as", "class", "try", "except",
            "True", "False", "None", "print", "range", "in"
        ]
        self.operators = [
            "+", "-", "*", "/", "%", "=", "==", "!=", "<", ">", "<=", ">=",
            "(", ")", "[", "]", "{", "}", ":", ",", ".", "_",
            "\n", " ", "\t"
        ]
        self.chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
        self.math = ["x", "y", "z", "solve", "sympy", "sp"]

        self.vocab = (
            self.special_tokens +
            self.keywords +
            self.operators +
            self.math +
            self.chars +
            [str(i) for i in range(10)]
        )

        self.stoi = {t: i for i, t in enumerate(self.vocab)}
        self.itos = {i: t for t, i in self.stoi.items()}

    def tokenize(self, text):
        raw = re.findall(r"[A-Za-z_]+|\d+|==|!=|<=|>=|\n|.", text)
        tokens = []
        for tok in raw:
            if tok in self.stoi:
                tokens.append(tok)
            else:
                tokens.extend(list(tok))  # fallback to characters
        return tokens

    def encode(self, text):
        ids = [self.stoi.get(t, self.stoi["<unk>"]) for t in self.tokenize(text)]
        return [self.stoi["<bos>"]] + ids + [self.stoi["<eos>"]]

    def decode(self, ids):
        return "".join(self.itos.get(i, "") for i in ids)

# ============================================================
# Transformer
# ============================================================

class CausalSelfAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.heads, C // self.heads).transpose(1, 2)
        k = k.view(B, T, self.heads, C // self.heads).transpose(1, 2)
        v = v.view(B, T, self.heads, C // self.heads).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * self.scale
        mask = torch.tril(torch.ones(T, T, device=x.device))
        att = att.masked_fill(mask == 0, -1e9)
        att = att.softmax(dim=-1)

        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out(out)

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, heads)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class TinyRecursiveLM(nn.Module):
    def __init__(self, vocab_size, dim=256, heads=4, depth=6):
        super().__init__()
        self.depth = depth
        self.embed = nn.Embedding(vocab_size, dim)
        self.block = TransformerBlock(dim, heads)
        self.ln = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, idx):
        x = self.embed(idx)
        for _ in range(self.depth):
            x = self.block(x)
        x = self.ln(x)
        return self.lm_head(x)

# ============================================================
# Web learning
# ============================================================

ALLOWED_DOMAINS = {
    "docs.python.org",
    "realpython.com",
    "tutorialspoint.com",
    "geeksforgeeks.org"
}

def allowed(url):
    return any(d in urlparse(url).netloc for d in ALLOWED_DOMAINS)

def fetch(url):
    try:
        if allowed(url):
            r = requests.get(url, timeout=10)
            if r.status_code == 200:
                return r.text
    except:
        return None

def extract_code(html):
    soup = BeautifulSoup(html, "html.parser")
    blocks = []
    for pre in soup.find_all("pre"):
        code = pre.get_text().strip()
        if ("for " in code or "def " in code or "import " in code) and len(code) < 300:
            blocks.append(code)
    return blocks

def infer_instruction(code):
    if "for " in code and "range" in code:
        return "Write a for loop in Python"
    if "def " in code:
        return "Define a Python function"
    if "import sympy" in code:
        return "Solve a math equation using SymPy"
    return "Write a Python program"

def build_web_dataset(urls):
    """Collect ALL snippets from all URLs, no cap"""
    data = []
    seen = set()
    for url in urls:
        html = fetch(url)
        if not html:
            continue
        for code in extract_code(html):
            if code in seen:
                continue
            seen.add(code)
            data.append({"instruction": infer_instruction(code), "code": code})
        time.sleep(0.5)  # polite delay
    return data

# ============================================================
# Training helpers
# ============================================================

def make_example(tok, inst, code):
    return tok.encode(f"Instruction: {inst}\nCode:\n{code}")

def pad(seqs, pad_id):
    m = max(len(s) for s in seqs)
    return torch.tensor([s + [pad_id]*(m-len(s)) for s in seqs])

def train_step(model, opt, batch, pad_id):
    opt.zero_grad()
    x = batch[:, :-1]
    y = batch[:, 1:]
    logits = model(x)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y.reshape(-1),
        ignore_index=pad_id
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.item()

# ============================================================
# Sampling generation
# ============================================================

def sample_next(logits, temperature=0.8):
    probs = F.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1)

@torch.no_grad()
def generate(model, tok, prompt, max_tokens=200, temperature=0.8):
    ids = torch.tensor(tok.encode(prompt)).unsqueeze(0)
    for _ in range(max_tokens):
        logits = model(ids)
        nxt = sample_next(logits[:, -1, :], temperature)
        ids = torch.cat([ids, nxt], 1)
        if nxt.item() == tok.stoi["<eos>"]:
            break
    return tok.decode(ids[0].tolist())

@torch.no_grad()
def generate_with_retry(model, tok, instruction, retries=3):
    prompt = f"Instruction: {instruction}\nCode:\n"
    for _ in range(retries):
        code = generate(model, tok, prompt)
        try:
            exec(code, {})  # test-run
            return code
        except Exception:
            prompt += "\n# Fix the error and try again\n"
    return code

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("Building tokenizer & model...")
    tok = TinyTokenizer()
    model = TinyRecursiveLM(len(tok.vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    print("Learning from the web (all URLs)...")
    urls = [
        "https://docs.python.org/3/tutorial/controlflow.html",
        "https://docs.python.org/3/tutorial/datastructures.html",
        "https://docs.python.org/3/tutorial/modules.html",
        "https://docs.python.org/3/tutorial/classes.html",
        "https://realpython.com/python-for-loop/",
        "https://realpython.com/python-functions/",
        "https://www.geeksforgeeks.org/python-strings/",
        "https://www.geeksforgeeks.org/python-lists/",
        "https://www.geeksforgeeks.org/python-dictionary/",
        "https://www.tutorialspoint.com/python3/python3_loops.htm",
        "https://www.tutorialspoint.com/python3/python3_functions.htm",
        "https://www.tutorialspoint.com/python3/python3_classes_objects.htm",
        "https://docs.python.org/3/tutorial/introduction.html#numbers",
        "https://www.geeksforgeeks.org/python-math-module/",
        "https://realpython.com/python-numbers/",
        "https://docs.python.org/3/tutorial/inputoutput.html",
        "https://www.geeksforgeeks.org/file-handling-python/",
        "https://www.tutorialspoint.com/python3/python3_file_methods.htm",
        "https://docs.python.org/3/tutorial/errors.html",
        "https://realpython.com/python-exceptions/",
        "https://www.geeksforgeeks.org/python-exception-handling/",
        "https://docs.python.org/3/tutorial/classes.html#iterators",
        "https://docs.python.org/3/tutorial/classes.html#generators",
        "https://realpython.com/introduction-to-python-generators/",
        "https://docs.python.org/3/library/",
        "https://www.geeksforgeeks.org/python-modules/",
        "https://realpython.com/python-modules-packages/",
        "https://realpython.com/python3-object-oriented-programming/",
        "https://www.geeksforgeeks.org/python-oops-concepts/",
        "https://realpython.com/primer-on-python-decorators/",
        "https://realpython.com/python-with-statement/",
        "https://docs.python.org/3/library/itertools.html",
        "https://docs.python.org/3/library/functools.html"
    ]

    dataset = build_web_dataset(urls)
    print(f"Collected {len(dataset)} unique code examples")

    batch_size = 8
    epochs = 30

    print("Training...")
    for epoch in range(epochs):
        random.shuffle(dataset)
        total_loss = 0
        for i in range(0, len(dataset), batch_size):
            batch_samples = dataset[i:i+batch_size]
            batch_ids = [make_example(tok, s["instruction"], s["code"]) for s in batch_samples]
            batch = pad(batch_ids, tok.stoi["<pad>"])
            total_loss += train_step(model, opt, batch, tok.stoi["<pad>"])
        avg_loss = total_loss / (len(dataset)/batch_size)
        print(f"Epoch {epoch:02d} | Avg loss {avg_loss:.3f}")

    print("\n--- TEST GENERATION ---\n")
    instr = "Write a for loop that prints numbers from 1 to 5"
    print(generate_with_retry(model, tok, instr))
