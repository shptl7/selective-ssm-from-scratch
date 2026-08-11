import argparse
import sys
import time

import torch

from models.checkpoint import load_ssmnet

parser = argparse.ArgumentParser(description="Sample bytes from a trained SSMNet.")
parser.add_argument("--checkpoint", default="best_enwik8_model.pth")
parser.add_argument("--prompt", default="The State Space Model is a new architecture that")
parser.add_argument("--tokens", type=int, default=500)
parser.add_argument("--temperature", type=float, default=0.8)
parser.add_argument("--max_context", type=int, default=2048)
parser.add_argument(
    "--mode",
    choices=["recurrent", "refeed"],
    default="recurrent",
    help="recurrent: O(1) per token via step(). refeed: re-run the whole prefix (O(L)).",
)
parser.add_argument("--seed", type=int, default=None)
args = parser.parse_args()

if args.seed is not None:
    torch.manual_seed(args.seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Config is read off the checkpoint, so it cannot drift from the trained model.
# A missing or mismatched checkpoint is a hard error - generating from random
# weights and calling it output is worse than failing.
try:
    model, config = load_ssmnet(args.checkpoint, device)
except FileNotFoundError:
    sys.exit(f"❌ No checkpoint at '{args.checkpoint}'. Train one with train_enwiki.py first.")
except (RuntimeError, ValueError) as e:
    sys.exit(f"❌ Could not load '{args.checkpoint}':\n{e}")

print(f"✅ Loaded {args.checkpoint}")
print(f"   config: {config}")
model.eval()

# Bytes 0-255, matching the enwik8 tokenization.
input_ids = list(args.prompt.encode("utf-8"))
if max(input_ids, default=0) >= config["vocab_size"]:
    sys.exit(f"❌ Prompt has a byte >= vocab_size ({config['vocab_size']}).")
input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)  # (1, L)

print(f"\n📝 Prompt: {args.prompt}")
print(f"🤖 Generating ({args.mode})...", end=" ", flush=True)


def sample(logits):
    probs = torch.softmax(logits / args.temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1)


generated = []
start = time.perf_counter()

with torch.no_grad():
    if args.mode == "recurrent":
        # O(1) per token: state is carried in (h, conv_state) instead of being
        # recomputed from the prefix. Verified against forward() in test_step.py.
        caches = model.allocate_inference_cache(batch_size=1)

        # Warm the state on the prompt, one token at a time.
        for t in range(input_tensor.shape[1]):
            logits, caches = model.step(input_tensor[:, t], caches)

        next_token = sample(logits[0])
        for _ in range(args.tokens):
            generated.append(next_token.item())
            logits, caches = model.step(next_token, caches)
            next_token = sample(logits[0])
    else:
        # Re-runs the full prefix every step, so cost grows with position.
        # Kept for comparison against the recurrent path.
        for _ in range(args.tokens):
            logits = model(input_tensor)
            next_token = sample(logits[0, -1, :])
            generated.append(next_token.item())

            input_tensor = torch.cat([input_tensor, next_token.unsqueeze(0)], dim=1)
            if input_tensor.shape[1] > args.max_context:
                input_tensor = input_tensor[:, -args.max_context:]

elapsed = time.perf_counter() - start

# Decode bytes back to text, tolerating partial UTF-8 sequences at the edges.
print(bytes(generated).decode("utf-8", errors="replace"))
print(f"\n⏱️  {args.tokens} tokens in {elapsed:.2f}s "
      f"({1000 * elapsed / max(args.tokens, 1):.2f} ms/token, {args.mode})")
