"""Addition data: every a + b with 0 <= a, b <= 999 ("123+456=579" per line), except 2000
held-out pairs (random.Random(0)) written to test.txt. Train lines are shuffled.

  python3 make_data.py OUT_DIR
"""
import random, sys
out = sys.argv[1]
rng = random.Random(0)
pairs = [(a, b) for a in range(1000) for b in range(1000)]
rng.shuffle(pairs)
test, train = pairs[:2000], pairs[2000:]
with open(f"{out}/train.txt", "w") as f:
    f.writelines(f"{a}+{b}={a + b}\n" for a, b in train)
with open(f"{out}/test.txt", "w") as f:
    f.writelines(f"{a}+{b}={a + b}\n" for a, b in test)
print(len(train), "train,", len(test), "test")
