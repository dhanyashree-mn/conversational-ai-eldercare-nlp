# eval/wer_utils.py
def _levenshtein(a, b):
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            dp[j], prev = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1])), dp[j]
    return dp[n]

def wer(ref: str, hyp: str) -> float:
    r = ref.lower().strip().split()
    h = hyp.lower().strip().split()
    if not r: 
        return 0.0 if not h else 1.0
    return _levenshtein(r, h) / len(r)
