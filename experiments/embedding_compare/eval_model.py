"""한 임베딩 모델로 SQLD 청크 46개를 임베딩하고 질문 14개의 검색 순위를 측정해 JSON으로 저장."""
import json, sys, time
import numpy as np
from questions import QUESTIONS

model_name, out_path = sys.argv[1], sys.argv[2]
chunks = json.load(open('/tmp/sqld_chunks.json'))
texts = [c['text'] for c in chunks]

is_e5 = 'e5' in model_name.lower()
qp, pp = ('query: ', 'passage: ') if is_e5 else ('', '')

from sentence_transformers import SentenceTransformer
t0 = time.time(); model = SentenceTransformer(model_name); t_load = time.time() - t0
t0 = time.time()
P = model.encode([pp + t for t in texts], batch_size=8, normalize_embeddings=True, show_progress_bar=False)
t_embed = time.time() - t0
Q = model.encode([qp + q for q, _ in QUESTIONS], normalize_embeddings=True, show_progress_bar=False)

dist = 1 - Q @ P.T  # cosine 거리 (작을수록 비슷)
res = []
for qi, (q, kws) in enumerate(QUESTIONS):
    rel = {i for i, c in enumerate(texts) if all(k in c for k in kws)}
    order = np.argsort(dist[qi])
    ranks = [int(np.where(order == r)[0][0]) + 1 for r in sorted(rel)]
    d_sorted = dist[qi][order]
    res.append({
        'q': q, 'relevant': sorted(rel), 'ranks': ranks, 'best_rank': min(ranks),
        'top4': [int(x) for x in order[:4]],
        'top1_dist': float(d_sorted[0]), 'd12_dist': float(d_sorted[11]),
        'best_rel_dist': float(min(dist[qi][r] for r in rel)),
    })
tok_over = None
try:
    tk = model.tokenizer
    lim = model.max_seq_length
    tok_over = sum(len(tk(pp + t)['input_ids']) > lim for t in texts)
except Exception as e:
    lim = None
summary = {
    'model': model_name, 'dim': int(P.shape[1]), 'max_seq_length': lim, 'chunks_over_limit': tok_over,
    'load_sec': round(t_load, 1), 'embed_46chunks_sec': round(t_embed, 1),
    'hit@1': sum(r['best_rank'] <= 1 for r in res), 'hit@4': sum(r['best_rank'] <= 4 for r in res),
    'hit@8': sum(r['best_rank'] <= 8 for r in res),
    'mrr': round(float(np.mean([1 / r['best_rank'] for r in res])), 3),
    'avg_spread_top1_to_12th': round(float(np.mean([r['d12_dist'] - r['top1_dist'] for r in res])), 3),
}
json.dump({'summary': summary, 'results': res}, open(out_path, 'w'), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False))
