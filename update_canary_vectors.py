import numpy as np
from awareness.config import Settings
from awareness.db import connect
from awareness.embeddings import load_model, embed_passages
from awareness.index import qdrant_client
from awareness.embed_cache import EmbedCache
from qdrant_client.models import PointStruct

settings = Settings()
conn = connect(settings)
model = load_model()
client = qdrant_client(settings)

rows = conn.execute('SELECT c.id, c.text FROM chunks c WHERE c.text LIKE \'%CANARY-%\'').fetchall()
chunk_ids = [int(r[0]) for r in rows]
texts = [r[1] for r in rows]
print(f'Found {len(chunk_ids)} canary chunks')

vectors = embed_passages(model, texts)

points = [PointStruct(id=cid, vector=v.tolist(), payload={'chunk_id': cid, 'canary_modified': True}) for cid, v in zip(chunk_ids, vectors, strict=True)]
client.upsert(collection_name=settings.collection, points=points, wait=True)
print('Updated Qdrant')

vectors_path = settings.embedding_dir / 'vectors.f32'
ids_path = settings.embedding_dir / 'ids.npy'
memmap = np.memmap(vectors_path, dtype=np.float32, mode='r+', shape=(42970, settings.embedding_dim))
ids_arr = np.load(ids_path)
for cid, vec in zip(chunk_ids, vectors):
    idx = np.where(ids_arr == cid)[0]
    if len(idx) > 0:
        memmap[idx[0]] = vec
memmap.flush()
print('Updated memmap')

cache = EmbedCache(settings.embedding_dir / 'cache', settings.embedding_model, use_query_prefix=False)
for cid, text, vec in zip(chunk_ids, texts, vectors):
    cache.put(text, vec)
print('Updated cache')

conn.close()
print('Done')