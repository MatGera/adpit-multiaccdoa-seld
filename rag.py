# rag.py -- Maintenance reports: find the right pages of the manuals, then
# ask a language model to write the report.
#
#   python3 rag.py --db seld.db ingest pump-manual.pdf valve-guide.txt
#   python3 rag.py --db seld.db search "cavitation in centrifugal pump"
#   python3 rag.py --db seld.db forget pump-manual.pdf
#
# The server uses the same functions through its HTTP API (POST /documents,
# GET /search, POST /report), on the same database file.
#
# Documents are cut in chunks of about CHUNK_SIZE characters and stored in
# SQLite, next to everything else:
#
#   chunks       id, source (file name), page, content, embedding
#   chunks_fts   full text index of the content (FTS5)
#
# Search merges two rankings:
#
#   keywords   FTS5 with BM25. Good at exact things: "P-101", "mechanical
#              seal", alarm codes.
#   meaning    cosine similarity of sentence embeddings. Good when the
#              manual says "bearing failure" and we ask about "grinding".
#
# The two lists are merged with reciprocal rank fusion: every chunk scores
# the sum of 1/(60 + rank) over the lists where it appears. It only looks
# at ranks, so there is nothing to tune and the two scores, which are not
# comparable, never need to be.
#
# Embeddings need the sentence-transformers package; without it search is
# keyword only, which works, just not as well. Vectors are compared in
# memory with numpy. The manuals of a plant are a few thousand pages, and
# for that a vector database would be a solution looking for a problem.
#
# See LICENSE for copyright and license information.

import argparse
import json
import re
import sqlite3
import urllib.request

import numpy as np

import util
from util import log, LL_NOTICE, LL_WARNING

CHUNK_SIZE = 1200           # Characters, about 250 words.
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
CLAUDE_MODEL = 'claude-opus-5-5'

SCHEMA = '''
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    page INTEGER,
    content TEXT NOT NULL,
    embedding BLOB              -- float32 vector, NULL without embeddings
);
CREATE INDEX IF NOT EXISTS chunks_by_source ON chunks (source);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content, content='chunks', content_rowid='id');
'''

def init(db):
    db.executescript(SCHEMA)

# -----------------------------------------------------------------------------
# Ingestion
# -----------------------------------------------------------------------------

# Cut text in chunks of about CHUNK_SIZE characters. The cut goes at the
# last paragraph break in the second half of the chunk, or failing that at
# the last end of sentence, line, or space. Consecutive chunks share about
# CHUNK_OVERLAP characters, so a sentence cut in two is still whole in one
# of them.
def chunk(text):
    text = re.sub(r'[ \t]+', ' ', text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            for separator in ('\n\n', '. ', '\n', ' '):
                cut = text.rfind(separator, start + CHUNK_SIZE // 2, end)
                if cut != -1:
                    end = cut + len(separator)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        space = text.find(' ', end - CHUNK_OVERLAP, end)
        start = space + 1 if space != -1 else end
    return chunks

# Read a document as a list of (page, text). PDF pages keep their numbers,
# so that reports can cite them. Chunking is then done page by page: a
# paragraph across two pages is cut in two, but every chunk has exactly
# one page to cite. A fair trade.
def read_document(path):
    if path.lower().endswith('.pdf'):
        import pymupdf
        with pymupdf.open(path) as pdf:
            return [(i + 1, page.get_text()) for i, page in enumerate(pdf)]
    with open(path, encoding='utf-8', errors='replace') as f:
        return [(None, f.read())]

# Embed a list of texts as unit vectors (len, dim) float32, or return None
# if sentence-transformers is not installed. The model is loaded on first
# use: it takes a few seconds and a few hundred megabytes.
_embedder = None

def embed(texts):
    global _embedder
    if _embedder is None:
        try:
            from sentence_transformers import SentenceTransformer
            _embedder = SentenceTransformer(EMBEDDING_MODEL)
        except ImportError:
            log(LL_WARNING, 'sentence-transformers is not installed: '
                'documents will be searched by keywords only')
            _embedder = False
    if not _embedder:
        return None
    return _embedder.encode(texts, normalize_embeddings=True,
                            batch_size=64).astype(np.float32)

# Remove a document. The full text index has its own copy of the text and
# must be told explicitly what to delete.
def forget(db, source):
    with db:
        rows = db.execute('SELECT id, content FROM chunks WHERE source = ?',
                          (source,)).fetchall()
        db.executemany("INSERT INTO chunks_fts (chunks_fts, rowid, content) "
                       "VALUES ('delete', ?, ?)", rows)
        db.execute('DELETE FROM chunks WHERE source = ?', (source,))
    return len(rows)

# Store a document given as a list of (page, text), replacing any previous
# version with the same source name, so ingesting a file twice is harmless.
# Returns the number of chunks.
def ingest(db, source, pages):
    forget(db, source)
    rows = [(page, piece) for page, text in pages for piece in chunk(text)]
    vectors = embed([piece for _, piece in rows]) if rows else None
    with db:
        for i, (page, content) in enumerate(rows):
            blob = vectors[i].tobytes() if vectors is not None else None
            rowid = db.execute('INSERT INTO chunks (source, page, content, '
                               'embedding) VALUES (?, ?, ?, ?)',
                               (source, page, content, blob)).lastrowid
            db.execute('INSERT INTO chunks_fts (rowid, content) VALUES (?, ?)',
                       (rowid, content))
    return len(rows)

# -----------------------------------------------------------------------------
# Search
# -----------------------------------------------------------------------------

# All the embeddings as (ids, matrix), cached until the table changes.
# The cache key is the number of rows and the highest id: any insertion or
# deletion changes one of the two.
_vectors = (None, [], None)

def all_embeddings(db):
    global _vectors
    key = db.execute('SELECT count(*), max(id) FROM chunks '
                     'WHERE embedding IS NOT NULL').fetchone()
    if key != _vectors[0]:
        rows = db.execute('SELECT id, embedding FROM chunks '
                          'WHERE embedding IS NOT NULL').fetchall()
        matrix = (np.stack([np.frombuffer(blob, np.float32) for _, blob in rows])
                  if rows else None)
        _vectors = (key, [rowid for rowid, _ in rows], matrix)
    return _vectors[1], _vectors[2]

# The 'k' chunks most relevant to 'query', as a list of dicts with source,
# page, content and score, best first.
def search(db, query, k=8):
    rankings = []
    words = re.findall(r'\w+', query.lower())
    if words:
        match = ' OR '.join('"%s"' % w for w in words)
        rankings.append([row[0] for row in db.execute(
            'SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? '
            'ORDER BY bm25(chunks_fts) LIMIT ?', (match, 4 * k))])
    q = embed([query])
    if q is not None:
        ids, matrix = all_embeddings(db)
        if ids:
            best = np.argsort(-(matrix @ q[0]))[:4 * k]
            rankings.append([ids[i] for i in best])

    score = {}
    for ranking in rankings:
        for rank, rowid in enumerate(ranking):
            score[rowid] = score.get(rowid, 0) + 1 / (60 + rank + 1)
    best = sorted(score, key=lambda rowid: -score[rowid])[:k]
    if not best:
        return []
    rows = db.execute('SELECT id, source, page, content FROM chunks '
                      'WHERE id IN (%s)' % ','.join('?' * len(best)), best)
    found = {row[0]: row for row in rows}
    return [{'source': found[r][1], 'page': found[r][2],
             'content': found[r][3], 'score': round(score[r], 5)}
            for r in best]

# -----------------------------------------------------------------------------
# Reports
# -----------------------------------------------------------------------------

SYSTEM_PROMPT = '''\
You assist the maintenance team of an industrial plant. An acoustic \
monitoring system detected a sound event: you receive what it heard, where \
it located it, and excerpts from the plant documentation.

Write a short maintenance report with four parts:

1. Assessment: what the sound most likely means for this asset.
2. Severity: one of INFO, WARNING, CRITICAL, EMERGENCY, with one line \
explaining why.
3. Actions: numbered, concrete steps, in order, each with a time frame.
4. References: the documents and pages you relied on.

Ground the assessment in the excerpts when they are relevant, and say \
plainly when they are not and you are relying on general knowledge. If the \
detection itself looks doubtful (low confidence, an asset that can't make \
that sound, a location far from any asset) say so, and recommend a check \
on site before any intervention.'''

# Personal data has no place in a report that will be forwarded around,
# but manuals and work orders are full of it: e-mail addresses of
# technicians, Italian tax codes, bank accounts in supplier documents.
# Patterns are kept narrow on purpose: a report with a part number blanked
# out by an overeager regexp would be worse than useless.
PERSONAL_DATA = [
    re.compile(r'[\w.+-]+@[\w-]+(?:\.[\w-]+)+'),                    # e-mail
    re.compile(r'\b[A-Z]{6}\d{2}[A-Z]\d{2}[A-Z]\d{3}[A-Z]\b'),      # codice fiscale
    re.compile(r'\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b'),  # IBAN
]

def redact(text):
    for pattern in PERSONAL_DATA:
        text = pattern.sub('[redacted]', text)
    return text

# The user message: the event as plain "key: value" lines, then the
# excerpts, numbered so the model can cite them.
def report_prompt(event, excerpts):
    lines = ['Detected event:']
    for key, value in event.items():
        if value is not None and value != '':
            lines.append('- %s: %s' % (key, value))
    lines.append('')
    if excerpts:
        lines.append('Documentation excerpts:')
        for i, e in enumerate(excerpts, 1):
            page = ', page %d' % e['page'] if e['page'] else ''
            lines.append('\n[%d] %s%s\n%s' % (i, e['source'], page,
                                              e['content']))
    else:
        lines.append('No documentation was found for this event.')
    return '\n'.join(lines)

# Ask Claude. Streaming, because long requests over a plain HTTP call can
# hit timeouts, and get_final_message() hides the streaming anyway.
#
# 'fallbacks' asks the API to retry the same request on a fallback model
# if the main one declines it, inside the same call. If everything
# declines, stop_reason is 'refusal' and there is no report to return.
#
# The API key comes from the environment (ANTHROPIC_API_KEY) or from a
# profile created with 'ant auth login'.
def ask_claude(prompt, model):
    import anthropic
    client = anthropic.Anthropic()
    with client.beta.messages.stream(
            model=model,
            max_tokens=64000,
            system=SYSTEM_PROMPT,
            messages=[{'role': 'user', 'content': prompt}],
            output_config={'effort': 'high'},
            betas=['server-side-fallback-2026-07-01'],
            fallbacks='default') as stream:
        message = stream.get_final_message()
    if message.stop_reason == 'refusal':
        raise RuntimeError('the model declined to write this report')
    return ''.join(b.text for b in message.content if b.type == 'text')

# Ask a local model through Ollama, for plants where nothing may leave the
# site.
def ask_ollama(prompt, model, host):
    body = json.dumps({'model': model, 'system': SYSTEM_PROMPT,
                       'prompt': prompt, 'stream': False}).encode()
    request = urllib.request.Request(host.rstrip('/') + '/api/generate', body,
                                     {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)['response']

# Write a report about 'event', a dict of things worth telling the model
# (class, confidence, asset, position, ...). 'llm' is "claude" or
# "ollama:<model>[@host]". Returns (report text, excerpts used).
def report(db, event, llm='claude', model=CLAUDE_MODEL, k=8):
    query = ' '.join(str(event.get(key) or '').replace('_', ' ')
                     for key in ('class', 'asset', 'asset_type', 'note'))
    excerpts = search(db, query, k)
    prompt = report_prompt(event, excerpts)
    if llm.startswith('ollama:'):
        name, _, host = llm[len('ollama:'):].partition('@')
        text = ask_ollama(prompt, name, host or 'http://localhost:11434')
    else:
        text = ask_claude(prompt, model)
    return redact(text), excerpts

# -----------------------------------------------------------------------------
# Command line
# -----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description='Manage the documents used for '
                                'maintenance reports.')
    p.add_argument('--db', default='seld.db')
    p.add_argument('command', choices=['ingest', 'search', 'forget'])
    p.add_argument('arguments', nargs='+',
                   help='files to ingest, a query, or sources to forget')
    args = p.parse_args()

    util.role = 'R'
    db = sqlite3.connect(args.db)
    init(db)
    if args.command == 'ingest':
        for path in args.arguments:
            source = path.replace('\\', '/').split('/')[-1]
            count = ingest(db, source, read_document(path))
            log(LL_NOTICE, '%s: %d chunks', source, count)
    elif args.command == 'forget':
        for source in args.arguments:
            log(LL_NOTICE, '%s: %d chunks removed', source, forget(db, source))
    else:
        for r in search(db, ' '.join(args.arguments)):
            page = ' page %d' % r['page'] if r['page'] else ''
            print('== %s%s (%.4f)\n%s\n' % (r['source'], page, r['score'],
                                             r['content'][:300]))

if __name__ == '__main__':
    main()
