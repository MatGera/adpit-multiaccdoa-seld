# Tests for rag.py, with keyword search only (no embedding model).

import sqlite3

import rag

def database():
    rag._embedder = False
    db = sqlite3.connect(':memory:')
    rag.init(db)
    return db

def test_chunks_have_bounded_size_and_overlap():
    text = ' '.join('Sentence number %d ends here.' % i for i in range(500))
    chunks = rag.chunk(text)
    assert len(chunks) > 5
    assert all(len(c) <= rag.CHUNK_SIZE for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert b[:30] in a                  # Consecutive chunks overlap.
    assert rag.chunk('') == []
    assert rag.chunk('short') == ['short']

def test_chunks_prefer_paragraph_breaks():
    first = 'a ' * 400
    second = 'b ' * 400
    chunks = rag.chunk(first + '\n\n' + second)
    assert chunks[0].strip() == first.strip()

def test_ingest_search_forget():
    db = database()
    rag.ingest(db, 'pump.pdf', [(1, 'Centrifugal pump: cavitation noise.'),
                                (2, 'Bearing replacement procedure.')])
    rag.ingest(db, 'valve.txt', [(None, 'Valve V-204 leaks hiss loudly.')])
    found = rag.search(db, 'bearing noise')
    assert {(f['source'], f['page']) for f in found} == {('pump.pdf', 1),
                                                         ('pump.pdf', 2)}
    assert rag.search(db, 'V-204')[0]['source'] == 'valve.txt'
    # Ingesting again replaces, it does not duplicate.
    rag.ingest(db, 'valve.txt', [(None, 'Valve V-204 leaks hiss loudly.')])
    assert db.execute('SELECT count(*) FROM chunks').fetchone()[0] == 3
    assert rag.forget(db, 'pump.pdf') == 2
    assert rag.search(db, 'bearing') == []
    assert rag.search(db, '!!!') == []

def test_redact():
    text = ('Call luigi.bianchi@plant.example or pay IT60 X054 2811 1010 '
            '0000 0123 456, CF RSSMRA80A01H501U. Part P-101-AB12 is fine.')
    clean = rag.redact(text)
    assert 'luigi' not in clean and 'X054' not in clean
    assert 'RSSMRA' not in clean
    assert 'P-101-AB12' in clean

def test_report_prompt_lists_event_and_excerpts():
    prompt = rag.report_prompt({'class': 'leak', 'asset': 'V-204',
                                'note': None},
                               [{'source': 'v.pdf', 'page': 3,
                                 'content': 'Tighten the gland.'}])
    assert '- class: leak' in prompt and 'note' not in prompt
    assert '[1] v.pdf, page 3' in prompt and 'Tighten the gland.' in prompt
