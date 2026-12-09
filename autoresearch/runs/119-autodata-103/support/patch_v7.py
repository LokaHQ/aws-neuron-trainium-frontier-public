"""Apply the overnight 119 layout extensions (the collaborator’s order 2026-10-28 ~18:30Z) to a copy of 119's train.py.
Every edit is anchored and must match exactly once. Usage: python3 patch_v7.py PATH"""
import sys

p = sys.argv[1]
s = open(p).read()


def sub(old, new):
    global s
    assert s.count(old) == 1, f"anchor not unique ({s.count(old)}): {old[:90]!r}"
    s = s.replace(old, new)


# 1) mc_items: with R119_MC_FORMS the kind carries the gold letter ("mc:B") so taskmix_documents can balance letters and
#    choose the response form; without it the item is exactly as before.
sub('''        lines = "\\n".join(f"{k.upper()}. {v}" for k, v in opts)
        items.append(("mc", f"Question: {_QLABEL.sub('', m.group('q').strip())}\\n{lines}\\nAnswer: {key[m.group('a').upper()]}"))''',
    '''        lines = "\\n".join(f"{k.upper()}. {v}" for k, v in opts)
        if MC_FORMS:   # (119) gold letter in the kind; the response form is chosen in taskmix_documents
            q = _QLABEL.sub('', m.group('q').strip())
            items.append((f"mc:{m.group('a').upper()}", f"Question: {q}\\n{lines}\\x00{key[m.group('a').upper()]}"))
            continue
        items.append(("mc", f"Question: {_QLABEL.sub('', m.group('q').strip())}\\n{lines}\\nAnswer: {key[m.group('a').upper()]}"))''')

# 2) _dropped_taskmix: the new kinds also read the far-end / dropped documents (copy and qa2 in the yes/no fraction).
sub('''    if hashlib.blake2b(doc.encode("utf-8"), digest_size=1, person=b"119dropped").digest()[0] >= TASKMIX_DROPPED_BYTE:
        return mc_items(doc) + _extra_kinds(doc, qa=False)
    return yesno_items(doc) + mc_items(doc) + _extra_kinds(doc)''',
    '''    if hashlib.blake2b(doc.encode("utf-8"), digest_size=1, person=b"119dropped").digest()[0] >= TASKMIX_DROPPED_BYTE:
        return mc_items(doc) + _extra_kinds(doc, qa=False)
    return yesno_items(doc) + mc_items(doc) + _extra_kinds(doc) + _new_extra_kinds(doc)''')

# 3) taskmix_documents: new kinds from kept documents, kind filter on the base kind, then either the old packing or the
#    session packer (variable size, shuffled, balanced yes/no, MC forms, lane caps).
sub('''    items = [it for d in docs for it in yesno_items(d) + mc_items(d) + cloze_items(d) + copy_items(d) + _extra_kinds(d)]
    items += _DROPPED_ITEMS
    _DROPPED_ITEMS.clear()
    items = [it for it in items if it[0] in TASKMIX_KINDS]   # (119) R119_TASKMIX_KINDS
    out = []''',
    '''    items = [it for d in docs for it in yesno_items(d) + mc_items(d) + cloze_items(d) + copy_items(d) + _extra_kinds(d)
             + _new_kept_kinds(d)]
    items += _DROPPED_ITEMS
    _DROPPED_ITEMS.clear()
    items = [it for it in items if it[0].split(":")[0] in TASKMIX_KINDS]   # (119) R119_TASKMIX_KINDS
    if SESSIONS or MC_FORMS or LANE_CAPS:   # (119, overnight) the session packer
        return _session_documents(items, pools, sum(map(len, docs)))
    out = []''')

# 4) _with_relaid_extra: mining factored into _mine_extra (same order of effects), optionally in a forked process.
sub('''    extra = _extra_documents(rank, world_size)
    for docs, epoch in batches:
        for _ in range(RELAID_EXTRA * len(docs)):
            doc = next(extra)
            if SELECT_BRACKET_ALL:
                _DROPPED_SPANS.extend(bracket_spans(_BRACKET_CHARS.sub("", doc)))
            if TASKMIX:
                _DROPPED_ITEMS.extend(_dropped_taskmix(doc))
        yield docs, epoch''',
    '''    if RELAID_EXTRA_PROC:   # (119, overnight) the same per-document results, mined in a forked process
        mined = _mined_in_process(rank, world_size)
    else:
        mined = map(_mine_extra, _extra_documents(rank, world_size))
    for docs, epoch in batches:
        for _ in range(RELAID_EXTRA * len(docs)):
            spans, items = next(mined)
            _DROPPED_SPANS.extend(spans)
            _DROPPED_ITEMS.extend(items)
        yield docs, epoch''')

# 5) _stream_rows: the intact-row packer when R119_INTACT=1 (the old path is untouched otherwise).
sub('''    bos = tokenizer.get_bos_token_id()
    row_capacity = seq_len + 1
    if BESTFIT:''',
    '''    bos = tokenizer.get_bos_token_id()
    row_capacity = seq_len + 1
    if INTACT:   # (119, overnight) layout items whole within a row, the rest of the row ordinary text
        yield from _intact_rows(batches, tokenizer, bos, batch_size, seq_len, tokenizer_threads, rank)
        return
    if BESTFIT:''')

# 6) The new block, before _selected_document_batches.
NEW = open(sys.argv[2]).read()
sub("def _selected_document_batches(rank, world_size, tokenizer_batch_size):",
    NEW + "\n\ndef _selected_document_batches(rank, world_size, tokenizer_batch_size):")

open(p, "w").write(s)
print("patched")
