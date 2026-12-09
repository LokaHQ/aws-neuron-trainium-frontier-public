"""Bounded, read-only CPU census of original training layout candidates.

Runs on the existing server runtime. Prints aggregate diagnostics only; does
not save source text, produce training inputs, fit values or touch a device.
Pattern matches are not a validated global training bank.
"""

import ast
import copy
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    import prepare

    os.nice(19)
    pa.set_cpu_count(1)
    started = time.monotonic()
    tokenizer = prepare.ensure_tokenizer(build_if_missing=False)
    repo = Path("/home/ubuntu/aws-neuron-trainium-frontier")
    source = repo / "autoresearch/runs/153-qapack-152/artifacts/submission-f5-20261103-01/train.py"
    parsed = ast.parse(source.read_text())
    patterns = {}
    for node in parsed.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("_MC", "_DUMP"):
                    patterns[target.id] = re.compile(*[ast.literal_eval(arg) for arg in node.value.args])
    assert set(patterns) == {"_MC", "_DUMP"}
    # Execute only this allowlist of inspected, pure parser definitions. Never
    # import the trainer or run its model/runtime initialization.
    constants = {"_QA2_LABELLED", "_LABEL_IN", "_WEB", "_QLABEL", "_ANS_JUNK",
                 "_OF_FOLLOWING", "_OPTLINE", "_ANS_BULLET", "_ANS_WRAP",
                 "_ANS_ART", "_ANS_PRON", "_ANS_ABBR", "_DUMP", "_DUMP_KEYS", "_DUMP_LAST", "_FUNC"}
    functions = {"_dump", "_clean_qa", "_exact_span", "_ans_start", "_ans_trim",
                 "_ans_stop", "_ans_pre", "_ans_span", "_ans_post", "convqa_items", "lastword_items"}
    selected = []
    for node in parsed.body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in node.targets):
            selected.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in constants:
            selected.append(node)
    rejects = {"legacy": Counter(), "expanded": Counter()}
    phase = ["legacy"]

    def reject(line):
        rejects[phase[0]][str(line)] += 1
        return []

    class CountReturns(ast.NodeTransformer):
        def visit_Return(self, node):
            if isinstance(node.value, ast.List) and not node.value.elts:
                return ast.copy_location(ast.Return(value=ast.Call(func=ast.Name(id="_census_reject", ctx=ast.Load()), args=[ast.Constant(node.lineno)], keywords=[])), node)
            return node

    selected = [CountReturns().visit(copy.deepcopy(node)) if isinstance(node, ast.FunctionDef) and node.name == "convqa_items" else node for node in selected]
    namespace = {"re": re, "hashlib": hashlib, "_stat": lambda *args: None, "_census_reject": reject,
                 "ANS_SPAN": 2, "ANS_SPAN_MASK": 112, "QA2LONG_MAX": 15,
                 "TASKMIX_PASSAGE_CHARS": 600, "CONVQA_MIN": 3, "CONVQA_MAX": 8,
                 "CONVQA_WORDS": 5, "YESNO_MIN_PASSAGE": 150, "CLEAN": True,
                 "LASTWORD_EVERY": 3, "LASTWORD_WORDS": 120, "LASTWORD_GAP": 20}
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), str(source), "exec"), namespace)
    qa = re.compile(r"(?m)^[ \t]*(?:Q|Question)[ \t]*[:.][ \t]*(?P<q>[^\n]{1,250}?\?)[ \t]*(?:\n[ \t]*)?(?:A|Answer)[ \t]*[:.][ \t]*(?P<a>[^\n]{1,800})")
    validity = re.compile(r"(?im)^(?:Input|Sequence|String|Expression):[^\n]+\n(?:Output|Answer|Result):\s*(?:Valid|Invalid)\b")
    counts, shards = Counter(), []
    text_digest = hashlib.sha256()
    for number in (0, 929, 1857, 2786, 3714, 4643, 5571, 6499):
        path = Path("/mnt/frontier-data/neuron_competition_r2/data") / f"shard_{number:05d}.parquet"
        parquet = pq.ParquetFile(path)
        documents = next(parquet.iter_batches(batch_size=512, columns=["text"], use_threads=False)).column(0).to_pylist()
        shards.append({"shard": number, "sample_rows": len(documents), "file_bytes": path.stat().st_size})
        for document in documents:
            doc = document[:20000]
            text_digest.update(doc.encode())
            text_digest.update(b"\x00")
            counts["documents"] += 1
            counts["examined_characters"] += len(doc)
            if patterns["_DUMP"].search(doc):
                counts["excluded_dump_documents"] += 1
                continue
            base_conversation = namespace["convqa_items"](doc)
            counts["existing_convqa_parser_documents_if_enabled"] += len(base_conversation)
            namespace.update(CONVQA_WORDS=15, CONVQA_MAX=12, ANS_SPAN=0)
            phase[0] = "expanded"
            expanded_conversation = namespace["convqa_items"](doc)
            counts["expanded_convqa_parser_documents_if_enabled"] += len(expanded_conversation)
            counts["expanded_convqa_answer_turns"] += sum(text.count("\nAnswer:") for _, text in expanded_conversation)
            namespace.update(CONVQA_WORDS=5, CONVQA_MAX=8, ANS_SPAN=2)
            phase[0] = "legacy"
            counts["existing_lastword_parser_documents_if_enabled"] += len(namespace["lastword_items"](doc))
            counts["legacy_mc_pattern_matches"] += len(list(patterns["_MC"].finditer(doc)))
            matches = list(qa.finditer(doc))
            counts["native_labeled_qa_pairs"] += len(matches)
            counts["native_qa_questions_at_most_9_chars"] += sum(len(m["q"]) <= 9 for m in matches)
            counts["native_qa_questions_at_most_25_chars"] += sum(len(m["q"]) <= 25 for m in matches)
            counts["native_qa_answers_over_5_words"] += sum(len(m["a"].split()) > 5 for m in matches)
            if len(matches) >= 2 and matches[0].start() >= 150:
                for turns in (2, 3, 6):
                    if len(matches) >= turns:
                        block = doc[:matches[turns - 1].end()]
                        token_count = len(tokenizer.encode([block], prepend=tokenizer.get_bos_token_id())[0])
                        counts[f"native_prefix_plus_{turns}_intact_qa_turns_fits_1024"] += token_count <= 1024
            if len(matches) >= 3:
                passage = doc[:matches[0].start()]
                counts["documents_with_3_labeled_qa_pairs"] += 1
                if len(passage) >= 150:
                    counts["multiqa_with_150_char_prefix"] += 1
                    if any(m["a"].strip().casefold() in passage.casefold() for m in matches):
                        counts["multiqa_with_literal_answer_in_prefix"] += 1
            counts["explicit_native_validity_pairs"] += len(validity.findall(doc))
            counts["native_labeled_repeat_qa_pairs"] += sum(bool(re.search(r"\brepeat\b", m["q"], re.I)) for m in matches)
            words = doc.split()
            if len(words) >= 100:
                for end in range(len(words) - 1, max(40, len(words) - 30), -1):
                    target = words[end].rstrip('.,!?;:"\')')
                    earlier = [w.strip('.,!?;:"\'()') for w in words[max(0, end - 120):end - 20]]
                    if target.isalpha() and len(target) >= 4 and target in earlier:
                        counts["documents_with_repeated_native_lastword_candidate"] += 1
                        break
        if time.monotonic() - started > 40:
            raise TimeoutError("Bounded source-layout census exceeded40s; no larger scan attempted")
    result = {"evaluation_design_only": True, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "shards": shards, "sample_prefix_char_cap": 20000, "sample_text_sha256": text_digest.hexdigest(),
              "counts": dict(counts), "conversation_reject_return_lines": {k: dict(v) for k, v in rejects.items()},
              "elapsed_seconds": time.monotonic() - started,
              "limits": ["First512 rows of8 predeclared shards, not a random or global sample.",
                         "Pattern counts are not deduplicated semantic/key/packing eligibility counts.",
                         "Census values must not be fitted constants or saved training assets.",
                         "No global-bank-size or absence claim is justified by this bounded census."]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
