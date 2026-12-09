"""Evaluation-only inspection of original CORE answers and F5 failures.

Uses the user-supplied AWS permission to inspect original evaluation answers.
Outputs must remain diagnostic artifacts, never inputs to training or inference.
"""

import json
import random
import re
import statistics
import string
from collections import Counter, defaultdict

from analyze_core_groundtruth_20261104 import BUNDLE, OUT, PRIOR, digest, load_traces

import prepare
from core_eval.evaluator import batch_sequences_mc, render_context_mc, render_prompts_mc
from core_eval.score import load_tasks


def summary(rows):
    return {"n": len(rows), "correct": sum(r["correct"] for r in rows),
            "accuracy": sum(r["correct"] for r in rows) / len(rows) if rows else None}


def grouped(pairs, feature):
    result = defaultdict(list)
    for item, row in pairs:
        result[str(feature(item, row))].append(row)
    return {key: summary(value) for key, value in sorted(result.items())}


def normalize(text):
    return " ".join(text.casefold().split())


def strip_punctuation(text):
    return normalize(text).strip(string.punctuation + "‘’“”")


def without_article(text):
    return re.sub(r"^(?:the|an|a)\s+", "", strip_punctuation(text))


def qtext(item):
    context = item.get("context", item.get("query", ""))
    return re.split(r"(?:Final question:\s*)?(?:Question:|\nQ:)", context)[-1].split("\nAnswer:")[0].split("\nChoices:")[0].strip()


def answer_form(text):
    words = text.strip().split()
    first = words[0].casefold().strip(string.punctuation) if words else ""
    if first in ("yes", "no"):
        return "yes_no"
    if first in ("the", "a", "an"):
        return "article"
    if first in ("in", "on", "at", "to", "from", "with", "by", "for", "of", "about"):
        return "preposition"
    if first in ("he", "she", "it", "they", "his", "her", "their", "him", "them", "we", "our"):
        return "pronoun"
    if any(c.isdigit() for c in text):
        return "contains_digits"
    return "other"


def fewshot_indices(n, idx, k):
    # Same ordered population as the trusted scorer, without materializing it.
    chosen = random.Random(1234 + idx).sample(range(n - 1), k)
    return [j + (j >= idx) for j in chosen]


def main():
    manifest = json.loads((PRIOR / "transfer-manifest.json").read_text())
    traces = {key: load_traces(key, value) for key, value in manifest["models"].items()}
    original = json.loads((OUT / "analysis.json").read_text())
    tokenizer = prepare.ensure_tokenizer(build_if_missing=False)
    tasks, baselines = load_tasks(BUNDLE)
    results, cases = {}, []
    for task in tasks:
        name, kind = task["label"], task["icl_task_type"]
        path = BUNDLE / "eval_data" / task["dataset_uri"]
        assert digest(path) == original["dataset_files"][str(path.relative_to(BUNDLE))]["sha256"]
        data = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        random.Random(1337).shuffle(data)
        rows = traces["f5"][name]
        assert set(rows) == set(range(len(data)))
        pairs = [(item, rows[idx]) for idx, item in enumerate(data)]
        d = {"overall": summary(list(rows.values()))}
        if kind == "language_modeling":
            assert all(row["gold"].strip() == item["continuation"].strip() for item, row in pairs)
            wrong = [row for row in rows.values() if not row["correct"]]
            surface, onset, token_roundtrip = Counter(), Counter(), Counter()
            for row in wrong:
                pred, gold = row["pred"], row["gold"]
                if pred.casefold() == gold.casefold():
                    surface["case_only"] += 1
                elif normalize(pred) == normalize(gold):
                    surface["case_plus_whitespace"] += 1
                elif strip_punctuation(pred) == strip_punctuation(gold):
                    surface["plus_edge_punctuation"] += 1
                elif without_article(pred) == without_article(gold):
                    surface["plus_article"] += 1
                else:
                    surface["other"] += 1
                ids = tokenizer.encode([gold])[0]
                if len(ids) != row["gold_tokens"]:
                    token_roundtrip["different_token_count"] += 1
                    continue
                token_roundtrip["same_token_count"] += 1
                meaningful = next((i for i, tok in enumerate(ids) if tokenizer.decode([tok]).strip()), None)
                if meaningful is None:
                    onset["whitespace_only_target"] += 1
                elif row["first_wrong"] < meaningful:
                    onset["before_first_nonwhitespace_token"] += 1
                elif row["first_wrong"] == meaningful:
                    onset["first_nonwhitespace_token"] += 1
                else:
                    onset["later_token"] += 1
            d["disjoint_surface_error_classes"] = dict(surface)
            d["meaningful_onset_errors"] = dict(onset)
            d["gold_reencoding_count_check"] = dict(token_roundtrip)
            d["surface_oracle_core_gain"] = sum(v for k, v in surface.items() if k != "other") / len(data) / 22
            d["answer_form"] = grouped(pairs, lambda item, row: answer_form(item["continuation"]))
            if name in ("coqa", "squad", "jeopardy"):
                d["question_first_word"] = grouped(pairs, lambda item, row: qtext(item).split()[0].casefold().strip(string.punctuation) if qtext(item).split() else "empty")
            if name == "coqa":
                def prior_turns(item):
                    body = item["context"].split("Final question:")[0]
                    return body.count("\nQuestion:")
                d["prior_turn_count"] = grouped(pairs, lambda item, row: "0" if prior_turns(item) == 0 else "1-3" if prior_turns(item) <= 3 else "4-7" if prior_turns(item) <= 7 else "8+")
                d["short_question"] = grouped(pairs, lambda item, row: "25_chars_or_less" if len(qtext(item)) <= 25 else "longer")
                d["literal_answer_in_story"] = grouped(pairs, lambda item, row: normalize(item["continuation"]) in normalize(item["context"].split("Preceding questions:")[0].split("Final question:")[0]))
                d["word_length"] = grouped(pairs, lambda item, row: "1" if len(item["continuation"].split()) == 1 else "2-5" if len(item["continuation"].split()) <= 5 else "6+")
                previous_copy = Counter()
                for item, row in pairs:
                    if row["correct"]:
                        continue
                    before = item["context"].split("Final question:")[0]
                    previous = re.findall(r"(?:^|\n)Answer:\s*([^\n]+)", before)
                    previous_copy["errors"] += 1
                    previous_copy["prediction_equals_previous_answer"] += bool(previous and normalize(row["pred"]) == normalize(previous[-1]))
                    previous_copy["prediction_equals_any_prior_answer"] += normalize(row["pred"]) in {normalize(x) for x in previous}
                d["history_answer_copy_diagnostic"] = dict(previous_copy)
            if name == "bigbench_cs_algorithms":
                d["validity_gold_accuracy"] = grouped([(i, r) for i, r in pairs if i["continuation"] in ("Valid", "Invalid")], lambda i, r: i["continuation"])
        else:
            assert all(row["gold"] == item["gold"] for item, row in pairs)
            d["negated_question"] = grouped(pairs, lambda item, row: bool(re.search(r"\b(?:NOT|EXCEPT|not|except)\b", qtext(item))))
            d["gold_second_rank_errors"] = sum(not row["correct"] and sorted(range(len(row["losses"])), key=lambda k: row["losses"][k]).index(row["gold"]) == 1 for row in rows.values())
            label_output = kind == "multiple_choice" and all(all(re.fullmatch("[A-Z]", c) for c in item["choices"]) for item in data)
            if label_output:
                last_match, gold_match = 0, 0
                by_last = defaultdict(list)
                lengths, cropped = [], Counter()
                mean_losses = Counter()
                k, n = task["num_fewshot"][0], len(data)
                for idx, (item, row) in enumerate(pairs):
                    selected = fewshot_indices(n, idx, k)
                    if idx < 3:
                        expected = random.Random(1234 + idx).sample([j for j in range(n) if j != idx], k)
                        assert selected == expected
                    demos = [data[j] for j in selected]
                    last = demos[-1]["gold"]
                    last_match += row["choice"] == last
                    gold_match += row["gold"] == last
                    by_last[str(last)].append(row)
                    delimiter = task.get("continuation_delimiter", " ")
                    prompts = render_prompts_mc(item, delimiter, demos)
                    context = render_context_mc(item, delimiter, demos)
                    tokens, _, _ = batch_sequences_mc(tokenizer, prompts, context)
                    assert min(1024, len(tokens[0])) == row["context_tokens"], (name, idx)
                    current = render_prompts_mc(item, delimiter, [])
                    current_ids = tokenizer.encode([current[0]], prepend=tokenizer.get_bos_token_id())[0]
                    lengths.append(len(current_ids))
                    cropped["current_example_exceeds_1024"] += len(current_ids) > 1024
                    for j, loss in enumerate(row["losses"]):
                        mean_losses[str(j)] += loss / n
                d["prediction_matches_last_selected_demo_fraction"] = last_match / n
                d["gold_matches_last_selected_demo_fraction"] = gold_match / n
                pred_counts = Counter(row["choice"] for row in rows.values())
                d["independent_marginal_demo_match_fraction"] = sum(pred_counts[int(key)] / n * len(value) / n for key, value in by_last.items())
                d["by_last_selected_demo_gold"] = {key: summary(value) for key, value in by_last.items()}
                d["current_first_option_tokens_median"] = statistics.median(lengths)
                d["current_example_exceeds_1024"] = cropped["current_example_exceeds_1024"]
                d["mean_loss_by_label"] = dict(mean_losses)
                d["context_lengths_reproduced"] = n
            elif kind == "multiple_choice":
                pref = Counter()
                for item, row in pairs:
                    lengths = [len(x.split()) for x in item["choices"]]
                    shortest, longest = min(lengths), max(lengths)
                    pref["prediction_shortest"] += lengths[row["choice"]] == shortest
                    pref["gold_shortest"] += lengths[row["gold"]] == shortest
                    pref["prediction_longest"] += lengths[row["choice"]] == longest
                    pref["gold_longest"] += lengths[row["gold"]] == longest
                    pref["n"] += 1
                d["word_length_preference_including_ties"] = dict(pref)
        # Short original-answer examples are isolated evaluation diagnostics.
        if name in ("coqa", "squad", "agi_eval_lsat_ar", "bigbench_cs_algorithms", "boolq", "lambada_openai"):
            candidates = [idx for idx, row in rows.items() if not row["correct"]]
            if name == "bigbench_cs_algorithms":
                candidates = [idx for idx in candidates if data[idx]["continuation"] == "Valid"]
            if name == "agi_eval_lsat_ar":
                candidates = [idx for idx in candidates if rows[idx]["gold"] != 3 and rows[idx]["choice"] == 3]
            for idx in sorted(candidates)[:2]:
                item, row = data[idx], rows[idx]
                case = {"task": name, "shuffled_idx": idx, "evaluation_only": True,
                        "question_excerpt": qtext(item)[:180]}
                if "pred" in row:
                    case.update(gold=row["gold"][:150], teacher_forced_prediction=row["pred"][:150], first_wrong=row["first_wrong"])
                else:
                    case.update(gold=item["choices"][row["gold"]][:150], prediction=item["choices"][row["choice"]][:150], losses=row["losses"])
                cases.append(case)
        results[name] = d
        print(name, json.dumps({key: value for key, value in d.items() if key not in ("question_first_word", "by_last_selected_demo_gold")}, sort_keys=True), flush=True)
    # Same HellaSwag questions under the official two demonstration settings.
    zero, few = traces["f5"]["hellaswag_zeroshot"], traces["f5"]["hellaswag"]
    assert zero.keys() == few.keys() and all(zero[k]["gold"] == few[k]["gold"] for k in zero)
    paired = {"zero_only_correct": sum(zero[k]["correct"] and not few[k]["correct"] for k in zero),
              "few_only_correct": sum(few[k]["correct"] and not zero[k]["correct"] for k in zero),
              "both_correct": sum(zero[k]["correct"] and few[k]["correct"] for k in zero)}
    choices = [r for r in original["task_summary"] if r["kind"] != "language_modeling"]
    broad = [r for r in choices if r["task"] not in ("agi_eval_lsat_ar", "bigbench_language_identification")]
    scenarios = {}
    for points in (2.5, 3.0):
        scenarios[f"plus_{points}_raw_points_on_11_broad_choice_tasks_plus_5_on_coqa"] = original["core"] + sum(r["core_gain_per_raw_accuracy_point"] * points for r in broad) + .05 / 22
    scenarios["plus_3_raw_points_on_11_broad_choice_tasks_plus_6.5_on_coqa"] = original["core"] + sum(r["core_gain_per_raw_accuracy_point"] * 3 for r in broad) + .065 / 22
    result = {"evaluation_only": True, "base_core": original["core"], "target": [.385, .390],
              "prior_analysis_sha256": digest(OUT / "analysis.json"), "tasks": results,
              "hellaswag_paired": paired, "counterfactual_scenarios_not_forecasts": scenarios,
              "limits": ["No model forward pass, intervention or causal proof.",
                         "Teacher-forced decoded predictions can be incoherent even when each later prediction sees gold history.",
                         "Last-selected-demo correlations do not establish a copying mechanism.",
                         "Surface transforms are diagnostic oracles, never replacement scoring or inference rules.",
                         "First-meaningful-token diagnostics use gold reencoding after verifying token count; no per-token logit traces are available."]}
    (OUT / "answer-audit.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "answer-cases.json").write_text(json.dumps({"evaluation_only": True, "cases": cases}, indent=2) + "\n")
    print("SCENARIOS", json.dumps(scenarios))


if __name__ == "__main__":
    main()
