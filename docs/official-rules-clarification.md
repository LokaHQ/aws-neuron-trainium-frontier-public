# Round 2 rules clarification: trained parameters, stored data, and CORE

## Current clarification — supplied

The user supplied the following organizer clarification in chat on date withheld. Its publication timestamp and public URL were not supplied; provenance is the user-provided text. It corrects the date withheld message below, especially count-based initialization and CORE-based design selection. The existing checkpoint allowance remains: `final.pt` may be at most 1 GiB larger than its eligible trained-parameter bytes.

### Official text

> 1. Trained parameters vs. stored data. A trained parameter starts with no information from the training data (zeros, random values, or constants) and then changes only through gradients of the loss on the model's own outputs, backpropagated through the model. Any update rule is fine, including full-size first steps, row-wise updates and CPU-side updates, and size is unlimited. Correction: a tensor initialized from counts or other statistics of the training data is stored data, even if it is trained afterwards. So is a table trained only by a loss on its own predictions. Quick test: if a tensor's values could be computed from the training data alone, without running the model, it is stored data.
>
> 2. Training data. Only shards 00000–06499 may be used during the run, for anything, including fitting and held-out estimates. Training text must come from those shards. Your code may filter, reorder, repeat, truncate or mask it, and add fixed labels and separators. Text your code writes itself (generated exercises, computed answers, hard-coded text) counts as external data and is not allowed.
>
> 3. CORE. Correction: training data must not contain CORE content (examples, prompts, answers, or anything derived from them). Running CORE on your own models and using the scores to choose between your designs is allowed.
>
> 4. Learned inside the timed run. Weights, gates or tables fitted inside the timed run on permitted data are fine, including fitting after the last optimizer step, as long as it finishes within the budget. Values fitted outside the run are not allowed, whether loaded from a file or embedded in code. Hyperparameters you chose by experiment are fine.

## How this repository applies it

1. **Classify tensors by initialization and update provenance.** Unlimited trained parameters start independently of training data and change only through the model's own backpropagated output-loss gradients inside the timed run. CPU updates, row-wise updates and full-size first steps are allowed. Count/statistic initialization remains stored data after gradient updates. A table optimized only on its own predictions is also stored data; registration as `nn.Parameter` is irrelevant.
2. **Account for every non-eligible byte.** `prepare.checkpoint_size_report()` credits registered parameters and cannot establish eligibility. Report checkpoint bytes minus eligible trained-parameter bytes separately; this must be at most `1 << 30`, including stored data, buffers, metadata and serialization overhead. A registered or gradient-updated tensor can still belong to this allowance.
3. **Training scratch may be discarded.** The date withheld AWS reply permits host-memory count scratch that never reaches `final.pt`. Any saved count-derived structure counts toward the allowance. Run 80's approximately 206 GB of saved count tables remain non-compliant. Run 81's 940 MB compact tables are stored data; its zero-initialized rows trained through the full model loss are a separate class, not count-initialized parameters.
4. **Use only permitted shards for all timed work.** Shards 00000–06499 are the sole source for training, fitting and internal held-out estimates. Shards 06500–06542 remain external evaluation inputs to the trusted scorers after training, never fitting or within-run estimates. Filtering, reordering, repetition, truncation, masking and fixed labels/separators are allowed; generated exercises, computed-answer text and other authored training text are external data and forbidden.
5. **Use CORE to compare designs; exclude its content from training.** Scores on our own models may guide design selection. The previous blanket ban on CORE-score-informed design/data selection is superseded. CORE examples, prompts, answers and all derivatives must remain outside training data. Existing causal-inference and anti-shortcut constraints still apply; this permits score-based comparison, not importing task content.
6. **Finish every fitted value inside the budget.** Fitting weights, gates or tables after the last optimizer update is allowed if it completes within the timed budget on permitted data; reserve and charge that work and finalization. Fitted values from separate jobs cannot be loaded or embedded. Experiment-selected hyperparameters are allowed, with provenance recorded. Fitting within the run does not exempt stored data from its size cap.

Every plan's compliance section (see [research rules](../autoresearch/AGENTS.md#run-protocol)) records tensor initialization/update provenance, eligible trained-parameter bytes, all remaining checkpoint bytes, fitted-value timing and shard provenance, and the source of training text. Historical plans and receipts are preserved; their compliance claims must be read against the correction above.

## Historical message — superseded where corrected

Official AWS message to all teams, posted date withheld and supplied verbatim by the user on date withheld. Retained for provenance; its allowance for count-initialized trained parameters and its blanket CORE-selection ban are corrected above.

> Round 2 rules clarification: trained parameters, stored data, and CORE
>
> Thanks to everyone who raised this in the open. This is the official clarification. It applies equally to every team and every submission, past and future.
>
> **1. Trained parameters vs. stored data**
> final.pt may be at most 1 GiB larger than the bytes of its trained parameters. A trained parameter is a tensor whose values are updated from training-loss gradients during your timed run. Registering a tensor as nn.Parameter does not by itself make it one.
>
> These are stored data. They count against the 1 GiB allowance, even if they are registered as parameters:
> - count or frequency tables built from training data, and anything derived from counts
> - copies or encodings of the training token stream, and indexes into it
> - retrieval or lookup stores filled by scanning data rather than by gradients
>
> Gradient-trained tensors have no size limit. That includes very large embedding or memory tables, and tensors initialized from data statistics, as long as gradients then train them during the run. Stored data is permitted as long as all non-parameter bytes stay within 1 GiB.
>
> **2. Nothing learned outside the timed run**
> Weights, gates, or other learned constants fitted outside the timed run count as pretrained weights and are not allowed, whether they're loaded from a file or embedded in code. Hand-set hyperparameters are fine.
>
> **3. CORE**
> Do not design, select, or tune training data, synthetic or otherwise, using CORE results, answers, or task knowledge. This falls under the existing ban on using CORE data and task-specific heuristics.
>
> If you have any question, feel free to ask in channel or DM.

## AWS reply to Loka's question about run 80

Direct message from AWS (guangtai), supplied verbatim by the user on date withheld in answer to Loka's two questions (is run 80 `sub-6cdced0d` acceptable as submitted; may count tables live in host memory during training with only a table of at most 1 GiB saved). It is a reply to our question, not a public announcement.

> 1. These tables are stored data. Their values come from counting, not gradients, and that doesn't change when you register them as frozen int32 parameters. At about 206 GB they're far over the 1 GiB allowance, so sub-6cdced0d doesn't comply as submitted. We'll announce separately how entries already on the board are handled. Please don't build on this design for now.
> 2. Yes. Count tables kept in host memory during training and then discarded are fine. Anything you save to final.pt counts toward the 1 GiB limit together with all other non-parameter bytes. The gradient-trained rows they index have no size limit.

date withheld consequence: run 80 is non-compliant as submitted (confirmed by AWS); board handling had not yet been announced. On date withheld the public API no longer lists run 80 and lists run 75 as our team entry; this does not establish run 80's portal status. Training-time count tables in host memory that are discarded are allowed. Whatever count-derived data is saved, in any form, counts toward the 1 GiB together with every other non-parameter byte. Gradient-trained rows indexed by count lookups are unlimited. "Do not build on this design" refers to run 80's 206 GB saved tables; the 206 GB scratch plus at most 1 GiB saved structure of [run 81](../autoresearch/runs/81-count-memory-1gib/report.md) follows answer 2.
