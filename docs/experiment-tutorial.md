# Learning to select tool-calling examples

[中文自学教程](experiment-tutorial.zh-CN.md)

[Task and background](#task) · [Data](#data) · [How suggestions changed the study](#feedback) · [Decisions in order](#history) · [Reading the results](#scoring) · [Hands-on code lab](#lab)

<a id="task"></a>

## The decision behind the experiment

Suppose a team has 4,000 examples of how to call software tools and can keep 1,000 to fine-tune its language model. Drawing 1,000 at random costs almost nothing. A second option is to train a smaller **proxy model**, observe which examples it learns in similar ways, and select a few examples from each group. The **target model** then trains on those selected examples. The proxy sends the target a list of training IDs. The target starts from its own pretrained weights.

SmallToLarge (S2L) introduced this selection strategy. A loss is a numerical penalty for an incorrect or low-confidence prediction. Recording one example's loss several times during training gives its *learning trajectory*. For instance, two examples could finish at the same loss even though one was easy from the start and the other improved late. Under the original authors' assumptions, similar trajectories are related to similar gradients, the directions in which examples push the model's weights. On MathInstruct, the authors reported matching full-data performance with about 11% of the examples in their setting. A similar gain on tool calls is an empirical question. [Original S2L paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/97fe251c25b6f99a2a23b330a75b11d4-Abstract-Conference.html)

Our change concerns **what to measure**. A tool call contains predictable markup, a function name and argument values. A model can learn the markup early and still struggle to write the right date. We therefore compared three ways of selecting training requests. **A** samples uniformly, **B** clusters whole-answer trajectories, and **C** clusters separate trajectories for function names and argument values. C versus B asks whether changing the representation helps. C versus A asks whether the extra work of using a proxy pays off at the same target training-token budget. A business that would spend the saved proxy time on more target training has a further question that requires an equal-time experiment. [Research design](research-plan.md) · [Related-work guide](references.md)

## Follow one request from text to a reference call

Consider this invented request: “Where is order 0082?” An application supplies a catalog of tools the model may choose from. A **schema** describes a tool's name, its arguments, their types and which keys are required. Here the relevant tool is `track_order`, with one required string argument, `order_id`. A model that picks `cancel_order` chose the wrong operation. One that picks `track_order` and writes `0083` looked up the wrong order. The leading zeros in the correct ID matter because the schema treats the ID as a string.

The **reference** is the answer against which a prediction will be scored:

```json
{"name":"track_order","arguments":{"order_id":"0082"}}
```

This object describes one call. During training the model sees a sequence of tokens, obtained by applying its **chat template** to the tool list and messages. In this repository's Qwen format, the corresponding answer text looks like this:

```text
<tool_call>
<function=track_order>
<parameter=order_id>
0082
</parameter>
</function>
</tool_call>
```

Here `track_order` supplies the function-name signal, `0082` supplies the argument-value signal, and `order_id` is the argument **key**. Keys and markup still help train the model to write a valid response. C specifically measures how well the model predicts the name and values when choosing training examples. You can examine this example as the first record in the small, hand-written scoring fixture. [CPU example records](../examples/calls.jsonl) · [Example format](../examples/README.md)

<a id="data"></a>

### How Amazon Turnstile becomes the study data

The downloader pins a version of Amazon's Turnstile Synthetic Domains data and its API definitions. The preparation code selects a single-turn task with one reference call. For each retained request it builds a list of six tools—the reference function and five distractors—shuffled reproducibly to avoid always putting the answer in the same position. It parses the recorded call, validates argument keys and types against the schema, and constructs system, user and assistant messages. The assistant's reference call is used for training and scoring the proxy. The target gets the tool definitions and conversation prefix when generating its test answer. The repository distributes code, synthetic teaching fixtures and aggregate measurements. Obtain the source dataset under Amazon's CC BY-NC 4.0 license. [Data card](https://huggingface.co/datasets/amazon/Turnstile-Synthetic-Domains) · [Downloader](../scripts/download_inputs.py) · [Preparation code](../scripts/prepare_experiment.py)

A random split by row can give a misleadingly easy test. “Track order 0082” and “Track order 2047” could fall in different splits even though they share almost the same wording. The preparation script compares normalized text and versions with copied strings, numbers and dates masked. It also groups candidates with high overlap in three-word sequences. It then draws representatives by group. This reduces overlap of these forms while still allowing the same tool or domain to occur in training and testing. It does not establish what appeared in a base model's pretraining corpus. [Split checks and published fingerprints](reproduce.md)

| Split | Requests | What the team used them for |
|---|---:|---|
| Debug | 3 | Inspect formatting and validate the implementation separately from the main pool. |
| Pilot | 200 | Measure the starting target model and check that the task leaves room for improvement. |
| Training pool | 4,000 | Fit the proxy, record trajectories, and draw each training subset or train from the full pool. |
| Development | 400 | Inspect training progress and study the influence of seeds and training cost. |
| Original test | 2,000 | Measure the initial comparison. Subsequent explanations prompted by those scores are exploratory. |
| Reserved test | 1,500 | Test the locked models and primary comparisons on previously unused requests in Round 2. Round 3 reused them. |
| BFCL Live | 256 + 300 | External evaluation with a different source and checker, reported separately for single- and multiple-candidate single-turn tasks. |

## What a model learns from an answer

A tokenizer represents text as a sequence of integer IDs. A token may cover a word, part of a word, digits or punctuation. At each position the model assigns a probability to every possible next token. For the correct next token with probability `p`, the cross-entropy loss there is `−ln(p)`. Giving the correct token probability 0.9 incurs a loss of about 0.105, whereas probability 0.1 incurs about 2.303. Lower is better. During **supervised fine-tuning (SFT)** the training code uses the correct preceding tokens, including the reference answer prefix, when predicting each next token. This is called *teacher forcing*. At test time the model must condition on its own earlier output, so low reference loss does not guarantee a correct generated call.

The code keeps the pretrained weights largely fixed and trains **LoRA** adapters on the text decoder's `up_proj` and `down_proj` layers. A linear layer with weight matrix W normally computes Wx. LoRA learns two small matrices whose scaled product adds a low-rank change to W. In this study the rank was 16, the scale parameter alpha was 32, and LoRA dropout was 0.05. Both models use the complete supervised reference answer as the optimization target. The field losses described below are **measurements made with frozen weights**. They do not introduce three backpropagations or three separately trained proxies. [Training recipe](../scripts/train_experiment.py) · [Field-loss validation](field-loss-validation.md)

| Training term | Meaning in this experiment |
|---|---|
| Proxy and target | Qwen3.5-0.8B learns once on 4,000 candidates. Qwen3.5-2B is fine-tuned separately for each target training condition. “B” after the model size means billion parameters. |
| Minibatch and optimizer step | One GPU minibatch contains four examples. Gradients accumulate over four minibatches before one update, giving an effective batch of 16. AdamW uses a learning rate of 0.0001 with five warmup steps, then a constant rate. |
| Epoch and checkpoint | An epoch is a pass over the training set. At 16 examples per update, one proxy epoch on 4,000 examples gives 250 updates. A checkpoint is a saved model state, here represented by the base and, after adaptation, its saved adapter. |
| Input and supervised tokens | The prompt, tool definitions and assistant answer consume input tokens and compute. Only positions marked as supervised contribute to the answer loss. The label value `-100` tells the training loss to ignore a position. |
| Training-token budget | The 1,000-example (25%) comparison uses a threshold of 3,005,228 nonpadding input tokens. The 400-example (10%) comparison uses 1,202,092. Each target stops on the first optimizer step reaching the applicable threshold; the final batch can cross it. |

## How one forward pass yields multiple trajectories

Take a toy ten-token answer with one function-name token of loss 0.1, two value tokens with losses 1.8 and 0.6, and seven other tokens of loss 0.05 each. The whole-answer mean is `(0.1 + 1.8 + 0.6 + 7 × 0.05) / 10 = 0.285`. The function-name mean is 0.1. The argument-value mean is `(1.8 + 0.6) / 2 = 1.2`. The three numbers come from the same ten token losses. A whole-answer average weighs fields in proportion to their token counts. The separate means preserve which field contributed the uncertainty.

The implementation first locates character spans in the rendered **assistant answer**, where the correct function and argument values are known. This prevents an occurrence of `track_order` in the prompt's tool list from contributing to the function-name mean. It then maps those spans to tokenizer offsets at supervised positions. For nested structures it marks scalar leaf values and skips object keys. A token overlapping a value and adjacent punctuation is counted as a whole token. The next-token shift matters: to score a reference token at position `t`, read the prediction from position `t−1`. The code compares the manually averaged answer loss with the model loss in its validation fixture. [Span identification and numeric checks](../scripts/verify_tool_call_loss.py) · [Batch scoring](../scripts/score_trajectories.py)

Score the same 4,000 candidates at proxy steps **0, 10, 30, 80 and 250**. Step 0 measures the unadapted model. At each checkpoint a forward evaluation yields all required field sums and token counts. Across the pool this is 20,000 example-checkpoint evaluations, batched in practice. Saving early checkpoints matters because a field already mastered by step 30 can look equally easy at every later observation.

| Selector | Per-example input to clustering | What the comparison asks |
|---|---|---|
| A | No clustering. Uniform draw without replacement. | What does the inexpensive baseline achieve? |
| B | Five whole-answer means, one per checkpoint. | How does the original style of trajectory work here? |
| B′ | Five means over the union of name and value tokens. Longer fields carry more weight in each mean. | Does filtering out the other supervised tokens help? |
| C | Five name means and five value means, giving ten coordinates. | Does representing the two fields separately provide additional information? |

The selector standardizes each feature column across candidates so that its numerical scale does not dominate distance. K-means then groups examples by proximity to a learned center in this standardized space. A cluster can contain different tools whose *learning patterns* are similar. For a hand calculation, imagine three clusters with 60, 35 and 5 eligible requests and a quota of 12. Drawing four from each gives the smallest cluster four slots, while uniform sampling would give it only 0.6 slots on average. In the study the algorithm uses up to ten clusters, allocates slots in rounds, and redistributes slots once a cluster runs out of examples. Which requests actually help the 2B model can only be assessed after fitting and evaluating it.

Some requests have no argument-value tokens. Their value-loss mean would divide by zero. The trajectory arms reserve the same rounded proportional quota for these requests and share the subset drawn from their function-name trajectories. A draws uniformly over the full pool as usual. For reproducibility, the selector verifies candidate IDs and file hashes across all five checkpoints. The clustering initialization seed stays at 42, while the sampling seed changes the within-cluster draws. Once the selector writes the chosen rows, the target training code receives complete training examples—including their full reference answers. [Study selector and quota rules](../scripts/select_experiment.py) · [Portable selector input and worked command](../examples/README.md)

<a id="scoring"></a>

## Train the target under a fixed budget

The selector returns training IDs. For each method and seed, start a new Qwen3.5-2B adapter from the same base model, load the full requests and reference answers for those IDs, and train it. Each adapter learns to produce the entire answer. An improvement by C over B would therefore be evidence about the effect of changing which examples entered training. C versus A asks a second practical question: does computing trajectories help enough to justify running the proxy at all?

A fixed number of requests can still entail different amounts of computation. One tool schema might fit in a paragraph, another might take several pages. We count **nonpadding input tokens**, including prompt and answer, and stop at the first optimizer update that crosses the assigned threshold. The 4,000 training examples contained 6,010,456 such tokens in total. The budget is twice the subset size times the mean pool length, rounded up. Each comparison has its own cap.

| Target-training decision | Available examples | Token cap | Interpretation |
|---|---:|---:|---|
| Choose a 25% subset with A, B or C | 1,000 | 3,005,228 | About two passes through a subset of average length |
| Choose a 10% subset with A, B or C | 400 | 1,202,092 | Same nominal passes, smaller subset and less training |
| Draw from the full pool at the larger cap | 4,000 | 3,005,228 | Enough for about half the pool's token volume |

A microbatch contains four examples; four microbatches contribute to one optimizer update. An update that takes the cumulative count from just below the cap to just above it completes normally. Thus different policies can stop at different steps and overshoot slightly. Full-pool access diversifies the examples available to the sampler; some examples can remain unseen. Comparing the full pool at 3.01 million tokens with a 400-request subset at 1.20 million tokens changes **both** access and training time. The third-round comparison instead puts full-pool access and its fixed-subset control under the same cap. [Training protocol](reproduce.md) · [Token-count callback](../scripts/experiment_callback.py) · [Round 3 design](../results/followup/round3-registration.json)

## Grade a generated call and read the error table

At evaluation time vLLM generates greedily from a cached prompt, with a 4,096-token context and up to 512 new tokens. The internal scorer parses the response, checks that exactly one call was produced, compares the function name, and checks the complete argument object against the reference using the tool schema. JSON object keys can appear in a different order. A missing key, a wrong value or a type mismatch can each make a whole call incorrect. Accuracy is the number of correct calls divided by the number of requests. [Generation and scoring code](../scripts/evaluate_experiment.py)

Consider a **synthetic** reference argument object `{"address":{"city":"Oakland","zip":"94612"}}`. Suppose the predicted function is correct and its arguments are `{"address":{"city":"Oakland","state":"CA"}}`. Two paths explain the failure: the prediction omits `address.zip` and adds `address.state`. It gets one entry in the missing-key column, one in the extra-key column, and zero credit for the entire call. Checking only whether the parent `address` exists would lose the distinction. Whether a real tool would accept either call depends on the tool and task. The experiment compares references without executing the tools. [Path-level error analysis](../scripts/summarize_reserve_errors.py)

| 25% target-token budget | Entire call correct | Wrong value | Missing key | Extra key | Wrong function |
|---|---:|---:|---:|---:|---:|
| A, uniform subset | 4,139 | 2,893 | 256 | 272 | 109 |
| B, whole-answer trajectories | 4,093 | 2,939 | 183 | 312 | 129 |
| C, field trajectories | 4,099 | 2,957 | 289 | 234 | 97 |
| Full-pool access | 4,215 | 2,844 | 173 | 316 | 99 |

Each row pools five predictions per request for the same 1,500 reserved requests, one from each training seed. Relative to B, C averaged **(289 − 183) / 5 = 21.2** more predictions with a missing key and **(312 − 234) / 5 = 15.6** fewer extra-key cases per seed. Its net gain in correct calls was only **(4,099 − 4,093) / 5 = 1.2** per seed. Error categories can overlap within a prediction, so their separate changes cannot be added up to obtain an accuracy gain. Wrong values were the most frequent error in every policy. [Report, Table 4](../deliverables/report.pdf#page=4) · [Counts and contrasts by seed](../results/followup/reserve-error-types.json)

## Read the three rounds in the order the evidence arrived

A percentage point (pp) is an absolute accuracy difference: going from 54% to 55% is a gain of 1 pp. All rows below compare models answering the same requests within a row.

| Stage | Test requests and training seeds | What happened |
|---|---|---|
| 1. Explore a representation change | Original 2,000 requests; seeds 42–44 | C averaged 55.23%, B 53.70%, and A 55.68%. C exceeded B by 1.53 pp yet trailed the inexpensive uniform baseline. |
| 2. Test whether that gain repeats | Same original test with two more seeds, then 1,500 previously reserved requests with all five seeds | C−B shrank to +0.90 pp on the original test and +0.08 pp on the reserve. Reserved accuracy was 55.19% for A, 54.57% for B, 54.65% for C, and 47.27% for the untuned target. |
| 3. Change subset size or access to the pool | Same 1,500 requests, already examined; five seeds | At the smaller cap C scored 52.92% and A 53.41%. At the larger cap the full-pool policy scored 56.20%, compared with 55.19% for A. |

In Round 2 the team fixed the model roster, prompts, scoring and primary comparison before observing the reserve scores. The opening date was advanced by a documented amendment made before opening. In Round 3 the team registered the new training comparisons after seeing the Round 2 outcomes. That chronology makes the later findings follow-up evidence on an **already examined test**. Nineteen new training runs yielded 24 newly evaluated configurations: 15 small-subset fits, two saved budget endpoints for each of four full-pool fits, and one previously archived early endpoint. Each of those configurations then answered the same reserve, yielding 36,000 generations. [Opening amendment](round2-opening-amendment.md) · [Reserved results](../results/followup/round2-holdout.json) · [Third-round results](../results/followup/round3-results.json)

### Work one paired comparison by hand

At seed 42 on the reserve, 97 requests were correct only under C and 75 were correct only under B. Shared successes and shared failures cancel, giving **100 × (97 − 75) / 1,500 = +1.47 pp**. Repeat at seeds 43–46 and the differences are −1.13, +1.93, −0.53 and −1.33 pp. Across the five runs C produced six additional correct calls: **100 × 6 / 7,500 = +0.08 pp**. The experiment still has 1,500 unique requests and five training-seed pairs. The 47.27% base accuracy on the reserve also matters: random-subset fine-tuning improved that base by 7.92 pp even though the extra selector computation produced no reliable additional gain. [Matched counts for all five seeds](results.md#final-evaluation-on-1500-reserved-requests)

Two uncertainty calculations answer different questions:

- **Keep the trained models fixed and resample requests.** A paired request bootstrap draws request groups with replacement, preserving both methods' answers to each sampled request. On the original three-seed comparison, the 95% interval for C−B was [+0.60, +2.48] pp. It measures how much the comparison varies with the test examples for those specific trained models.
- **Keep the test requests fixed and vary the training runs.** Compute the paired difference once per seed, then a t interval over those differences. On the same original comparison the interval was [−0.34, +3.40] pp. On the five-seed reserve it was [−1.80, +1.96] pp. The registered one-sided test gave p = 0.456. The data allow both a modest benefit and a modest loss. Selection and training seeds changed together, so this interval reflects their combined variation.

A larger test set helps with request uncertainty. More independent training runs help with seed uncertainty. Using the observed seed-difference standard deviation of 1.52 pp, a planning calculation put the requirement at about 16 paired seeds for 80% power to detect a 1 pp gain with a one-sided 0.05 test. The estimate depends on the variability of five pairs and could change in a new study. [Seed sensitivity and power calculation](../results/followup/round3-seed-noise.json)

Round 3 declared two primary comparisons and used Holm correction to limit the chance of a false positive across both. For the full-pool gain of +1.01 pp, the ordinary single-comparison seed interval was [+0.02, +2.01] pp. The two-comparison procedure gave adjusted p = 0.094. For the 10% C−A result of −0.49 pp, adjusted p = 0.564. Both adjusted p-values exceed 0.05. Full-pool access remains a promising comparison for a fresh test. Its observed effect combines access to a broader sampling pool with less repetition of particular examples. [Registered contrasts and test outputs](../results/followup/round3-results.json)

### What else might explain the early gain?

**Does separating the fields matter in its own right?** B′ pools all name and value tokens into one mean at each checkpoint; C retains their two means as separate coordinates. In the original three seeds, B′−B was +1.07 pp and C−B′ was +0.47 pp. On the reserve, using the same three seeds, these differences were +0.27 and +0.49 pp and both seed intervals included zero. B′ is useful because it separates two design choices: removing syntax tokens and giving the remaining fields independent coordinates. [Ablations in the report](../deliverables/report.pdf#page=4)

**Could B's preference for long, difficult examples hurt it?** In the original training audit B selected arguments averaging 19.58 value tokens, compared with 15.37 for A. E2 samples randomly within bins to match B's length counts. E2b matches A's length margins and B's proxy-difficulty margins. On the reserve E2−A was +0.17 pp, E2b−A was −0.32 pp, and deliberately shifting the training mean toward 24 versus 12 value tokens gave a long-minus-short difference of −0.15 pp. All three seed intervals included zero. These interventions confirm that composition can be changed; they leave its effect on accuracy uncertain. [Sampling controls and intervals](results.md#final-evaluation-on-1500-reserved-requests)

**Would the conclusion travel to another benchmark?** On two single-turn BFCL Live panels the study used the official abstract syntax tree (AST) checker. Across 256 requests with a single candidate function C averaged 72.89%, B 71.33%, A 73.91%. Across 300 requests with multiple candidate functions C and A both averaged 72.00% and B 71.67%. Multiple *candidates* means the model must choose from a list; the scored request still calls for one function. These descriptive results cover those two categories. A leaderboard-wide claim or a claim about a multistep agent would need different evaluations. [External evaluation and panel details](results.md#external-evaluation-on-bfcl-live)

**What decision can someone make from this?** For a fixed subset under the tested conditions, uniform sampling is an inexpensive default. Fitting the shared proxy and scoring its candidates took about 41 minutes on an A40; that cost can be shared when multiple selectors reuse one trajectory file. The matched target-token budget did not test what would happen if A invested those saved minutes in additional target training. The reserve analysis describes a shift in error types, and the teacher-forced name losses saturated early. Neither observation proves why a gain failed to replicate. A blinded review of omissions against each request and tool schema could distinguish missing required inputs from omitted optional fields present in the reference. Replicating on fresh requests or a different model family would address a separate question about generalization. [Compute accounting](../results/compute-time.json) · [Scope and limitations](../deliverables/report.pdf#page=6)

<a id="history"></a>

## How the experiment changed as evidence arrived

A, B and C all fine-tuned the same target model. A drew a uniform random subset; B selected with whole-answer loss trajectories; C selected with separate function-name and argument-value trajectories. The project underwent several revisions because each comparison left a different question open. The order matters. A result on a development set can motivate the next test; a result on a test set already examined can motivate an explanation, but confirmation requires a separate test.

### 1. The first development runs raised a question about randomness (November 23)

On the 400 development requests, C led B by 4.25 percentage points at seed 42. When both the selection seed and the target-training seed changed to 43, the gap reversed to −3.50 points. Changing both together meant that the reversal could come from the draw, target optimization, or their interaction. Before opening the original test, the team added a small crossed diagnostic. Four new target fits completed the two off-diagonal cells for B and C. Holding the selected subsets fixed at seed 42 and changing only the training seed took C−B from +4.25 to −3.25. Training randomness alone could reverse this ranking for those subsets and development requests. Two levels of each seed gave too little evidence to estimate how much variance each source contributes in general. [Development log and decision](experiment-log.md) · [Crossed-seed counts](../results/crossed-seeds.json)

### 2. A promising original test led to a more specific question (November 23–24)

On 2,000 originally held-out requests, C beat B at each of three seeds (+2.40, +1.05 and +1.15 points). The mean C−B was +1.53, while C−A was −0.45. At this point the most defensible finding concerned the choice of representation *among proxy methods*. The data did not show that paying for a proxy improved on a uniform draw. B and C differed in two ways: C discarded other tokens, including formatting and argument keys, and represented names and values separately. A pooled-field arm, B′, had already been locked for seed 42. It discarded the same tokens as C while pooling both fields into one trajectory. The team subsequently filled in its two missing seeds. Across the original three seeds, B′−B was +1.07 points, and C−B′ was +0.47. Masking therefore remained a plausible contributor to the early signal; the smaller C−B′ estimate was uncertain. [First results and B′ ablation](results.md) · [Follow-up batch](../results/followup/phase1-registration.json)

### 3. The selected questions looked longer and harder. Was that the cause? (November 24)

B's selected requests averaged 19.58 argument-value tokens, compared with 15.37 for A. Several trajectory methods also favored examples the proxy found difficult. An association within the selected data cannot tell us what would happen if the training sample changed. E2 drew randomly within length bins while preserving B's quotas. E2b preserved A's length quotas and matched B's quotas for initial argument difficulty. E3 removed a fitted length trend from the whole-answer features; E4 sampled by tool name. These interventions changed which individual examples were selected. Matching the margins did not hold every tool, difficulty and length combination fixed. On the original test and the original three seeds, E2−A was −1.25 points and E2b−A was −0.32. The first estimate encouraged a length hypothesis, but the team had already used these requests to discover it. They reserved 1,500 unused request groups and preregistered a stronger test that would actively shift the length distribution. [Selection and controls](improvement-plan.md) · [E2b measurements](../results/followup/e2b-results.json) · [Round 2 registration](round2-preregistration.md)

### 4. The team separated two kinds of replication before drawing its conclusion (November 24–25)

Two more seeds were added for A, B, C, E2 and E2b. Five short-argument and five long-argument target runs completed the twenty new fits. On the **old requests**, C−B averaged +0.90 across five seeds; the two new seed differences were +0.40 and −0.50. Adding seeds tested training repeatability while holding the examination questions fixed. The second check asked how the frozen models behaved on **new requests**. The 47 model configurations, scoring rule and sole primary comparison (five-seed C−B) were committed before evaluating the 1,500-request reserve. The original opening date was December 5. A November 25 amendment brought it forward after the old-test and external BFCL results were known and before anyone inspected the reserve outcomes. It changed the date only. [Old-test contrasts](../results/followup/round2-legacy.json) · [Frozen panel](../results/followup/round2-holdout-freeze.json) · [Dated opening amendment](round2-opening-amendment.md)

On the reserve, C−B averaged +0.08 points (95% paired-seed interval −1.80 to +1.96; preregistered one-sided p = 0.456). The direct long-minus-short comparison averaged −0.15 points; E2−A became +0.17. The length distribution of B really had shifted. Its performance deficit did not reliably follow when the team deliberately changed that distribution. The confirmation supports a narrower conclusion: the original field advantage and its proposed explanation did not replicate convincingly under this protocol. The precision still permits some benefit or harm. [Reserved results](../results/followup/round2-holdout.json) · [Interpretation](results.md)

### 5. A single full-pool result motivated two training decisions (November 25–26)

At seed 42 on the reserve, sampling from all 4,000 examples under the same target-token cap had scored 2.13 points above A's fixed 1,000-example subset. Was greater access to distinct requests helpful at fixed training volume? Could a trajectory selector help when it retained only 400 examples? The team registered two primary contrasts, added four full-pool training runs and trained A/B/C at five seeds each at the smaller budget. The original seed-42 full-pool run was reused. Nineteen new fits and archived checkpoints supplied 24 newly evaluated configurations. Within each budget, all policies faced the same token cap. Across budgets, both the subset size and token cap changed. On the **reused** reserve, the five-seed full-pool advantage at the larger budget was +1.01 points (Holm-adjusted p = 0.094); at the smaller budget, C−A was −0.49 (adjusted p = 0.564). Neither met its registered threshold. These were planned comparisons for new fits on familiar requests. Independent validation on a new collection remains open. [Pre-training commitments](../results/followup/round3-registration.json) · [Third-round results](../results/followup/round3-results.json)

### 6. Reviewing the final error table uncovered a bookkeeping error (November 28)

A draft analysis determined whether a predicted argument was extra by checking only the first key in its path. A prediction containing an `address` object could therefore receive an extra-key label when the actual problem was its missing `address.city` field. The fix checks the full path, including list indices, and verifies that all twenty prediction files contain the same 1,500 unique request IDs. Recounting the 30,000 existing predictions gave C relative to B an average of **21.2 more missing-key cases** and **15.6 fewer extra-key cases** per seed. The complete-call scorer had already marked those answers incorrect, so the correction changed the breakdown but left every primary accuracy and hypothesis test intact. A separate, still planned manual review will ask whether the omitted nested keys were required by the tool schema or optional fields present in the reference. [Classification fix and tests](https://github.com/yjing86/s2l-tool-calling/commit/1a1e789) · [Corrected counts](../results/followup/reserve-error-types.json)

**Which ideas remained proposals?** The longer planning documents also considered sample-averaged training loss, a length-controlled *field* selector and an arm focused on medium-difficulty requests. The third-round registration did not include them. The project measured the roughly 41 minutes spent training and scoring the shared proxy; it did not train a random arm for exactly that much extra wall time. Use the registrations and result files to distinguish completed comparisons from proposed extensions. [Third-round scope](round3-plan.md) · [Measured proxy time](experiment-log.md)

<a id="feedback"></a>

## How feedback changed the study

The design reviews raised the first, second, fourth and fifth questions below. The project team also asked whether the GPU-time comparison was fair. The sixth change came from checking the course instructions and submission files; the seventh addresses a manuscript review. The questions are paraphrased. The linked plans record decisions and the results files show which experiments actually ran.

1. **Does the motivating example even belong to the task?** A design review noticed that the draft illustrated a single-call study with row 42, a two-call request. It also questioned switching to double calls if the one-call baseline scored too highly. The study fixed its scope at one reference call and replaced the example with single-call row 49. On the initial CPU check under the recorded template, its whole-answer loss was 0.094, its name loss 0.009 and its value loss 0.160. That example demonstrates dilution in an average. It cannot tell us which examples will improve a trained target. The team evaluated the unadapted target on a separate pilot and ultimately on the held-out requests. [Design change](https://github.com/yjing86/s2l-tool-calling/commit/b9235365323d75c9b6e02f202f775862fcbe772b) · [Field measurements and template details](field-loss-validation.md)
2. **Could four equally spaced checkpoints miss the part of training that matters?** The first proposed schedule allocated little resolution to the early updates. The revised schedule measured steps 0, 10, 30, 80 and 250, giving C ten coordinates per example. The concern turned out to be measurable: 53.35% of the pool already had name loss below 0.01 at step zero, rising to 84.85% by step 10 and 96.35% at step 250. The same review prompted a larger original test (800 proposed, 2,000 used) and paired repeats of random sampling as well as B and C. More test requests improve our view of request-to-request variability. Rerunning training addresses a different uncertainty. [Schedule, test size and seed revision](https://github.com/yjing86/s2l-tool-calling/commit/67cf9e2881c3f0d0838bec5e91ba9d207cdb11a5) · [Measured loss dynamics](experiment-log.md)
3. **What if random sampling spends the selector’s saved time on training?** This question in the project discussion exposed two distinct budgets. The team matched target input tokens within each comparison and timed proxy training and scoring separately. A standalone trajectory selector paid about 41 extra A40 minutes. A person choosing a method for one training job would pay that cost once. Reusing the proxy during a research comparison spreads its cost over multiple arms. The completed study gives no measured accuracy for a random policy that reinvests exactly those minutes. The matched-token full-pool run answers a different question about access to training examples. [Budget design](research-plan.md) · [Measured cost and scope](../deliverables/report.pdf#page=4)
4. **Can the easiest explanation of a loss survive a control?** A review noted that several trajectory selectors chose cases the proxy found hard. B also favored longer arguments. Comparing accuracy on functions a method happened to select with accuracy on other functions mixes exposure with intrinsic difficulty. The team compared policies on the same test requests and trained controls. E2 randomly drew within B’s length quotas. E2b drew with A-like length quotas and B-like initial difficulty quotas. On the reserve their differences from A averaged +0.17 and −0.32 percentage points, respectively, with both seed intervals crossing zero. The controls change the actual selected examples along with the quotas. They temper the early causal story and leave room for other differences, including tool identity and argument structure. [Control rationale and achieved balance](improvement-plan.md#9-review-follow-up-distinguish-proxy-difficulty-from-argument-length) · [Reserved-test results](results.md)
5. **Which attractive extensions deserved target-model training?** Review suggestions included a hidden-state probe trained on generated values, averaging each training example’s loss separately, and correcting length bias within the **field** selector (C-LC). The research plan describes how to compare the probe fairly; the completed study has no result for those three variants. E3, which actually ran, residualized **whole-answer** trajectories for length. The 10% budget suggestion did become a separate registered study. At 400 examples C scored 52.92% and random scored 53.41% on the reused reserve. Thus the small-budget experiment addresses whether field selection helps under a tighter budget; it supplies no evidence for or against a probe or a new weighting rule. [Probe proposal](research-plan.md) · [Round 2 scope](round2-preregistration.md) · [Round 3 registration](../results/followup/round3-registration.json) · [Results](results.md)
6. **Does the report distinguish a completed analysis from a future one?** A review of the submission found that the summary and slides still described the reserved-set error analysis as future work even though the report already contained it. Checking the code also exposed a nested-key counting error. The team recomputed the diagnostics from 30,000 saved predictions, updated all three deliverables, and assigned speaking blocks to four people under the course presentation guidance. The follow-up proposed to the TA is now a manual review of nested omissions against each tool’s required and optional fields. The submission-ready materials describe that review and a response to future presentation feedback as planned work. The attribution for the earlier suggestions is project design review. [Counting correction](https://github.com/yjing86/s2l-tool-calling/commit/1a1e789a8ebc3618644016ad056128efd5ed0e43) · [Summary](../deliverables/summary.pdf) · [Four-speaker guide](project-story.md)

7. **Could a reader learn anything from the negative result beyond its p-value?** A manuscript review asked for an explanation tied to model behavior and for a clearer distinction between two sources of uncertainty. The team brought existing measurements into the report. By the last checkpoint, 96.35% of candidates had function-name loss below 0.01; in the original B/C comparison both systems chose the right tool and call count on 98% of the paired requests. These observations make it plausible that name loss was a weak way to distinguish useful training examples. They do not establish the cause. The revised analysis also contrasted intervals for resampled test requests with intervals across training seeds. That explains how an apparently precise first result could shrink on replication, and why the estimated need for 16 paired seeds is a planning figure rather than evidence of a hidden gain. [Field diagnostics and uncertainty](results.md) · [Revised report](../deliverables/report.pdf)

<a id="lab"></a>

## Hands-on lab: follow one prediction, one selection and one published result

The first two exercises run offline with Python 3.10 or later and the standard library. Start in the cloned repository. Each command below uses paths relative to its root.

```sh
git clone https://github.com/yjing86/s2l-tool-calling.git
cd s2l-tool-calling
python3 -m s2l_tool_calling demo --show-calls
```

### Grade an answer by following it through the parser

The demo compares two invented sets of predictions on the same four requests. X gets 2/4 right and Y gets 3/4. Two requests change from wrong to right and one changes from right to wrong. The paired gain is therefore (2 − 1) / 4 = 25 percentage points. This is the arithmetic behind the comparisons between trained models later in the study.

Now run the scorer on a separate five-record fixture. A JSONL file contains one complete JSON object per line. Here an input record includes an ID, tool definitions, a reference call and the model's decoded response. The scorer reads the response text exactly as supplied.

```sh
mkdir -p outputs
python3 -m s2l_tool_calling score --input examples/calls.jsonl --output outputs/verdicts.jsonl
python3 - <<'PY'
import json
from pathlib import Path

for line in Path("outputs/verdicts.jsonl").read_text().splitlines():
    row = json.loads(line)
    print(row["id"], row["reason"], row.get("argument_errors", []))
PY
```

The five verdicts are `correct`, `argument`, `function`, `count` and `parse`, one each. For `toy-wrong-value`, the model called `set_alarm` with 50 minutes. The reference specifies 15. The file records the error at `["minutes"]`. For `toy-matched`, the schema declares the order identifier a string, so the scorer preserves the leading zeros in `"0082"`. To see how the two verdicts arise, follow the input through `grade`, then read `parse_calls` and `differences`. [Five synthetic inputs](../examples/calls.jsonl) · [CLI scoring wrapper](../s2l_tool_calling/score.py) · [Parser and argument comparison](../scripts/evaluate_experiment.py)

### Read experimental evidence directly from the public files

```sh
python3 -m s2l_tool_calling results
```

The header says **2,000 held-out requests**. This command prints the initial three-seed test: the base model answered 944/2,000 correctly, and C exceeded B by 1.53 percentage points. To check how the finding changed in the reserved evaluation, run the following on the published aggregate. It needs no model weights or private predictions.

```sh
python3 - <<'PY'
import json
from pathlib import Path

summary = json.loads(Path("results/followup/round2-holdout.json").read_text())
results = summary["endpoints"]
net, answers = 0, 0
for seed in range(42, 47):
    b, c = results[f"s{seed}-B"], results[f"s{seed}-C"]
    assert b["requests"] == c["requests"] == 1500
    difference = c["correct"] - b["correct"]
    print(seed, b["correct"], c["correct"], difference)
    net += difference
    answers += b["requests"]
print(f"C minus B: {net:+d} correct, {100 * net / answers:+.2f} percentage points")
PY
```

For seed 42, B gets 806 right and C gets 828, a gain of 22 calls. Combining the five runs gives **six** additional correct calls and **+0.08 percentage points**. To interpret the denominator, imagine each of the 1,500 people asking the same question of five versions of the model. There are 7,500 scores for each method, with 1,500 distinct requests and five training seeds. [Published reserved-test results](../results/followup/round2-holdout.json)

### Run the selector on CPU

This exercise starts with twelve invented trajectories and chooses four training IDs. The five measurements for each ID are already in the fixture, so you can try clustering without training the proxy. The pinned selection environment uses Python 3.12. Set up the environment once and compare A and C on the same file.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements/selection.txt
.venv/bin/python -m s2l_tool_calling select --input examples/trajectories.jsonl --count 4 --clusters 3 --seed 42 --method A
.venv/bin/python -m s2l_tool_calling select --input examples/trajectories.jsonl --count 4 --clusters 3 --seed 42 --method C
```

With the pinned environment and input order, A returns `toy-01, toy-06, toy-08, toy-11`; C returns `toy-07, toy-09, toy-11, toy-12`. One example is shared. In a training pipeline, use these IDs to retrieve the original training records, then give each subset to a separate target-model run. Different IDs establish that the policies make different choices. Held-out accuracy measures whether those choices help. Change only `--seed` to explore the draw within clusters; `--cluster-seed` controls K-means initialization separately. [Synthetic trajectories and input conventions](../examples/README.md) · [Feature validation and selection](../s2l_tool_calling/select_trajectories.py)

### Trace the research pipeline in the source

Start with an artifact you understand and follow it back one step. For example, a wrong argument in a verdict came from a decoded response. That response came from a specific target adapter. The adapter was trained on specific IDs chosen from the pool. The table maps those steps to their actual implementation.

| Step and code | What to look for | Output passed downstream |
|---|---|---|
| Fetch and prepare. [Pinned downloader](../s2l_tool_calling/data/download_inputs.py) · [Preparation](../scripts/prepare_experiment.py) | The downloader verifies publisher files. In preparation, `example` builds a usable training record. `fingerprints` and `assign_groups` group similar requests before splitting. | The training pool, development and original test files, plus an audit of the source rows. |
| Train a proxy and measure signals. [SFT driver](../scripts/train_experiment.py) · [Field alignment](../scripts/verify_tool_call_loss.py) · [Trajectory scoring](../scripts/score_trajectories.py) | `encode` aligns character spans with supervised tokens. `batched_scores` scores reference tokens using the logits at the preceding position. Trace a candidate ID across checkpoints to get its loss history. | Scores and token counts for the same pool IDs at every checkpoint. |
| Make subsets and train targets. [Selector](../scripts/select_experiment.py) · [Training callback](../scripts/experiment_callback.py) · [Study runner](../scripts/run_course_experiment.py) | `select` reads checkpoint scores; `cluster_draw` allocates cluster quotas. The callback tracks input tokens. Inspect `steps.jsonl` to see the first optimizer update crossing the chosen cap. | Selected IDs and training rows, a target adapter for each run, and receipts identifying its data and checkpoint. |
| Generate freely and score. [Internal evaluator](../scripts/evaluate_experiment.py) · [BFCL evaluation](../scripts/run_round2_bfcl.py) | `prepare` encodes the test prompts, `generate` runs the target with vLLM, and `judge` compares each decoded answer to its reference. BFCL uses its own checker for the external tasks. | A per-request verdict keyed by ID and an accuracy for each endpoint. |
| Compare the same requests and seeds. [Round 2 statistics](../scripts/round2_holdout_stats.py) · [Round 3 regrading](../scripts/summarize_round3.py) · [Error categories](../scripts/summarize_reserve_errors.py) | Round 2 `summarize` derives paired contrasts. Round 3 regrades saved predictions. `classify` follows a full argument path, including array indices, to distinguish a dropped key from an additional key. | Published aggregates, intervals and counts for the report, including its error table. |

For a real training run, start with the GPU reproduction guide. Its order is download → split verification → a single-update smoke test → budget benchmark → freeze design → train and evaluate. The reported runs used a Linux NVIDIA A40 for training and separate environments for ms-swift training, vLLM inference and BFCL checking. A public clone includes synthetic fixtures, manifests and aggregate results. The source corpus and models come from the upstream publishers. Exact regrading of past runs requires their archived per-request predictions; a new training run produces its own. [GPU reproduction guide](reproduce.md) · [Environment and pinned versions](environment.md) · [Published reproduction fingerprints](../results/reproduction-target.json)

### Three checks on your understanding

1. **Correct only the duration of `toy-wrong-value` in a copy of the fixture, leaving every other input unchanged. What should the scorer print?** Two of five calls are now correct, so exact match rises from 20% to 40%. The incorrect-function, incorrect-count and parse failures each remain at one.
2. **A trajectory vector has ten coordinates. Does its target model receive ten different training losses?** C uses two averages at each of five checkpoints to *choose examples*. The target still performs ordinary supervised updates on complete reference answers for the chosen examples.
3. **A colleague reproduces +1.53 points from the CLI and another obtains +0.08 from the JSON. What should they compare first?** Record the test-set identity and seed list. The CLI example reports the original 2,000 requests and three seed pairs. The JSON exercise uses 1,500 reserved requests and five pairs. The weaker second finding changes how confidently one can recommend paying the proxy cost.
