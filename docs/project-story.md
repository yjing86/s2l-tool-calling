# Which tool calls should we train on?

When the subset shrank to 400 examples, field-aware selection averaged 52.92% exact-call accuracy against 53.41% for uniform sampling (−0.49 percentage points, Holm-adjusted p = 0.564). At the larger matched token budget, full-pool sampling averaged 56.20% against 55.19% for the fixed random subset (+1.01 points, adjusted p = 0.094). Both comparisons reused the same 1,500 requests. Uniform sampling remains a low-cost default when a fixed subset is required.

The four speaking blocks finish at 9:40, leaving 20 seconds for transitions or an overrun. Each block corresponds to the slides in the [submission deck](../deliverables/presentation.pptx).

## Slide 1. Which tool calls should we train on?

**Yu Jing · 0:00–0:20**

Suppose we can afford to fine-tune on only a quarter of our training requests. Is it worth training a small model to choose that quarter? We tested the idea on tool calling, where a single incorrect argument can invalidate an otherwise well-formed answer.

## Slide 2. One wrong value invalidates a tool call

**Yu Jing · 0:20–0:55**

The user wants a reminder at three in the afternoon. The model picked the right tool and wrote valid syntax. Look at the highlighted time: 03:00 means three in the morning. The scorer correctly gives zero credit. In a token average, that mistake contributes alongside easy punctuation and field names. We hypothesized that keeping separate signals for the tool name and its argument values would select examples that help the target model avoid these mistakes.

## Slide 3. Related work and the gap we target

**Yu Jing · 0:55–1:30**

The course method S2L tracks each example’s loss while a small proxy learns. It clusters those learning curves and samples across clusters. CRAIG and LESS use gradients to score or represent examples. The comparison we care about keeps S2L’s clustering fixed and changes the input to it. Chasing Random (NAACL 2025) and compute-constrained selection (ICLR 2025) motivated a simple baseline: if a selector consumes extra compute, it should show a reproducible gain over a uniform random draw. [S2L paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/97fe251c25b6f99a2a23b330a75b11d4-Abstract-Conference.html)

## Slide 4. Four ways to choose training examples

**Yu Jing · 1:30–2:30**

One 0.8B proxy trained on the 4,000-request pool. At steps zero, ten, thirty, eighty and 250, we ran each reference answer through the proxy and scored its tokens. Method B uses the mean loss across the entire answer at each checkpoint. C separates the name and value tokens, giving ten coordinates. B-prime pools those same tokens to isolate the masking decision. We standardize, cluster and take equal quotas. All target models train on the complete answer. By step ten most function names already have near-zero loss. Our question was whether the remaining value signal would transfer. Congqi will explain how we tested that.

## Slide 5. Experimental setup

**Congqi Bai · 2:30–3:25**

We used single-call Turnstile requests and grouped near-duplicates before splitting. The first test contained 2,000 requests. The separate reserve contained 1,500 requests and stayed closed until the models and primary comparisons were fixed. Each comparison pairs the same selection and training seeds and uses the same test requests. Target input-token caps were matched within each budget: about three million at the 25% setting and 1.20 million at 10%. For exact-call accuracy we require one call, the right function and a complete match on the argument object. We also checked generalization with the official BFCL Live scorer. [Training and evaluation protocol](reproduce.md)

## Slide 6. The early advantage did not replicate

**Congqi Bai · 3:25–4:10**

The chart gives C minus B separately for each seed. On the original test, three paired runs showed a 1.53-point gain. Adding two seeds reduced it to 0.90. On the previously unopened requests, C gained six correct calls across 7,500 predictions. That is 0.08 percentage points. The paired-seed 95% interval spans −1.80 to +1.96 points, so modest gains and losses remain plausible. The larger initial advantage did not replicate. [Round 2 results](results.md)

## Slide 7. Seven subset policies span less than one point

**Congqi Bai · 4:10–4:50**

The base model scored 47.27 percent. A random subset brought that to 55.19 percent. The seven policies drawing 1,000 examples spanned less than eight tenths of one point in their mean scores. Their small observed spread alone cannot establish equivalence across runs. The far-right full-pool bar was measured in the later follow-up on these same requests. Yuxuan will explain why retraining matters for interpreting these differences.

## Slide 8. Why did three seeds look convincing?

**Yuxuan Du · 4:50–5:40**

The original request bootstrap kept the three trained model pairs fixed. It asked whether their advantage was likely to survive sampling a different set of questions. The seed interval asks a second question: how much would the difference move if we selected and trained again? On the original test, the request interval excluded zero even though the seed interval crossed it. Using our observed seed variation and the stated planning assumptions, about sixteen paired seeds would be needed to detect a one-point improvement. The estimate is uncertain because only five pairs informed it.

## Slide 9. Masking, length and difficulty

**Yuxuan Du · 5:40–6:30**

B selected longer argument values than random draws in the first round. We used two controls: a random sampler matching B’s length profile, and samplers that targeted average lengths of twelve or twenty-four value tokens. The long-minus-short difference was minus 0.15 points. Difficulty matching gave minus 0.32 points versus random with an interval from minus 1.72 to plus 1.08. All five intervals here cross zero. These controls found selection biases in the training examples, but did not establish that those biases caused an accuracy change.

## Slide 10. Smaller budget and the full pool

**Yuxuan Du · 6:30–7:25**

The first follow-up compared C with random selection using 400 examples and a shared 1.20-million-token cap. C averaged 52.92 percent versus 53.41 percent for random. For the second comparison, we let the model sample from all 4,000 requests at the same three-million-token cap as the 1,000-example random subset. Full pool improved the mean by 1.01 points. Four seed pairs favored it and one tied. Its adjusted p-value was 0.094, and these requests had already been examined. It is a lead for a fresh test. Chenyun will describe which mistakes remained. [Round 3 results](round3-plan.md)

## Slide 11. What the proxy and the errors tell us

**Chenyun Mo · 7:25–8:35**

We compared the original predictions on identical reserve requests for A, B, C and full-pool training. The counts are requests exhibiting a given kind of error. A request can have several categories; the same 1,500 requests recur across seeds. In five runs, C had 289 predictions with missing argument keys and B had 183. For extra keys the counts were 234 and 312. In other words, C averaged 21.2 more missing-key cases and 15.6 fewer extra-key cases per seed. In total, C still got just six additional calls correct. This descriptive trade-off suggests where to inspect the outputs, and it gives a different picture from a claim that one selector fixes arguments. The name signal also saturated early and the proxy-difficulty control gave a wide interval. [Reserved-set error counts](../results/followup/reserve-error-types.json)

## Slide 12. Takeaways and plan before Dec 11

**Chenyun Mo · 8:35–9:40**

For this single-call dataset and model pair, we found no reliable accuracy advantage of a trajectory selector over uniform sampling. Computing the shared proxy statistics took about 41 minutes. A random draw avoids that cost. A team free to sample from its entire pool should include that baseline as well. Before December eleven we plan to hide the policy labels and audit a sample of nested-key omissions against the request and tool schema. Where the schema specifies it, we will distinguish required and optional keys. We will use the TA discussion to prioritize the follow-up and document any changes in the report. The longer-term test is whether the full-pool result persists on fresh requests with another model family. Thank you.

## Rehearsal and individual defense

The rubric assigns 15 points to idea and motivation, 10 to related work, 20 to methodology, 20 to experiments and interpretation, 15 to critical thinking and future directions, 5 to communication and 15 to Q&A. The rubric permits negative results and assigns grades individually. Reserve the last 20 seconds for handoffs or an overrun. Each member should be able to explain both comparisons, the training loss, the paired uncertainty, their own contribution and one limitation without a teammate answering first. If asked about early opening, explain that the date was amended publicly after inspecting the old test and external results and before seeing reserved outcomes. [Opening record](round2-opening-amendment.md)

## Backup questions

- **What got better?** On 1,500 reserved requests, the untuned model got 47.27% of complete calls right. After training on 1,000 examples, the field-selected subset reached 54.65% and a random subset reached 55.19%. To isolate the effect of separating fields, compare it with whole-answer S2L. In a post-hoc check the field method picked the right tool more often at all five seeds. Across 7,500 outputs it gained 37 correct tool choices, alongside 31 more cases with a correct tool and incorrect arguments. That left six additional complete calls. [Scoring rules and all three settings](results.md#choosing-the-tool-and-filling-its-arguments)

- **Did C actually fix argument mistakes?** In cases where B and C already agreed on the correct tool and call count, C gained 42, 19 and 23 correct calls across the three seeds. Those cases account for 84 of the 92 net gains, and the same 2,000 requests recur across seeds. Incorrect values fell on every seed while missing argument keys became more common. This is a descriptive breakdown of paired errors. [Field error analysis](results.md#from-proxy-loss-to-downstream-errors)
- **Could we just train on everything?** At seed 42, the full-pool run reached 56.30% at matched target tokens, versus 55.90% for A. With roughly four times the tokens and two full passes it reached 59.45%. That comparison changes both exposure and training budget. [Full-pool checkpoints](../results/full-pool-reference.json)
- **Did you equalize total GPU time?** We equalized target input tokens and separately measured selection overhead. The shared proxy took 40.56 minutes to train and score once. A target subset fit took about 16 minutes, before evaluation. Across all five stages, the recorded GPU-dependent subprocess time was 19.08 A40-hours, including loading and I/O. The experiment leaves open how much accuracy random sampling could buy if it reinvested every saved proxy minute. [Compute accounting](../results/compute-time.json)
- **Why report a seed interval with only three seeds?** It makes sensitivity to training and selection randomness visible. On the separate 400-request development set, keeping the selection seed at 42 and changing only the training seed moved C−B from +4.25 to −3.25 pp. The crossed design tested two values of each seed and does not estimate population variance components. [Crossed-seed check](../results/crossed-seeds.json)
- **What does the external check cover?** The five-seed BFCL Live panel contains 256 single-candidate and 300 multiple-candidate single-turn requests. The official AST checker evaluates generated calls against references. An earlier three-seed check on 200 Non-Live requests gave a C−B difference of −1.33 pp averaged across categories. These panels use different requests. Neither measures downstream success after executing a tool. [Live results](results.md#external-evaluation-on-bfcl-live) · [Earlier Non-Live results](../results/bfcl-single-turn.json)
