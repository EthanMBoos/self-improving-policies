# Introduction to the project

Robot policies learned by imitation are limited by their demonstrations: a policy can only be as good as the
recordings it was trained on, and collecting more recordings by hand is slow and expensive. A natural way around
this is to let the robot generate its own training data. The robot attempts each task many times, the successful
attempts are kept, and the policy is fine-tuned on them. If this works, the loop can be repeated, and the policy
improves without further human effort. However, the loop needs something to decide which attempts succeeded, and in
the real world there is no built-in success signal. The candidate judge is a vision-language model (VLM), which
watches a video of the attempt along with the task description and scores whether the task was done. We refer to
this model as the grader.

A grader can make two kinds of mistakes. It can pass a failure (a false positive), in which case the robot trains
on an example of the wrong behavior, or it can reject a success (a false negative), in which case the robot loses a
good example. Graders are usually evaluated by accuracy, which counts both mistakes equally. Our hypothesis is that
for self-improvement the two are not equal: training on failures actively teaches the wrong behavior, while losing
some successes only makes the dataset smaller. If this is true, the quantity that decides whether the loop works is
the share of failures in the data the grader keeps, which is one minus the grader's precision, and not its accuracy.

To test this we need to know the true outcome of every attempt, which is why the experiments are run in simulation.
We use pi0.5, a large pretrained vision-language-action policy, controlling a simulated arm in LIBERO, a benchmark
of household tasks such as "put the black bowl on the plate" or "close the top drawer of the cabinet". LIBERO checks
success exactly, so we can measure each grader's mistakes and also construct training sets with any mix of mistakes
we choose. All heavy computation runs as batch jobs on Georgia Tech's PACE GPU cluster; the exact commands are in
[`exp/README.md`](../exp/README.md).

## How the experiments work

The experiments follow the self-improvement loop one step at a time, with the simulator's ground truth available at
every step.

**Rollouts.** We run pi0.5 on 19 LIBERO tasks from many starting positions and record every attempt: the camera
video, the robot state, and whether the attempt succeeded. This gives a pool of attempts with known outcomes. We
collect two pools, one for measuring graders and one, the training pool of 570 attempts (297 successes), whose
attempts are fed back into fine-tuning.

**Grading.** We score every attempt with Robometer, a 4B-parameter VLM reward model, and pass every attempt whose
score is above a threshold. Since the true outcomes are known, we can count the grader's false positives and false
negatives directly. The grader passes many failures, almost all of them near-misses, such as opening the wrong
drawer or leaving a bowl on the rim of the plate. At its chosen threshold it passes 35% of failures, so that 30% of
the attempts it keeps are failures.

**Training sets.** From the training pool we build datasets that differ in exactly one controlled way. The Clean
set contains only true successes and is the best case. The FP sets add 10%, 30% or 50% of the failures to Clean and
contain only false positives. The FN sets remove 10%, 30% or 50% of the successes from Clean and contain only false
negatives. The Grader set is whatever the real grader passes. Finally, the Matched set contains random mistakes at
exactly the grader's rates on each task, which tells us whether the grader's mistakes are worse than random ones.

**Fine-tuning.** For each set we fine-tune pi0.5 with LoRA, a method that trains a small number of added weights
instead of the full model, for 2000 steps. Each run takes about 50 minutes on one H200 GPU and produces a new
policy.

**Evaluation.** We run every fine-tuned policy on the same 19 tasks from 15 starting positions it never trained on,
285 attempts per policy, and compare its success rate to the Clean policy attempt by attempt, with bootstrap
confidence intervals. Single training runs vary by about four points, so the main comparisons are repeated with a
second training seed and averaged.

## What we found

Fine-tuning on true successes raises success from 51.6% to 58.2%. Mixing a third of the failures into the same data
erases most of that gain, while removing a third of the successes barely changes it. The real grader does about as
much damage as random mistakes made at the same rates.

| Policy | Success |
|---|---|
| No fine-tuning | 51.6% |
| Clean | 58.2% |
| FP 30 (failures added) | 51.9% |
| FN 30 (successes removed) | 57.2% |
| Real grader | 53.5% |
| Matched random mistakes | 52.8% |

These results support the hypothesis: what decides whether self-improvement helps is the share of failures in the
kept data, and a grader should be judged by its precision on the policy's own attempts rather than by its accuracy.

This raises the natural follow-up question of whether the loop can be made to work with a grader that is strict
rather than accurate, keeping less data but cleaner data. We tried cheap ways to obtain such data: keeping only the
top-scoring quarter of attempts instead of applying a threshold, and training a linear probe on frozen image features
from a few hundred labelled attempts. These lower the share of failures in the kept set from 30% to as little as 6%,
and the best of them, a probe trained on 450 labels, recovers nearly all of the gain with half of the data. However,
strict selection revealed a second problem. It tends to drop entire tasks, and the fine-tuned policy then performs
worse on exactly those tasks, so that two selections with few failures did no better than the general grader. Keeping
every task covered avoids this loss but lets more failures back in. No selection beat training on the true successes,
and the conclusion is that a grader useful for self-improvement must have high precision without dropping whole
tasks. For a repeated loop, this suggests collecting more attempts on hard tasks until enough of them pass a strict
grader, rather than lowering the bar to cover them.

## Where things are

The run order and commands for every step are in [`exp/README.md`](../exp/README.md), the original experiment plan
is in [`EXPERIMENTS.md`](EXPERIMENTS.md), and the paper draft is in [`paper/`](../paper/). All data, including
rollouts, grader scores and checkpoints, stays on PACE under `~/scratch/ethan-exp`.
