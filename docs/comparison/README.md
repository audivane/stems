# How we compared the separators

[The Stems story](../story.md) · [R1 through R48](../development.md) · [Scores](scores.json) · [Timing runs](streams.json)

[Separate 50-song MUSDB18-HQ diagnostic](musdb50/README.md)

## Audio and scoring

For each of 18 stereo recordings, we scored the middle 12 seconds of a 24-second input. These recordings form part of our 75-mix development set. The other 57 mixes include teacher-generated references. We used this set to select checkpoints. The smaller comparison lets us focus on recorded sources.

We measured stereo signal-to-distortion ratio (SDR) in dB, without fitting a gain. For each stem we took the median over active excerpts, then averaged those medians. The reference had to be at least −60 dBFS and between −40 dB inclusive and −1 dB exclusive relative to the mixture. That left 9 drum, 10 bass, 8 vocal, 16 guitar, 15 piano and 6 Other excerpts. The four-stem version had 12 active examples of the combined Other stem.

- [StemGenRT 0.7.0](https://github.com/sweetspotsoundsystem/stemgen-rt/releases/tag/v0.7.0) estimates drums, bass and vocals independently. The remainder of the mix is Other. We used archived FP32 evaluations of the released specialists for quality.
- Audivane estimates six stems. Four-stem mode sums guitar, piano and Other before scoring. We used the Small checkpoint at step 18,250 and Medium and Quality at 25,000.
- [DeFormer](https://github.com/facebookresearch/DeFormer) estimates twelve families. We combined acoustic and electric guitars and assigned keys to Other, keeping piano separate. For the four-stem score, all families except drums, bass and vocals contribute to Other. Both offline models used four-second windows with 50% overlap. DeFormer-M was evaluated only on the 18 recordings.

![Mean of active stem medians for each model on the recorded subset](separation.svg)

The [anonymous score rows](recordings.csv) share an excerpt number across models. A blank cell means the reference was inactive or the output was unavailable. The fold column scores the summed waveform. Its score cannot be recovered by averaging the individual SDRs.

![Paired differences in four-stem SDR against StemGenRT with 95% intervals](uncertainty.svg)

The intervals come from 10,000 paired bootstrap draws with seed 48. We resampled whole excerpts with replacement, kept the same selection for each model and recomputed the medians before subtracting the scores. All 10,000 draws had every four-stem reference. Six draws lacked an eligible six-stem reference and were excluded from six-stem intervals. The intervals reflect variation in which recordings we sampled. For the full development set, we resampled the two groups separately.

## CPU speed and delay

![Four-output throughput and model alignment for four concurrent processes](timing.svg)

One AMD EPYC 7402P ran four processes, one per model, with one inference thread each. Each process used the same deterministic stereo noise at 44.1 kHz. We started the timed loops together after 128 warmup calls and measured 1,024 consecutive calls of 128 frames each. We repeated this three times. Each process finished its loop as quickly as it could, so contention varied during each run. Other server jobs held the cache reservations.

The graph shows audio duration divided by median elapsed time. StemGenRT used the released independent.onnx graph with ONNX Runtime 1.26.0 on CPU. Audivane used the 1.0.0 Python wheel with its native Rust engine. The timings include Python calls and passing recurrent state back to ONNX. They describe these implementations under load. A native plug-in host or a different CPU can change the result.

| Four outputs | Parameters | Dense MACs per hop | Median run speed | Median of run p95 times | Calls over 2.90 ms |
|---|---:|---:|---:|---:|---:|
| StemGenRT 0.7 | 7,866,572 | 13.25M | 0.59× | 5.56 ms | 3,072 / 3,072 |
| Small | 978,303 | 6.41M | 4.71× | 0.63 ms | 0 / 3,072 |
| Medium | 6,409,335 | 14.93M | 1.09× | 2.99 ms | 568 / 3,072 |
| Quality | 6,409,463 | 15.52M | 1.06× | 3.10 ms | 876 / 3,072 |

Dense multiply-accumulate counts omit FFTs, element-wise operations and memory transfers. Time over the 128-frame interval measures slow calls in an unpaced loop. Playback has worker queues and buffering. In a separate paced DSP test with 48 kHz input and 1,024-frame blocks, all three Audivane tiers completed 12 seconds without a missed deadline. At 256 frames all three missed some deadlines. One extra block of worker time cleared the misses in the follow-up run.

We measured model alignment by correlating the dry left channel with the sum of the four left outputs. The peak fell at 128 samples for StemGenRT, Small and Medium, and 1,024 for Quality. The [StemGenRT release notes](https://github.com/sweetspotsoundsystem/stemgen-rt/releases/tag/v0.7.0) count a further 128 samples for the host worker, giving 256 samples or 5.80 ms. Our graph excludes worker queues, device buffers and sample-rate conversion for every model.

## Offline timing

DeFormer-M took 829.14 seconds to process and score 432 seconds of input on an RTX 3090, about 0.52× real time. This archived run covered 18 clips, with three decoder fusion rows at a time. The four-second window describes context. It gives no direct measure of live output latency. The CPU chart excludes both DeFormer models because the GPU job used a different workload.

For everyday file processing, the Audivane wheel can batch hops. A separate six-output run with three concurrent jobs on the same CPU took 2.30, 5.04 and 5.37 seconds for ten seconds of synthetic input on Small, Medium and Quality respectively.

## Reproduction

Run [verify.py](verify.py) with NumPy to check the recorded medians, aggregates and paired intervals against [scores.json](scores.json). [charts.py](charts.py) rebuilds the SVG files with the Python standard library. [check_streams.py](check_streams.py) accepts the Audivane model directory and the StemGenRT 0.7.0 ONNX file. It requires NumPy, audivane-stems 1.0.0 and onnxruntime 1.26.0 and writes a fresh timing report to standard output.
