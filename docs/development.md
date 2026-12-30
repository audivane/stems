# From R1 to R48: Building Audivane Stems 1.0

Offline stem separators have a structural advantage: they can read seconds of audio on both sides of a note before deciding which instrument owns it. Meta's DeFormer, for example, processes fixed 4-second stereo windows with 50% overlap. Audivane Stems 1.0 targets live playback on a single CPU thread at 44.1 kHz stereo with a 128-sample hop (2.90 ms). Small and Medium add zero lookahead (2.90 ms model delay); Quality adds seven hops of lookahead (23.22 ms model delay).

Two external reference points anchored the 48 rounds of experiments behind Audivane Stems 1.0:

1. [**StemGenRT 0.7**](https://github.com/sweetspotsoundsystem/stemgen-rt/releases/tag/v0.7.0) was the small streaming baseline to beat. It separates four stems at 44.1 kHz stereo on a 128-sample hop (128 samples of model alignment, 256 samples including the plug-in worker) using three independent causal specialist networks for drums (3.03M params), bass (2.11M params), and vocals (2.72M params), with Other defined as the exact residual (`mix - drums - bass - vocals`). Combined, it totals **7,866,572 parameters** and **13,252,672 dense MACs/hop**.
2. [**DeFormer**](https://arxiv.org/abs/2612.27220) was the architectural inspiration for moving from isolated specialists and two-stage splitters to a single six-stem separator: encode the stereo mix once, expand into per-instrument slot streams, let all stem and frequency slots compete through joint attention, and supervise ambiguous stem groups as sums.

Rounds R1 through R8 trained fresh networks inside StemGenRT's three-specialist layout (with no released weights), and round R9 temporarily fine-tuned released StemGenRT 0.7 weights as an internal hybrid benchmark (`R9(b)`). Starting in R14, we broke away from both the independent-specialist layout and R9's fine-tuned base to train single shared six-stem networks from random weights. All three Audivane Stems 1.0 release tiers (`Small`/`R48BZS`, `Medium`/`R48BZ`, and `Quality`/`R48B`) were trained completely from scratch in R48, with zero weights inherited from StemGenRT 0.7 or R9.

## Starting from StemGenRT's Layout, and Why Six Stems Break It (R1 to R8)

In R1 through R3, we adopted StemGenRT 0.7's causal specialist geometry directly: `BandSeparator` for vocals (96/192 local/global widths, 20 bands, 2,720,484 params) and `SpecialistSeparator` for drums (96/192, 20 bands, 256-channel waveform basis, 3,032,036 params) and bass (80/160, 17 bands, 4,096-point feature FFT, 2,114,052 params). No released StemGenRT weights entered training; released StemGenRT 0.7 served strictly as the benchmark.

- **R1 (vocal distillation pilot):** On 100 songs, pure distillation from offline SCNet Large starting from random weights matched a supervised vocal-mixture warm start within 0.031 dB median paired SDR across 49 held-out MUSDB18 clips (3.87 vs 3.92 dB, with offline SCNet Large at 10.79 dB). Released StemGenRT 0.7 beat the distilled student on 48 of 49 clips (+1.43 dB median paired advantage; 5.48 dB median vocal SDR).
- **R2 (scale and accompaniment negatives):** Expanding vocal distillation to 1,798 songs and adding explicit backing-only negatives cut vocal leakage on backing tracks by 8.95 dB paired median (from -21.90 to -33.04 dB, improving 47 of 49 clips). Even so, median vocal SDR still trailed released StemGenRT 0.7 (3.68 vs 5.48 dB, mean 4.12 vs 5.52 dB).
- **R3 (first four-stem streaming baseline):** Blending two offline teachers (BS-RoFormer SW and SCNet Large) trained fresh drums, bass, and vocals specialists plus residual Other. Across the 49 MUSDB18 clips, R3 still trailed released StemGenRT 0.7 on every stem: drums 4.41 vs 4.96 dB mean (R3 won 12/49), bass 3.20 vs 3.62 dB (9/49), vocals 4.10 vs 5.52 dB (4/49), and residual Other 1.36 vs 1.97 dB (11/49).

### The Duplicate-Claims Failure (R4 to R5)

Extending that residual specialist layout from four stems to six in R4 broke down immediately. We froze the three R3 specialists and trained two independent 2.72M-parameter specialists on the full mix for guitar and piano, leaving Other as the residual.

On mixed songs, outputs landed 15 to 16 dB below target levels. On solo piano recordings, neither specialist knew what the other was claiming: on 4 of 5 solo piano test clips, predicted guitar came out within 1 dB of the full mix. On the worst clip, predicted guitar correlated 0.99975 with the input, piano correlated 0.99950, and residual Other flipped polarity at -0.99852 to cancel the double-counted signal. Muting the guitar fader erased 33.01 dB of solo piano. Running five specialists also doubled laptop CPU load from 0.98 to 1.99 core-seconds per second of audio.

R5 replaced the two independent models with one causal Stage-2 softmax partition network over frozen R3 Other, enforcing weights summing to 1 across guitar, piano, and remainder, trained with cross-negatives (solo piano fed as a guitar negative). Across the five solo piano controls, median level loss when muting guitar dropped from 25.72 dB in R4 to 1.08 dB in R5 (and from 33.01 to 0.35 dB on the worst clip). Shared energy between predicted guitar and piano fell from -0.01 to -18.04 dB relative to the mix.

### The Two-Stage Ceiling (R6 to R8)

R5 added 43.5 ms of latency (symmetric 2,048-point STFT, 512-sample hop) and left guitar and mixed piano 8 to 9 dB quiet. Three rounds tested whether Stage 2 could be fixed while keeping R3 frozen:

- **R6 (studio multitrack fine-tuning and oracle bound):** Adding recording-disjoint real studio remixes shifted held-out real clips by -0.01 dB (0.90 vs 0.91 dB mean guitar/piano SDR). An oracle mask diagnostic pinned down the ceiling: under the same partition rule, an oracle mask over frozen R3 Other topped out at 4.85 dB, compared with 8.13 dB on the true sum of isolated guitar, piano, and Other. Stage 1 was discarding or distorting energy before Stage 2 ever saw it.
- **R7 (asymmetric windows):** Switching Stage 2 to a 2,048-sample analysis window, 256-sample hop, and 512-sample synthesis window cut added delay fivefold (43.5 to 8.7 ms) and graph CPU by 32%, matching R5 on piano with a slight dip on prominent guitar (0.68 vs 0.80 dB).
- **R8 (full-mix context):** Feeding the full mix alongside R3 Other moved Other-only partitioning by 0.2 dB or less (within clip noise). Re-splitting vocals and Other together lost 0.22 dB on vocals and pushed solo-piano guitar leakage past the -20 dB guardrail (-18.8 dB).

A second stage could not repair what a frozen first stage had already damaged.

## The R9 Hybrid Benchmark and Breaking Away to Fresh Six-Stem Networks (R9 to R18)

Before abandoning frozen four-stem bases altogether, R9 built one hybrid research benchmark (`R9(b)`). First, we fine-tuned released StemGenRT 0.7 drums, bass, and vocals weights on alternating R3 teacher batches and real multitracks (studio remixes plus 100 MUSDB18-HQ training songs) along with solo guitar, piano, and Other negatives, which cleared full-amplitude copy bugs present in the untouched weights. Second, we attached a freshly initialized 2.10M-parameter shared guitar and piano trunk on the same 128-sample hop (+2.87M MACs/hop over the 13.25M base), using bounded complex masks and previous-hop recurrent context from drums, bass, and vocals. R9 reported 5.80 ms including hop collection (256 samples), and solo-piano guitar leakage fell to -31.1 dB (vs -15.9 dB in R5).

`R9(b)` served strictly as an internal yardstick through R29 and was never carried into release weights. Four consecutive rounds showed that patching a frozen base had no room left:

- **R10:** Seven short fine-tuning screens from `R9(b)` (recorded multitracks, pair-sum supervision, lagged residual context, and 8-hop lookahead) all missed the +0.15 dB bar; the best arm moved +0.002 dB while the rest went negative.
- **R11:** A 2x2 cold-start grid on the frozen base varying width (64 vs 96) and future context (causal vs a reversed second GRU seeing 1 to 3 s ahead) ran 6,500 updates. Width 96 scored -0.077 dB below width 64 in causal mode, reversing layer 2 added only +0.050 to +0.051 dB, and 25,997 of 26,000 updates (99.99%) hit the gradient norm clip.
- **R12:** A soft 20 dB active SDR ceiling halved median pre-clip gradient norm (17.83 to 7.57), yet 92.7% of updates still clipped, solo piano retention dropped 4.95 dB, and guitar leakage on isolated piano rose 6.02 dB.
- **R13:** Auditing the frozen base showed drums, bass, and vocals absorbed median waveform coefficients of 0.179 for guitar and 0.144 for piano on recorded band mixes. Unfreezing all three specialists together with the pair (9.97M params) nudged spill from 0.1604 to 0.1454 before tripping the six-output near-copy guard at step 250.

In R14 we left both StemGenRT's three-specialist layout and `R9(b)`'s weights behind, starting fresh native six-stem networks from random initialization inside a single causal backbone.

### The Volume-Knob Bug and the Patience Lesson (R14 to R18)

The first fresh native six-stem model (`NativeSix`, 108.6k params) ran straight into two diagnostic traps:

- **Copy-guard stops and unbounded solo error (R14 to R16):** R14 and R15 both tripped the copy guard at step 500 with 24 new near-copies (20 isolated guitars routed into piano, 3 full mixes into vocals). Diagnosis found an unbounded solo log-error shortcut rewarding dumping both instruments into one stem. Capping active solo SDR at 20 dB in R16 cut late pre-clip gradient norms from 76.73 to 22.99 and reduced wrong piano-mute damage on solo guitars from 14.34 to 5.24 dB, yet 19 near-copies remained at step 500.
- **The volume-knob bug (R17 to R18):** Level sweeps revealed that turning an input mix down 24 dB and restoring gain afterward flipped the strongest predicted stem in 33 of 107 test windows. Swapping only the two shared absolute log-level input channels reproduced 28 of those 33 flips (11 of 11 in trio windows). R18 replaced absolute log levels with hop-local causal RMS-normalized log band magnitudes and added gain-consistency training at nominal, -12 dB, and -24 dB, tightening vocal-mute response on a trio excerpt from 10.26 / 8.59 / 2.12 dB to 9.87 / 9.63 / 9.31 dB.
- **Letting runs finish sorting stems (R18):** R18 still tripped the copy guard at step 500. Resuming it to 10,000 steps with copy guards set to advisory dropped new near-copies from 20 to a four-validation mean of 0.50, cleared full-mix-into-vocals flags from step 3,000 onward, lowered weak-vocal mute loss from 5.52 to 1.43 dB, and raised solo guitar mute wins from 6 to 23.25 of 26. Early 500-step stops had been scrapping healthy trajectories. Still, at 108.6k parameters the model plateaued nearly 1 dB behind `R9(b)` on recorded stems (-0.972 dB).

## Mixer tests, longer memory and DeFormer’s instrument slots (R19 to R33)

R19 rebalanced batches across all six stems (recovering bass -6 dB fader response from -1.11 to -2.22 dB, matching `R9(b)` at -2.24 dB) and tested a differentiable psychoacoustic masking loss that cut absent-stem error on 17 of 18 eligible excerpts. Across all edits, 17 of 21 excerpts improved. R20 jumped from 108.6k to a band-specific 4.64M-parameter backbone (`R20M`, width 96), gaining +0.313 dB on continuous recorded SDR at 3,000 updates (doubling to 8.19M added only 0.019 dB). R21 verified BF16 parity with FP32 within 0.006 dB and ran `R21GL` to 12,000 updates, narrowing the gap to `R9(b)` to roughly -0.20 dB.

### What SDR Tables Missed (R22 to R25)

Running candidate models through an actual six-fader mixer in R22 exposed a failure hidden by active-stem medians: on an instrumental trio with no singer, `R21B` leaked enough non-vocal energy into the vocal strip to push its compressor into 4.74 dB of gain reduction, and vocal fader moves disturbed 27.0 seconds of singer-free audio across tested band excerpts (vs 2.5 seconds for `R9(b)`).

R23 tried bolting a stem-presence module and multi-second causal history (0.46 s, 2.04 s, and 7.99 s averages) onto the trained 12,000-step `R21GL` checkpoint. Zeroing the presence readout at inference changed output audio by -77.63 dB relative to the mix; attached late, the network ignored it. R24 trained the same 8-second history from scratch on an expanded 6,849-clip set: absent-vocal errors fell from 15.75 s to 9.75 s at step 6,000, vocal +3 dB boost response rose from +1.445 to +1.530 dB, and zeroing history at inference now moved guitar by -14.93 dB and vocals by -22.20 dB.

R25 audited why vocal bleed persisted: out of 4,410 training rows, only two were complete vocal-free band trios, while 61% of silent-vocal windows came from isolated solos. Adding realistic vocal-free mixes, quiet vocal-entry remixes (`R25D`), and stereo-balance cues (`R25S`) closed the gap to near-parity with `R9(b)` on recorded tiles by step 15,000 (-0.015 dB) while beating it by +0.46 dB on library clips.

### Causal Dilated Trunk and Adapting DeFormer's De-Mix Slots (R26 to R33)

Rounds R26 through R33 rebuilt the trunk, scaled the labeled corpus, and brought DeFormer's slot-separation paradigm into streaming audio:

- **Multi-scale memory and loss collapse (R26 to R28):** R26 introduced onset-sensitive fast (25 ms, 250 ms) and slow (0.5 s, 2 s, 8 s) averages; a 200-step pilot with simple mix-floored log waveform error collapsed bass, guitar, and piano to -33 to -36 dB. R27 fixed the collapse with mix-floored linear squared error plus an active projection-gain term. R28 replaced per-hop loops with a closed-form 16-hop block scan and vectorized attention, cutting CUDA kernel launches 7.3x (~691k to ~95k per step) with FP32 parity within 1.4e-7.
- **Causal dilated trunk (R29):** An eight-block causal dilated trunk (dilations 1, 3, 9, 27 repeated twice) with periodic cross-band mixing and windowed causal attention (`R29` Base, 5.68M params, zero lookahead) became the first fresh native model to beat `R9(b)` on recorded tiles after SDR-only fine-tuning (`R29B`), hitting 3.398 dB six-stem and 5.376 dB peak four-stem dev SDR.
- **42,905-crop teacher corpus and artist-overlap caveat (R30 to R31):** R30 unified our offline teacher recipe (BS-RoFormer SW, SCNet XL IHF, and MVSep Mega 53-stem piano confidence weighting) across 16,025 12-second crops. R31 added 26,880 crops across 2,704 training songs (42,905 crops total, ~143 hours). Moving 906 library songs into training under a song-level holdout introduced artist overlap on 47 artists with the 57-mix library validation split, so library scores from R31 onward read optimistic relative to artist-disjoint splits; isolated studio recordings (`recorded` subset) remained outside that library.
- **Borrowing DeFormer's slot-based De-Mix idea (R30-model, R32, R33):** Meta's DeFormer encodes a spectrogram once, expands the bottleneck into K per-stem slot streams (`DeMixBottleneck`), and separates them with stacked axial joint attention (`AxialJointBlock`) before decoding. Starting with the R30 CPU prototype (configurable post-trunk lookahead, per-group 6x6 cross-stem attention, and a DeFormer-style training-only subset/additivity latent decoder) and moving into R32, we adapted that pattern to hop-by-hop streaming. R32 projected the causal trunk's 32 bands into **16 two-band frequency groups by 6 stems** (preserving band order), attached a bias-free causal GRU per `(stem, group)` slot to replace offline temporal attention, and ran two axial De-Mix passes (cross-stem attention per group, then cross-frequency attention per stem, plus a SiLU feed-forward block) outputting bounded complex mask corrections. R33 split slot memory into strict-past fast (`z = 0.25`) and slow (`z = 0.97`) GRUs and added a real-dominant Stage 2, lifting recorded six-stem SDR from 2.465 dB (`R32M`) to 2.869 dB (`R33M` Stage 1) and 2.929 dB (`R33M` Stage 2; 5.268 dev four-stem, 3.248 dev six-stem).

## Pruning to 96-Slot Joint Attention and External Benchmarking (R34 to R42)

By R34, the decoder had accumulated global memory, history retrieval, cross-branch exchange, multi-pass refinement gates, and the DeFormer-inspired subset decoder. R34 built an inference component knockout harness to measure each piece directly. On the 75-mix dev panel, disabling local memory (-0.301 dB), stem attention (-0.402 dB), or frequency attention (-0.321 dB) hurt sharply; disabling global memory actually *improved* six-stem SDR by +0.083 dB, while retrieval (+0.004 dB) and exchange (+0.006 dB) did almost nothing.

R35 cut global memory, retrieval, and exchange into a single frequency-first pass (`R35B`), raising throughput to 0.46 updates/s and hitting 3.211 dB six-stem SDR. Yet a 50-mix source-removal intervention audit exposed severe cross-stem confusion: removing a reference guitar triggered the strongest response in the guitar output only 12 of 29 times, while piano responded more strongly in 15 of 29.

### R36: Single-Hop 96-Slot Joint Attention and External Reality Check

R36 answered that confusion with the decoder structure that powers Audivane Stems 1.0: **single-hop joint attention over all 96 `(stem, group)` slots** (6 stems by 16 frequency groups, matching the cross-stem, cross-frequency interaction of DeFormer's slot-frequency attention within a single 2.90 ms hop), followed by a dedicated same-group `2x12` cross-stem competition block (carrying strict-past `memory_qkv`), QK RMS normalization, and per-stem affine modulation. Just as importantly, R36 **deleted the DeFormer-style training-only subset/additivity decoder**: matched adaptation probes showed it added only +0.004 dB six-stem while costing 1,574,656 training parameters (nearly 20% of `R35B`'s trainable weights).

`R36M` climbed to 5.292 dB four-stem (step 14,250) and 3.406 dB six-stem (step 13,500) on the 75-mix panel, and margin routing cut piano absence false positives from 11 to 6 of 26.

To check where streaming six-stem separation actually stood against external references, we ran a matched benchmark on the exact 75-mix panel against both **StemGenRT 0.7** (archived tiled FP32 evaluation) and **DeFormer-S** (46.0M params, 4-second windows with 50% overlap, acoustic and electric guitar summed, keys grouped into Other or alternately into piano):

- **Versus StemGenRT 0.7:** `R36M` at step 13,500 led overall by **+1.486 dB** (95% CI [+0.850, +2.193]; 5.240 vs 3.754 dB), driven by the 57 library mixes (+1.774 dB, 5.199 vs 3.425 dB). **On the 18 isolated recorded mixes, however, `R36M` still lost to StemGenRT 0.7:** 4.984 dB at step 13,500 and 5.050 dB at step 15,000 vs **5.260 dB** for StemGenRT 0.7 (-0.276 and -0.210 dB). Recorded drums were stronger (7.871 vs 5.647 dB), yet `R36M` lost badly on recorded vocals (4.060 / 4.204 vs 6.108 dB) and recorded bass (1.716 / 1.601 vs 2.455 dB).
- **Versus DeFormer-S (offline 4 s):** `R36M` trailed by **-8.459 dB** four-stem and **-6.939 dB** six-stem across all 75 mixes (13.699 / 10.345 dB for DeFormer-S; 9.854 six-stem with keys in piano), and by **-8.596 / -8.825 dB** on the 18 recorded mixes (13.580 / 11.736 dB). DeFormer-S also tripped only **9** silent-stem absence events across the 75 mixes (outputs > -20 dB when reference < -40 dB), compared with **23** for `R36M@13500` and **25** for `R36M@15000`.
- **Assignment diagnosis:** Source-removal audits on `R36M` showed piano still won 13 of 28 guitar removals and 10 of 30 Other removals when piano was present. Reading the DeFormer paper alongside those failures pointed to three training levers rather than more layers: competitor-aware pair selection, supervising partial/ambiguous labels strictly as sums, and balancing active vs absent objectives.

### Refining the Joint Block and Hitting the Old-Recipe Ceiling (R37 to R42)

- **R37 (cutting block VRAM in half):** Dropping R36's joint pair-bias tables and per-stem scale/shift cut attention block runtime from 101.63 to 62.94 ms and peak block memory from 6.58 to 3.03 GiB. Private stem adapters did not beat `R36M`, so R38 returned to a shared feed-forward block.
- **R38 (guitar residual gain surprise & EMA bug):** Knockouts on `R38M` showed its added causal slot convolution slightly hurt separation (-0.017 dB), while sweeping only guitar's feed-forward residual scale at inference jumped guitar SDR from 0.266 to 0.647 dB (quiet guitar -0.224 to +0.192 dB) and reduced false positives. A matched 250-step optimizer screen also exposed a math bug: standard unnormalized EMA (`decay = 0.995`) was still weighting random initialization at 28.6% at step 250.
- **R39 (bias-corrected EMA & learned gains):** Dropped the causal slot convolution, switched Stage 1 to bias-corrected EMA (`0.005 / (1 - 0.995^k)`) with BF16 (0.79 updates/s, recorded four-stem 5.094 dB), and added bounded learned feed-forward gains (`2 * sigmoid(logit)`).
- **R40 (quiet guitar sampling):** Keeping `R39M`'s exact separator while adding native quiet-guitar sampling (6 to 15 dB below piano) and competitor preservation lifted matched five-checkpoint averages by +0.129 dB four-stem (5.162 vs 5.033 dB) and +0.105 dB six-stem (3.258 vs 3.153 dB), raising quiet recorded guitar from -0.636 to -0.283 dB.
- **R41 to R42 (plateau, plus two constants kept):** Per-hop contextual feed-forward gains (`R41M`) and pairwise contrast loss (`R42M`) regressed against `R40M` (`R41M` -0.053 dB six-stem; `R42M` down to 4.983 four-stem / 3.140 six-stem). Even so, a 45-intervention ablation on `R41M` left two durable constants: guitar's learned gain stayed nearly flat around **0.836** (needing only a scalar), and fixing Other's feed-forward gain at **0.50** improved all 6 active recorded Other clips (+0.255 to +0.296 dB).

Follow-up four-stem fine-tunes (`Bench4`) on R29, R33, and R40 pushed past 5.5 dB dev four-stem (and comparing 7-hop `R33B4` against zero-lookahead `R33B4Z` measured a ~0.335 dB lookahead margin, 5.564 vs 5.229 dB), yet generalization remained fragile: on a seven-song diagnostic previously used in R6, `R29B4S-v3` scored **3.504 dB** against StemGenRT 0.7's **5.098 dB**. Incremental routing tweaks on the old teacher-heavy recipe had hit a wall.

## Resetting Inside StemGenRT 0.7's Budget: Muon and Real Multitracks (R43 to R47)

R43 stepped back from six-stem routing and ran a clean zero-lookahead reset built on the R29 causal band trunk at **128-sample (2.90 ms)** synthesis delay, matching the graph alignment of StemGenRT 0.7. Before training, we measured StemGenRT 0.7's exact combined three-specialist budget (`7,866,572` parameters and `13,252,672` dense MACs/hop) and sized `R43M` just inside it (`7,681,717` parameters, `12,962,920` dense MACs/hop). Training started from scratch on equal-weight four-stem active stereo SDR using real MUSDB18 training songs alongside recorded pairs and teacher clips.

One controlled test in R43 produced the largest training jump of the project. On identical seed-26 draws over 10,000 updates, **Muon** on backbone matrices beat both Adam (**5.720 vs 5.498 dB** dev four-stem; 5.774 vs 5.498 dB recorded) and Mano (5.423 dB). Extended to 15,000 updates, `R43M-Muon` peaked at step 14,500:

- **75-mix dev:** 5.845 dB four-stem (5.853 dB recorded), beating StemGenRT 0.7 by +2.091 dB overall (95% CI [+1.503, +2.698], 55/59 wins) and +0.592 dB recorded ([-0.425, +1.980], 10/14 wins).
- **MUSDB50 diagnostic (50 MUSDB18-HQ test songs, center 12 s):** `R43M-Muon` edged past StemGenRT 0.7 overall at **4.694 vs 4.632 dB** (+0.062 dB, 95% CI [-0.103, +0.589], 33/50 song wins, median paired diff +0.265 dB). Per stem, it won vocals (6.429 vs 6.160 dB) and Other (3.704 vs 3.263 dB), **while still trailing StemGenRT 0.7 on drums (4.873 vs 5.284 dB) and bass (3.772 vs 3.823 dB)**.

The next four rounds rebuilt six-stem separation and multitrack coverage on that foundation:

- **R44 (detached hierarchical splitter):** Predicted four primary outputs (drums, bass, vocals, aggregate) and fed detached features into a separate guitar/piano splitter (`Other = aggregate - guitar - piano`) with independent gradient clipping. Absence false positives fell from 82 to 58, recorded six-stem rose +0.395 dB to 3.292 dB, and dev four-stem reached 5.895 dB.
- **R45 (pruning & multi-dataset expansion):** Removed unused pooled context and short drum FFT, widened onset-dependent local EMAs, and expanded training (`R45M+`) across MUSDB18, MoisesDB, Mixing Secrets multitrack remixes, Slakh, and vetted MedleyDB tracks (68 clean multistem songs selected from 196), introducing the multi-panel Balanced v1 benchmark. Pairing that corpus with recorded omission pairs and a pruned 88-hidden gated splitter lifted Balanced v1 four-stem from **5.299 to 5.843 dB** (Mixing Secrets raw four-stem jumped from 3.687 to 5.803 dB).
- **R46 (three-stage 40,000-step curriculum):** Trained `R46M` from scratch holding learning rate at 0.001 through step 24,000 across all seven sources, then shifting progressively to pure studio multitracks (ending at 9 MUSDB18, 3 MoisesDB, 1 Mixing Secrets, and 2 recorded omission pairs per 15-window batch) during cosine decay. At step 25,000, `R46M` reached **6.240 dB** dev four-stem (peak 6.359 at 23,500, 47 FP); a 250-step frozen-backbone splitter polish lifted recorded six-stem from 3.197 to 3.387 dB and quiet recorded guitar from -5.508 to -3.579 dB. On the reused MUSDB50 diagnostic, `R46M` tied StemGenRT 0.7 overall (4.633 vs 4.632 dB, 37/50 wins), still trailing on drums (5.025 vs 5.284 dB) and bass (3.752 vs 3.823 dB).
- **R46/R47 drum and bass audit against StemGenRT 0.7:** On 90 extra MoisesDB excerpts, `R46M` lost to StemGenRT 0.7 on drums by **-0.559 dB median (2/23 songs)**, with the largest error excess below 100 Hz (+0.847 dB drums on 21/23 songs, +0.459 dB bass on 17/21 songs). Adding a sub-100 Hz FFT loss to the frozen `R46M-polish` drum and bass branches in R47 moved MoisesDB drums by -0.002 dB, confirming post-hoc branch tuning could not fix trunk-level kick/bass separation. In the same round, testing a 987k-parameter Small preset (`R47S`) against a 500k Tiny preset (`R47T`) showed +0.418 dB Balanced v1 four-stem (5.341 vs 4.923 dB) and +0.270 dB six-stem (3.293 vs 3.023 dB), setting ~1M parameters as the practical lightweight tier.

## R48: Joint Attention Meets Muon and the Multitrack Curriculum

By R48, two lines of work had each proved themselves separately and had never been trained together:

1. From R36 to R42: the DeFormer-inspired **96-slot joint attention + same-group cross-stem + fast/slow slot-GRU decoder** with bounded feed-forward gains (scalar guitar initialized at 0.836, Other fixed at 0.50).
2. From R43 to R47: **Muon optimization**, **bias-corrected EMA**, and the **R46 three-stage multitrack curriculum** (where partial four-stem datasets supervise only the folded `guitar + piano + other` sum and full six-stem datasets supervise individual stems plus an absence silence penalty).

R48 ran a controlled five-arm screen from scratch on identical seed-26 draws (40,000-step R46 curriculum, Muon on backbone matrices, Adam elsewhere, FP32 with TF32 matmuls, and all legacy R36-R42 auxiliary routing and evidence heads removed):

- `R48D`: R46M gated-splitter control (0-hop lookahead, 128 samples / 2.90 ms).
- `R48C`: R45 trunk + joint-attention residual (0-hop lookahead, 128 samples / 2.90 ms).
- `R48A`: R40 joint attention and fast/slow slot GRUs (7-hop lookahead, 1,024 samples / 23.22 ms).
- `R48B`: R42 contextual gains with scalar guitar and fixed 0.50 Other (7-hop lookahead, 1,024 samples / 23.22 ms).
- `R48Z`: R40 joint attention with zero lookahead (128 samples / 2.90 ms).

| Arm | Lookahead / Delay | 3,000 steps (4 / 6-stem) | 10,000 steps (4 / 6-stem) | 25,000 steps (4 / 6-stem) |
|---|---|---:|---:|---:|
| `R48D` (R46M control) | 0 hops / 2.90 ms | 5.439 / 3.419 | stopped at 3k | - |
| `R48C` (hybrid residual) | 0 hops / 2.90 ms | 5.228 / 3.299 | stopped at 3k | - |
| `R48A` (R40 joint attn) | 7 hops / 23.22 ms | 5.526 / 3.448 | 6.335 / 3.994 | 6.670 / 4.185 |
| `R48B` (R42 gains + attn) | 7 hops / 23.22 ms | 5.638 / 3.500 | 6.358 / 4.009 | 6.624 / 4.242 |
| `R48Z` (R40 zero lookahead) | 0 hops / 2.90 ms | 5.256 / 3.299 | 5.853 / 3.668 | 6.223 / 3.918 |
| `R48BZ` (`R48B` zero lookahead) | 0 hops / 2.90 ms | 5.352 / 3.304 | 5.911 / 3.752 | 6.294 / 3.972 |
| `R48BZS` (Small causal) | 0 hops / 2.90 ms | 5.042 / 3.170 | 5.507 / 3.571 | 5.733 / 3.652 (exported peak: 5.769 / 3.781 at 18,250) |

By step 10,000, `R48A` (6.335 / 3.994 dB) and `R48B` (6.358 / 4.009 dB) had already passed `R46M` at 25,000 steps (6.240 / 3.715 dB). At step 25,000, `R48B` reached **6.624 dB four-stem** and **4.242 dB six-stem**, dropping absence false positives to 28 (vs 47 in `R46M` and 82 in `R43M-Muon`).

`R48BZ` trained `R48B`'s exact R42 gain layout from scratch with zero lookahead, omitting only the two 64-element lookahead tensors (128 parameters total). At step 25,000, `R48BZ` reached **6.294 dB four-stem** and **3.972 dB six-stem** (3.922 dB recorded six-stem), beating `R48Z` by +0.071 four-stem and +0.054 six-stem at the same 2.90 ms delay.

`R48BZS` scaled `R48BZ` down to **978,303 parameters** and **6.41M dense MACs/hop** (40-channel trunk with 4-band shared projections, 24-wide stem tokens, 3x12 joint and 2x12 cross-stem heads, 8/40-channel fast/slow GRUs). Peaking on six-stem separation at step 18,250, `R48BZS` reached **5.769 dB four-stem** and **3.781 dB six-stem** (3.479 dB recorded six-stem), beating `R47S` by +1.112 dB on recorded six-stem while using fewer than half the MACs/hop of StemGenRT 0.7 or Medium.

### Rejected Late Polish Ideas and Component Knockouts

Three late candidates were tested against fixed guardrails and kept out of the release:

1. **A 322-parameter 250 ms confidence head on frozen `R47S`:** Raised quiet recorded guitar SDR by +1.94 dB only by cutting active target projection from 0.466 to 0.413, added absent Other leaks (0/35 to 4/35), and failed to reduce joint omission failures. Rejected.
2. **Post-hoc static gain calibration on `R48BZ` and `R48BZS`:** Jointly tuning 28 frozen scalar multipliers over 128 draws drifted downward on the 75-mix dev panel (Medium six-stem 3.972 to 3.961 dB; Small 3.781 to 3.759 dB). Rejected; unmodified EMA checkpoints were exported.
3. **Playback-matched 48-to-44.1 kHz resampling:** Verified bit-for-bit against Audivane DSP's production downsampler across all 44,112 stereo test frames and 147 starting phases (+0.00011 vs -0.82582 dB at 20 kHz; -61.19 dB difference power across 40 raw Mixing Secrets windows), then kept outside the R48 runs so architecture comparisons stayed unconfounded.

We disabled each component of the trained `R48B` model separately at step 25,000. On the 75-mix six-stem panel, disabling control paths cost 3.822 dB, direct masks 3.079 dB, QK normalization 0.889 dB, the slow GRU 0.717 dB, joint attention 0.589 dB, stem attention 0.582 dB, soft ownership 0.567 dB, mask offsets 0.443 dB, and the feed-forward block 0.432 dB. Forcing Other's gain back from 0.50 to 1.00 cost 0.140 dB, and removing contextual feed-forward shifts cost 0.095 dB. Only the fast GRU showed a small standalone drop (0.036 dB).

![Removing joint attention reduced the Quality model’s six-stem score by 0.589 dB. Disabling the two attention passes together cost 0.872 dB.](comparison/attention.svg)

The two passes partly compensate for one another. Removing both cost 0.872 dB, less than the sum of their individual losses. These tests hold the weights fixed. Retraining a smaller architecture could give a different result.

## How the three designs differ

| Design axis | StemGenRT 0.7 | DeFormer-S / DeFormer-M | Audivane Stems 1.0 (`Small` / `Medium` / `Quality`) |
|---|---|---|---|
| **Operating mode & delay** | Causal streaming; 128-sample hop, 128-sample graph alignment, 256 samples (5.80 ms) including the worker | Offline non-causal; fixed 4.0 s segments (176,400 samples), 1,024-sample hop, 50% overlap-add | Streaming; 128-sample hop; 128 samples (2.90 ms) on Small & Medium; 1,024 samples (23.22 ms, 7-hop lookahead) on Quality |
| **Output stems** | 4 (`drums`, `bass`, `vocals`, residual `other`) | 12 instrument families (`drums`, `bass`, `vocals`, `piano`, `ac_guitar`, `e_guitar`, `wind`, `pitched_perc`, `keys`, `sitar`, `sfx`, `strings`) | 6 (`drums`, `bass`, `vocals`, `guitar`, `piano`, `other`) or 4 (post-synthesis fold of `guitar + piano + other`) |
| **Network topology** | 3 independent specialist networks sharing no weights or state | 1 shared band-split encoder -> `DeMixBottleneck` (12 slots) -> shared band-split decoder folded over slots | 1 shared 8-block causal dilated band trunk -> 96-slot joint decoder (`6 stems x 16 groups`) -> mask synthesis |
| **Cross-stem / cross-band interaction** | None between specialists; per-specialist banded + global GRUs | 6 (S) or 12 (M) `AxialJointBlock` layers with bidirectional `K x T` slot-time attention + `K x Fr` slot-frequency attention + MLP | 1 single-hop `JointAttention` over 96 `(stem, group)` slots + 1 same-group 6-stem `StemAttention` (with `memory_qkv`) + shared FFN with bounded stem gains |
| **Temporal context** | 2 recurrent GRU layers per specialist (plus 4,096-pt trailing FFT on bass, 256-ch waveform branch on drums) | Bidirectional RoPE attention over the full 4.0 s segment in bottleneck and `JointFusionLayer` decoder skips | Dual 2,048/4,096-pt FFTs, 8 causal dilated blocks (dilations 1, 3, 9, 27 x2), local multi-second causal memory, plus strict-past fast (`z=0.25`) and slow (`z=0.97`) per-slot GRUs |
| **Synthesis head** | Per-specialist spectral mask (plus waveform branch on drums); exact physical residual Other | Per-slot U-Net upsampling with temporal skip-fusion and `PerSlotReadout` direct complex spectrogram synthesis | Per-band control offsets, direct complex corrections, and 7-way soft `Ownership` modulating bounded complex ratio masks over 128 spectral regions |
| **Scale & compute** | 7.87M params; 13.25M dense MACs/hop | 46.01M params (184 MB, S) / 152.48M params (610 MB, M); GPU batch inference | 0.98M params / 6.41M MACs/hop (Small); 6.41M params / 14.93M MACs/hop (Medium); 6.41M params / 15.52M MACs/hop (Quality) |

The useful part of [DeFormer’s design](https://github.com/facebookresearch/DeFormer) for us was letting instruments exchange information before synthesis. R48 does that once per hop. Recurrent memory carries evidence between hops. Small uses 48% of the dense operations of the three StemGenRT specialists, while Medium uses about 13% more.

## CPU throughput and alignment

![The four-output CPU test measured throughput separately from the input-to-output sample offset.](comparison/timing.svg)

In three synchronized runs of 1,024 calls each, Small finished every call within the 128-frame interval. Medium exceeded it on 568 calls, Quality on 876, and StemGenRT on 3,072. The test used one Python process and one inference thread per model, the Audivane Rust wheel and the StemGenRT ONNX graph. These counts describe unpaced calls under concurrent load. The [test report](comparison/README.md) also covers actual worker deadlines with buffering.

Cross-correlation of each summed output with the input confirmed **128 samples** for StemGenRT, Small and Medium and **1,024 samples** for Quality. The [StemGenRT plug-in figure of 5.805 ms](https://github.com/sweetspotsoundsystem/stemgen-rt/releases/tag/v0.7.0) includes a second 128-sample block for the worker. Device latency and host buffering are separate from the model delays shown here.

An archived DeFormer-M run on an RTX 3090 processed and scored 432 seconds in 829 seconds. That 0.52× result includes scoring and uses a different workload. Four seconds is the model’s input context.

## Matched separation scores

Every table below uses the same scale-sensitive stereo SDR definition (mean of per-stem active medians in dB; reference in `[-40, -1)` dB relative to mix and at least `-60` dB absolute; four-stem folds `guitar + piano + other` for Audivane and DeFormer, and uses residual Other for StemGenRT 0.7).

### 1. Matched 75-Mix Development Panel (57 Library + 18 Recorded)

All 75 clip IDs match the archived StemGenRT 0.7 and DeFormer-S evaluations. Library mixes include teacher-derived references and post-R31 artist overlap; the 18 recorded mixes have isolated studio references but were consulted during model selection. Absence counts record outputs louder than -20 dB when the reference is below -40 dB relative to the mix (6-stem sum; fold is zero for all models).

| Model | Latency / context | All 75 (4 / 6-stem) | Recorded 18 (4 / 6-stem) | Library 57 (4 / 6-stem) | Absence events (75 mixes) |
|---|---|---:|---:|---:|---:|
| **StemGenRT 0.7** (4-stem) | 2.90 ms (model) | 3.754 / n/a | 5.260 / n/a | 3.425 / n/a | n/a |
| **Small** (`R48BZS` @ 18,250) | 2.90 ms (0 lookahead) | 5.769 / 3.781 | 5.708 / 3.479 | 5.753 / 3.714 | 34 |
| **Medium** (`R48BZ` @ 25,000) | 2.90 ms (0 lookahead) | 6.294 / 3.972 | 6.198 / 3.922 | 6.208 / 3.811 | 28 |
| **Quality** (`R48B` @ 25,000) | 23.22 ms (7-hop lookahead) | 6.624 / 4.242 | 6.290 / 3.788 | 6.490 / 4.050 | 28 |
| **DeFormer-S** (offline) | 4.0 s (50% overlap) | 13.699 / 10.345* | 13.580 / 11.736 | 13.745 / 10.155* | 9 |

*\*DeFormer-S sums acoustic and electric guitar and keeps keys in Other; moving keys into piano changes DeFormer-S six-stem to 9.854 dB on All 75 (17 absence events) and 9.209 dB on Library 57, while Recorded 18 stays at 11.737 dB.*

![Score comparison on the 18 recordings with DeFormer-S and M included as offline references.](comparison/separation.svg)

### 2. Per-Stem Breakdown on the 18 Isolated Recorded Mixes (dB)

Active counts: 9 drums, 10 bass, 8 vocals, 16 guitar, 15 piano, 6 Other, 12 fold.

| Model | Four | Six | Drums | Bass | Vocals | Guitar | Piano | Other | Fold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **StemGenRT 0.7** | 5.260 | n/a | 5.647 | 2.455 | 6.108 | n/a | n/a | n/a | 6.831 |
| **Small** (`R48BZS`) | 5.708 | 3.479 | 7.871 | 2.541 | 5.445 | 0.572 | 3.584 | 0.864 | 6.977 |
| **Medium** (`R48BZ`) | 6.198 | 3.922 | 8.492 | 2.621 | 5.869 | 0.638 | 4.851 | 1.059 | 7.811 |
| **Quality** (`R48B`) | 6.290 | 3.788 | 8.576 | 2.554 | 6.167 | 0.471 | 4.195 | 0.765 | 7.861 |
| **DeFormer-S** (offline 4 s) | 13.580 | 11.736 | 14.619 | 10.857 | 14.700 | 7.456 | 12.930 | 9.854 | 14.144 |
| **DeFormer-M** (offline 4 s) | 14.049 | 12.113 | 15.647 | 11.296 | 15.453 | 8.008 | 13.694 | 8.577 | 13.799 |

![Change in each four-stem median from StemGenRT to Small.](comparison/baseline.svg)

![Paired 95% intervals for Small, Medium and Quality relative to StemGenRT.](comparison/uncertainty.svg)

Across the 18 recordings, the paired 95% interval for Small’s four-stem lead runs from −0.274 to +1.496 dB. The intervals for Medium and Quality stay above zero. These intervals resample recordings, keeping the same excerpts for each model. [Recorded score rows](comparison/recordings.csv) and [verification script](comparison/verify.py) reproduce the estimates.

### 3. Matched 4-Stem Comparison on MUSDB18 (14 Songs) and MoisesDB (23 Songs) Validation Panels

Both panels use identical song sets, 2-second scoring spans, pre-roll, and activity counts (MUSDB18 val: 14 drums, 14 bass, 11 vocals, 13 fold; MoisesDB val: 23 drums, 21 bass, 17 vocals, 23 fold). Because release-panel validation runs every 1,000 steps, Small is shown at step 18,000 (250 updates before its exported step 18,250 checkpoint).

| Model | MUSDB18 val (14): Four (D / B / V / Fold) | MoisesDB val (23): Four (D / B / V / Fold) |
|---|---|---|
| **StemGenRT 0.7** | **4.793** (5.874 / 4.957 / 4.989 / 3.354) | **6.320** (7.779 / 6.962 / 7.029 / 3.509) |
| **Small** (`R48BZS` @ 18,000) | **5.016** (5.910 / 4.886 / 5.574 / 3.694) | **5.990** (7.210 / 6.200 / 7.068 / 3.481) |
| **Medium** (`R48BZ` @ 25,000) | **5.446** (5.993 / 5.564 / 6.029 / 4.199) | **6.166** (7.304 / 6.402 / 7.216 / 3.741) |
| **Quality** (`R48B` @ 25,000) | **5.742** (6.461 / 5.843 / 6.373 / 4.289) | **6.504** (7.788 / 6.518 / 7.657 / 4.055) |

### Where the models still struggle

- **Recorded 18 vocals vs StemGenRT 0.7:** Both zero-lookahead models lose to StemGenRT 0.7 on the 8 active recorded vocal tracks: Small trails by **-0.663 dB** (5.445 vs 6.108 dB) and Medium trails by **-0.239 dB** (5.869 vs 6.108 dB). Only Quality edges ahead (+0.059 dB, 6.167 dB).
- **MoisesDB drums and bass vs StemGenRT 0.7:** On the 23 MoisesDB validation songs, **StemGenRT 0.7 (6.320 dB) beats both Small (5.990 dB) and Medium (6.166 dB)** overall, driven by drums (7.779 vs 7.210 and 7.304 dB) and bass (6.962 vs 6.200 and 6.402 dB). Quality reaches 6.504 dB overall and matches drums (7.788 dB), yet **still trails StemGenRT 0.7 on MoisesDB bass by -0.444 dB** (6.518 vs 6.962 dB). Small also trails StemGenRT 0.7 slightly on MUSDB18 val bass (4.886 vs 4.957 dB).
- **Recorded six-stem inversion between Medium and Quality:** On the 18 recorded mixes, 7-hop lookahead helps Quality on four stems (6.290 vs 6.198 dB), yet Medium beats Quality on six stems (**3.922 vs 3.788 dB**) across those 16 guitar, 15 piano, and 6 Other tracks.
- **The offline ceiling vs DeFormer:** On the 18 recorded mixes, Quality trails DeFormer-S by **-7.948 dB** six-stem (paired 95% CI [-9.508, -6.898]) and DeFormer-M by **-8.324 dB** ([-10.343, -7.047]). On the 75-mix panel, our streaming models still trigger 28 to 34 absence false positives vs 9 for DeFormer-S, concentrated in guitar (9 to 12 events) and bass (7 to 11 events).
### 4. MUSDB18-HQ diagnostic on the three release checkpoints

We scored the center 12 seconds of a 24-second excerpt from each of the 50 test songs. The four-stem score averages the median SDRs for drums, bass, vocals and Other. Earlier teacher selection used excerpts from 49 songs and separate experiments trained directly on test songs. This comparison measures progress on familiar material. It cannot establish generalization.

| Model | Four-stem SDR | Difference from StemGenRT | Paired 95% interval | Songs ahead |
|---|---:|---:|---:|---:|
| StemGenRT 0.7 | 4.632 dB | Reference | | |
| Small | 4.652 dB | +0.020 dB | −0.238 to +0.495 | 32/50 |
| Medium | 4.849 dB | +0.217 dB | +0.064 to +0.757 | 38/50 |
| Quality | 5.109 dB | +0.477 dB | +0.336 to +1.065 | 47/50 |
| DeFormer-S | 9.684 dB | Offline reference | | |

Small gained on vocals and Other but lost ground on drums and bass. Medium still trailed on bass. Only Quality led StemGenRT on all four medians. Offline DeFormer-S scored higher than Quality on every song. [Scoring method, individual scores and paired comparisons](comparison/musdb50/README.md)

## Three Release Tiers and Tradeoffs

All three Audivane Stems 1.0 tiers process 44.1 kHz stereo audio in 128-sample hops (2.90 ms) in 32-bit float. Four-stem mode sums `guitar`, `piano`, and `other` after synthesis.

| Tier | Architecture | Parameters | Weights size | Lookahead | Streaming latency (44.1 kHz) | Dense MACs / hop | Dev 4-stem / 6-stem (dB) | Recorded 4-stem / 6-stem (dB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Small** | `R48BZS` | 978,303 | 5.65 MB | 0 hops | 128 samples (2.90 ms) | 6.41M | 5.769 / 3.781 | 5.708 / 3.479 |
| **Medium** | `R48BZ` | 6,409,335 | 27.38 MB | 0 hops | 128 samples (2.90 ms) | 14.93M | 6.294 / 3.972 | 6.198 / 3.922 |
| **Quality** | `R48B` | 6,409,463 | 27.38 MB | 7 hops | 1,024 samples (23.22 ms) | 15.52M | 6.624 / 4.242 | 6.290 / 3.788 |

### Per-Stem Development Medians (75-Mix Panel, dB)

| Tier | Drums | Bass | Vocals | Guitar | Piano | Other | 4-Stem Fold |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Small** (`R48BZS`) | 5.912 | 4.544 | 7.896 | 1.104 | 2.361 | 0.868 | 4.725 |
| **Medium** (`R48BZ`) | 6.324 | 4.983 | 8.378 | 1.134 | 2.319 | 0.692 | 5.491 |
| **Quality** (`R48B`) | 6.864 | 5.224 | 8.944 | 1.327 | 2.292 | 0.802 | 5.464 |

### Reading the Axes

- **Width at zero lookahead (Small to Medium):** Moving from `Small` (40-channel trunk with 4-band shared projections, 24-wide stem tokens, 8/40-channel GRUs) to `Medium` (64-channel per-band trunk, 48-wide stem tokens, 24/64-channel GRUs) holds delay at **2.90 ms** while increasing dense compute from 6.41M to 14.93M MACs/hop. That extra width buys **+0.525 dB four-stem** and **+0.191 dB six-stem** across the 75-mix panel (+0.490 four-stem / +0.443 six-stem on the 18 recorded mixes; +0.430 dB on MUSDB18 val; +0.176 dB on MoisesDB val).
- **Adding 7 hops of lookahead (Medium to Quality):** `Quality` adds **128 parameters** (two 64-element lookahead tensors) and **589,824 dense MACs/hop** (+3.95% compute, because lookahead requires a second slot projection after future features arrive instead of reusing the memory projection). Waiting 20.32 ms longer buys **+0.330 dB four-stem** and **+0.270 dB six-stem** on the 75-mix panel (led by vocals +0.566 dB and drums +0.540 dB), +0.296 dB on MUSDB18 val, and +0.338 dB on MoisesDB val (closing the drum gap with StemGenRT 0.7).

### Choosing a Tier

- **Small (`R48BZS`, 2.90 ms, 6.41M MACs/hop, 5.65 MB):** Best when CPU headroom is tight or when running alongside heavy real-time effects at minimum delay.
- **Medium (`R48BZ`, 2.90 ms, 14.93M MACs/hop, 27.38 MB):** Best for live monitoring and instant fader response when a single core can carry the full-width causal model.
- **Quality (`R48B`, 23.22 ms, 15.52M MACs/hop, 27.38 MB):** Best for highest overall separation during playback when 23.22 ms of model delay feels comfortable, or for offline file separation where model delay is compensated automatically.
