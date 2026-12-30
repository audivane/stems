# Building Audivane Stems 1.0

Load a solo piano piece into a six-stem mixer, press the guitar mute button, and nothing should happen. In one of our earliest six-stem prototypes, pressing that button erased 33 decibels of piano. A later model looked steady on average separation scores, yet playing an instrumental trio with no singer still pushed a vocal compressor into 4.7 dB of gain reduction.

It took 48 rounds of experiments to get from a vocal prototype to Audivane Stems 1.0. We set out to beat [StemGenRT 0.7](https://github.com/sweetspotsoundsystem/stemgen-rt/releases/tag/v0.7.0) on a small CPU model. [DeFormer](https://github.com/facebookresearch/DeFormer) helped us rethink how six instruments could share one network without claiming the same note.

At 44.1 kHz, each new slice of stereo audio is 128 samples long, or 2.90 milliseconds. Audivane's Small and Medium models add zero lookahead (2.90 ms of model delay), and Quality waits seven extra slices (23.22 ms total). In that window, a single CPU thread has to separate drums, bass, vocals, guitar, piano, and everything else cleanly enough that muting or compressing a channel does what a listener expects.

## Could we beat StemGenRT on a single CPU thread?

StemGenRT 0.7 runs three independent networks for drums, bass and vocals. Subtract those estimates from the delayed mix and what remains is Other. Together the specialists have 7.87 million parameters and use 13.25 million dense multiply-accumulates per hop. We wanted to separate guitar and piano as well, within that budget.

We trained new specialists on examples labeled by slower offline separators. Even after scaling vocal distillation to nearly 1,800 songs and adding explicit accompaniment negatives, our fresh four-stem specialists lost to released StemGenRT 0.7 on every single stem across our 49-clip MUSDB18 check (trailing by 1.4 dB on vocals and 0.4 to 0.6 dB on drums, bass, and Other).

Pushing that independent-specialist design from four stems to six exposed a problem. We froze drums, bass, and vocals and added two separate networks for guitar and piano. Neither new model knew what the other was taking. On solo piano recordings, both claimed the same notes. Because Other absorbed whatever remained, it flipped polarity to cancel the double-counted audio. At unity gain the mix sounded normal. Muting guitar broke the cancellation and erased 33 dB of solo piano. Running five specialists also doubled CPU load.

Replacing the two separate networks with a single second-stage softmax splitter fixed the duplicate claims. Because guitar, piano, and remainder shares had to sum to one at each time-frequency bin, and solo piano was fed as an explicit negative for guitar, muting guitar on that same solo piano track now changed the level by 0.35 dB. Still, bolting a second stage onto a frozen first stage hit a ceiling. The first stage had already smudged or discarded guitar and piano energy before the second stage ever heard it.

In round 9, we tested one last hybrid route before leaving frozen bases behind. We fine-tuned released StemGenRT 0.7 four-stem weights with solo negatives and paired them with a fresh 2.10-million-parameter guitar and piano trunk (`R9(b)`). That hybrid kept the same delay as its four-stem base, cut solo-piano guitar leakage to -31.1 dB, and served as our internal research yardstick for the next dozen rounds. Four more rounds of tuning could not move past it, and none of its weights carried over into Audivane Stems 1.0. From round 14 onward, we switched to single shared six-stem networks trained from random weights, and all three release models were trained completely from scratch in the final round.

## Moving to one shared six-stem network

Training all six stems inside one shared causal network cleared the frozen-base wall and immediately surfaced three problems that average scores hid.

The first was a volume-knob bug. We lowered an input mix by 24 dB, ran it through an early shared model, and raised the output back by 24 dB. Nothing musical changed, yet the loudest predicted instrument flipped in 33 of 107 test windows. A feature swap pinned down the cause. The network was reading absolute loudness channels as a shortcut to guess which instrument was playing. Replacing those channels with hop-local loudness normalization and adding consistency training at nominal, -12 dB, and -24 dB levels closed the shortcut.

The second was about stopping too early. Four shared-model runs in a row tripped an automatic near-copy check at 500 training steps because guitars were still leaking into piano and full mixes into vocals, so each run was scrapped. On the fifth run we let training continue to 10,000 steps. False instrument copies fell from 20 to almost zero, and full mixes stopped leaking into vocals altogether. We had been stopping healthy runs before they learned to separate all six outputs.

The third problem showed up in a six-fader mixer. On an instrumental trio, enough signal leaked into vocals to trigger 4.7 dB of compressor gain reduction. Across our test excerpts, moving the vocal fader changed 27 seconds of music with no singer.

We trained a model with up to eight seconds of memory. We also looked at the mixes we had given it. Of 4,410 clips, only two contained a full band trio without a vocalist. We added more instrumental mixes, quiet vocal entrances and stereo balance cues.

## What we borrowed from DeFormer

Even with a shared trunk and multi-second memory, our six-stem models still struggled to keep guitar, piano, and Other apart when they played at the same time. In a 50-mix source-removal check, pulling a guitar out of a mix produced the strongest response on the guitar output only 12 of 29 times. Piano responded more strongly in 15 of 29.

[DeFormer](https://arxiv.org/abs/2612.27220) gave us a way to think about that mistake. It encodes a mix once and gives each of twelve instrument families its own working space, called a slot. Before it produces audio, the slots can exchange information across time and frequency. A guitar estimate can take account of what the piano estimate already explains.

DeFormer can look both ways across four seconds of audio. For live playback we kept the exchange between instruments and changed how it works in time.

1. **Divide the spectrum.** For each new hop, we group 32 frequency bands into 16 pairs. Each pair gets one slot per stem, giving six instruments × 16 groups, or 96 slots.
2. **Compare across frequencies.** All 96 slots exchange information once. Then the six instruments within each group compete for the energy in that part of the spectrum.
3. **Remember the previous hops.** Each slot keeps fast and slow memories. Small and Medium use the current hop and the past. Quality waits another seven hops.
4. **Turn those decisions into sound.** The network predicts masks that adjust the level and phase of the mix for each stem. If a training track gives us only four sources, we score guitar, piano and Other together against the available backing track.

We measured what that exchange contributed by disabling it in the trained Quality model. Removing joint attention cost 0.59 dB on the 75-mix six-stem test. Removing both joint attention and the second comparison within each frequency group cost 0.87 dB. The extra training decoder we tried earlier had added 1.57 million parameters for just 0.004 dB. We dropped it.

## Bringing the two ideas together

By round 42, the scores had stalled. For round 43 we started fresh with a zero-lookahead model sized just under StemGenRT’s budget. It used 7.68 million parameters and 12.96 million dense multiply-accumulates per hop. Both models aligned to the input with 128 samples of delay.

Replacing Adam with Muon on backbone matrices delivered the largest single training jump of the project (+0.22 dB over Adam and +0.30 dB over Mano on identical draws). Extended to 15,000 updates, that reset model edged past StemGenRT 0.7 on our 50-song MUSDB18-HQ diagnostic (4.69 vs 4.63 dB, winning 33 of 50 songs), though it still trailed on drums and bass. Over the next three rounds, expanding training across real studio multitracks (MUSDB18, MoisesDB, Mixing Secrets, vetted MedleyDB tracks, and Slakh) in a three-stage curriculum that finishes on clean multitracks pushed development four-stem scores above 6.2 dB.

In round 48 we trained the 96-slot design from scratch with Muon and the staged multitrack schedule. By 10,000 updates it had passed our earlier 25,000-step baseline. At 25,000 updates the seven-hop version reached 6.62 dB on four stems and 4.24 dB on six. False positives on silent stems fell from 82 in round 43 to 28. We also trained two zero-lookahead versions, Medium and Small.

## Did Small beat StemGenRT?

On our 18 recorded mixes, **Small scored 5.71 dB to StemGenRT’s 5.26 dB** on four stems. We measured how much of the intended signal each output retained relative to its error, then averaged the median score for each stem. Higher is better.

![Small gained 2.224 dB on drums and lost 0.663 dB on vocals relative to StemGenRT.](comparison/baseline.svg)

Drums made most of the difference. For someone isolating a singer, StemGenRT was the better choice on these recordings. Resampling the 18 recordings put Small’s average advantage between −0.27 and +1.50 dB at 95% confidence. That leaves room for a tie or a reversal.

The result changed with the music. On 14 MUSDB18 validation songs, Small led 5.02 to 4.79 dB. On 23 MoisesDB songs, StemGenRT led 6.32 to 5.99 dB, helped by stronger drums and bass. Those two tests used Small at step 18,000, 250 updates before the release checkpoint.

We also ran the release models on [50 MUSDB18-HQ excerpts](comparison/musdb50/README.md). Small and StemGenRT were effectively tied at 4.65 and 4.63 dB. Medium reached 4.85 dB at the same model delay. Quality reached 5.11 dB with seven extra hops of lookahead. Earlier experiments used these songs, so the comparison tells us how the designs changed on familiar material.

## How far ahead was DeFormer?

![Four- and six-stem scores on the same recordings. DeFormer-M leads with 14.049 and 12.113 dB.](comparison/separation.svg)

With the same 18 recordings, guitar showed one of the biggest gaps. DeFormer-M scored 8.01 dB and Quality scored 0.47 dB. Across all six stems, DeFormer-S led Quality by 7.95 dB and DeFormer-M by 8.32 dB. The offline models have 46 million and 152.5 million parameters respectively, and can use audio on both sides of each note.

## How fast did they run?

![Small processed 4.71 times real time in this test, with the same 2.90 ms alignment as StemGenRT and Medium.](comparison/timing.svg)

Speed and delay answer different questions. Small processed a second of audio in about 0.21 seconds on our server. Its output still lines up 128 samples behind the input, exactly like StemGenRT and Medium. Quality uses another 896 samples to hear what happens next.

We ran four streams together on an AMD EPYC 7402P, one CPU thread per model. Python called ONNX Runtime for StemGenRT and the Rust engine for Audivane. The difference includes those runtimes and the cost of passing state between calls. Medium and Quality averaged just above real time, but individual calls sometimes took longer than the next block of audio. Small had the most headroom.

[See the measurements, playback checks and scoring method](comparison/README.md) or [read the engineering history](development.md).

## Choosing a tier

**Small** uses 5.65 MB of weights. It is the first model I’d try for live effects, especially on a laptop or alongside other processing.

**Medium** uses 27.38 MB and keeps Small’s 2.90 ms model delay. On the recorded mixes it gave the best six-stem result of the three, 3.92 dB. Try it when you have CPU headroom and need to hear edits immediately.

**Quality** uses 27.38 MB and adds 20.32 ms of lookahead. It scored highest across our 75 development mixes, including 57 library examples with some teacher-generated labels. It also led on four stems on the recorded subset. Pick it for playback or file processing, where the offline renderer compensates for the delay.
