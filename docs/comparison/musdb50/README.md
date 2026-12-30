# MUSDB18-HQ four-stem diagnostic

We scored the center 12 seconds of all 50 songs in the MUSDB18-HQ test split. Each value is stereo signal-to-distortion ratio (SDR) in dB. Higher is better. The overall score gives equal weight to each stem by averaging the four stem medians.

| Model | Model delay | Overall | Drums | Bass | Vocals | Other |
|---|---:|---:|---:|---:|---:|---:|
| Small | 2.90 ms | 4.652 | 5.066 | 3.700 | 6.405 | 3.440 |
| Medium | 2.90 ms | 4.849 | 5.353 | 3.663 | 6.444 | 3.938 |
| Quality | 23.22 ms | 5.109 | 5.681 | 3.984 | 6.754 | 4.018 |
| StemGenRT 0.7.0 | 2.90 ms | 4.632 | 5.284 | 3.823 | 6.160 | 3.263 |
| DeFormer-S | Offline | 9.684 | 10.859 | 8.303 | 12.202 | 7.370 |

**Scope.** Earlier teacher selection used excerpts from 49 of these songs, and separate experiments trained directly on test songs. This diagnostic cannot establish performance on unseen recordings. It uses a different metric and duration from full-track or one-second window benchmarks. DeFormer-S has access to future audio, so its score gives an offline reference. The delay column measures model delay only.

## Paired comparisons

Differences subtract the baseline's overall score from the model's score before rounding. For a song win, we average the model's gain across that song's active stems and count positive results. The last column takes the median of those song-level gains. These two song statistics weight stems differently from the overall score.

| Model | Baseline | Difference (dB) | Paired 95% interval | Songs won | Median song difference (dB) |
|---|---|---:|---:|---:|---:|
| Small | StemGenRT 0.7.0 | +0.020 | [-0.238, +0.495] | 32/50 | +0.132 |
| Medium | StemGenRT 0.7.0 | +0.217 | [+0.064, +0.757] | 38/50 | +0.454 |
| Quality | StemGenRT 0.7.0 | +0.477 | [+0.336, +1.065] | 47/50 | +0.693 |
| Small | DeFormer-S | -5.031 | [-5.997, -4.380] | 0/50 | -4.662 |
| Medium | DeFormer-S | -4.834 | [-5.721, -4.094] | 0/50 | -4.219 |
| Quality | DeFormer-S | -4.575 | [-5.423, -3.822] | 0/50 | -4.014 |
| Medium | Small | +0.197 | [+0.004, +0.565] | 41/50 | +0.342 |
| Quality | Small | +0.457 | [+0.236, +0.904] | 47/50 | +0.570 |
| Quality | Medium | +0.260 | [+0.077, +0.501] | 46/50 | +0.293 |
| DeFormer-S | StemGenRT 0.7.0 | +5.051 | [+4.453, +6.175] | 50/50 | +5.062 |

For each of 10,000 draws, we resampled 50 whole songs with replacement and applied the same indices to every model. We recomputed the stem medians and their mean for each draw. The table gives the 2.5th and 97.5th percentiles of paired differences. These intervals describe sampling variability across this panel. They exclude variation from training and model selection and carry no correction for multiple comparisons.

## How we scored the excerpts

1. Read 24 seconds of stereo audio at the native 44,100 Hz, starting at the integer floor of half the excess length. Use the original mixture and the four reference files. Score samples 264,600 through 793,799 inclusive, counting from zero. Each streaming model gets six seconds of real audio to build state before the scored span.
2. Align predictions by compensating for the model's delay. Audivane Stems 1.0 Small and Medium and StemGenRT use 128 samples. Quality uses 1,024 samples. The Audivane tiers use release EMA weights in FP32 with TF32 disabled. For Other, sum guitar, piano and Other. StemGenRT 0.7.0 uses its independent FP32 ONNX graph, which returns the residual as Other.
3. Run DeFormer-S v1.0.0 offline with four-second windows at two-second intervals, the released BF16 model body and FP32 spectral transforms. Use the implementation's periodic Hann weights floored at 0.01, normalized by their accumulated sum. Only the seven windows starting at 4, 6, 8, 10, 12, 14 and 16 seconds contribute to the scored samples. We processed up to two windows per batch and grouped independent decoder fusion rows in threes. Sum all outputs except drums, bass and vocals for Other.
4. Use the mean of squared samples over both channels and the full scored span as power. A reference qualifies when its power is at least −60 dB relative to unit power and falls in [−40, −1) dB relative to the mixture. This gives 46 drums, 47 bass, 45 vocals and 50 Other references, identical across models.
5. For each active reference, compute `10 log10((P(reference) + 1e-16) / (P(estimate − reference) + 1e-16))` in dB. Use 64-bit power accumulation without gain fitting or extra residual redistribution.

## Implementation checks

All five models were scored on all 50 excerpts. We replayed the StemGenRT 0.7.0 ONNX graph on CPU and reproduced every active score from the archived run exactly.

The three Audivane tensor bundles matched the weights used for scoring by SHA-256. For songs 1, 24 and 50, we repeated the measurement with the Audivane Stems 1.0 Python package running its native CPU engine. The largest absolute difference across 36 stem scores was less than 0.000007 dB. A synthetic overlap-add test confirmed that excluding the four windows outside the DeFormer-S scoring span preserved every scored sample.

## Reproduce the statistics

[Anonymized scores](scores.csv) contain one row per song and model. A blank cell marks an inactive reference. [Model identifiers](models.json) include checkpoint steps and file digests. Run `python summarize.py` with NumPy to regenerate the [summary](summary.json) and [per-stem paired comparisons](paired.csv) from the CSV. The [script](summarize.py) uses NumPy's default random generator with seed 43.
