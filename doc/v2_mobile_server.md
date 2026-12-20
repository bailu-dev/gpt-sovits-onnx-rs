# V2Pro Mobile with in-memory voice reuse

Both server versions prepare the selected WAV and transcript once per launch. Subsequent requests reuse the active voice in memory. Loading a different voice replaces the prepared features. Releasing the model frees them.

See the [Galaxy S25 Ultra results](v2_mobile_s25.md) for the Android comparison with shared and dedicated decoder threads.

## Warm speech requests

On an Apple M4 Pro, the updated server delivered first audio earlier in 41 of 50 matched requests. Median latency fell by 82 ms. These measurements combine the switch from eight to two decoder threads with first-render scheduling.

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Mean first PCM | 249.1 ms | 174.1 ms | -30% |
| Median first PCM | 259.5 ms | 177.6 ms | -32% |
| P90 first PCM | 351.4 ms | 213.8 ms | -39% |
| Time to generate 388.36 s of audio | 44.29 s | 34.80 s | -21% |
| Aggregate real-time factor | 0.1140 | 0.0896 | -21% |
| Simulated playback gaps | 0 | 0 | 0 |

| Prompt type | Mean first PCM before | Mean first PCM after |
|---|---:|---:|
| Short standalone | 163.3 ms | 159.6 ms |
| Long without commas | 284.4 ms | 211.7 ms |
| Long with a natural pause | 257.6 ms | 209.5 ms |
| Several sentences | 320.0 ms | 154.9 ms |
| Brief opening, then a long sentence | 220.3 ms | 134.8 ms |

## Server launches

The [eight startup runs](benchmarks/v2-mobile-startup.csv) timed full reference preparation on every launch. Each binary ran one warm-up process followed by four measured launches. The original ran first in pairs 1 and 4. Each row gives medians. Ready ends when the client receives the listening port. First audio measures the start of the greeting. Peak RSS covers that single greeting.

| Server | Ready | First audio | Peak RSS |
|---|---:|---:|---:|
| Before | 1,562 ms | 1,743 ms | 2,543 MiB |
| After | 1,577 ms | 1,788 ms | 2,521 MiB |

## Method and checks

- Native speech server, release builds on macOS 27.3, CPU ONNX Runtime, V2Pro Mobile bundle at `d621b72`, [reference recording](audio/reference.wav), automatic language, seed 42, temperature 0.6, top-k 4, top-p 0.9, repetition penalty 1.35, default pauses and a 24-token opening.
- The baseline library at `00020f2` used eight decoder threads. The updated [lazy loader](../src/lib.rs) uses two. The [streaming worker](../src/token_stream.rs) delivers a short opening rendered in one block before starting the next sentence. Streamed openings continue decoding in parallel. Both configurations use independent pools with spinning enabled.
- Four processes ran in before, after, after, before order. Each ran [25 prompts](benchmarks/mandarin.tsv) with a warm-up per category. The [100 measurements](benchmarks/v2-mobile-server.csv) start at loopback HTTP request submission and end at first PCM or response completion. WAV writing followed timing. P90 uses nearest rank. Aggregate real-time factor divides total synthesis time by total audio duration including pauses. Playback simulation consumed PCM16 at 32 kHz from first delivery.
- All 50 pairs matched in duration. All recordings had signal and peaks below full scale. 10 pairs matched byte for byte. VITS draws noise and adaptive rendering can change the windows. The timed runs cover one Mac and one Mandarin voice.
- A separate check matched reference features, phonemes, semantic tokens and speaker conditioning across 25 prompts and 43 segments at eight and two decoder threads. A single loaded V2Pro Mobile model also alternated between the bundled recording and a VoxCPM-generated reference twice. Two consecutive requests per selection reused the same in-memory features. Re-selecting a voice reproduced its original features.
