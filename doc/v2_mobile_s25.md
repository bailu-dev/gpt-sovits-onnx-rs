# Galaxy S25 Ultra · V2Pro Mobile · 2026-12-20

**Keep Android’s four-thread shared pool and prioritize the first render.** On this phone, the updated server delivered first audio 27.3 ms earlier on average. The clearest gain came on replies with a short opening sentence. All 20 matched requests started earlier, by 59.7 ms on average (416.4 → 356.7 ms). The dedicated two-thread decoder averaged 383.8 ms on the same requests.

Across the full set, generating 390.76 seconds of audio took 0.71 seconds longer with the updated server. The benefit is earlier playback for interactive speech. All 150 streams sustained simulated playback.

## First audio and throughput

All three native servers prepared the voice from the WAV and transcript at startup, then reused the active features in memory. Each served the same 25 Mandarin requests twice. The original build used library revision `00020f2`. Voice reuse was already active in that version, so timing differences measure the scheduler and decoder settings. Every new server process recomputed the voice features.

| Configuration | First-render scheduling | GPT decoder | Other sessions |
|---|---|---|---|
| Original | Concurrent | Shared pool | Shared pool |
| Current | Prioritize a short opening | Shared pool | Shared pool |
| Dedicated decoder | Prioritize a short opening | Separate two-thread pool | Shared pool |

The local server and the [Android examples](../examples/android_ort/mod.rs) configure four intra-op threads, one inter-op thread and disabled spinning. The [session builder](../src/onnx_builder.rs) uses the host pool when compiled with `shared-ort-pool`. The third configuration gave the per-token decoder its own two-thread pool for this benchmark. The [scheduler](../src/token_stream.rs) delivers a whole short opening before starting the next sentence. Longer openings still decode in parallel.

| Warm metric | Original | Current | Dedicated decoder |
|---|---:|---:|---:|
| Mean first PCM | 429.1 ms | 401.8 ms | 413.1 ms |
| Median first PCM | 427.8 ms | 413.6 ms | 414.2 ms |
| P90 first PCM | 527.3 ms | 494.6 ms | 504.3 ms |
| Total synthesis time | 91.17 s | 91.88 s | 93.52 s |
| Generated audio | 390.76 s | 390.76 s | 390.76 s |
| Aggregate real-time factor | 0.2333 | 0.2351 | 0.2393 |
| Simulated playback gaps | 0 | 0 | 0 |

### Mean time to first PCM by prompt type

Each cell covers ten warm requests. The last two categories begin with a short sentence followed by more text.

| Prompt | Original | Current | Dedicated decoder |
|---|---:|---:|---:|
| Short standalone | 409.4 ms | 404.1 ms | 411.2 ms |
| Long without commas | 426.8 ms | 444.2 ms | 415.6 ms |
| Long with a natural pause | 476.8 ms | 447.5 ms | 471.3 ms |
| Several sentences | 480.0 ms | 417.8 ms | 443.3 ms |
| Brief lead-in, then a long sentence | 352.8 ms | 295.7 ms | 324.2 ms |

Prioritizing the first render on the shared pool saved 64.6 ms on short openings in pass one and 54.7 ms in pass two. For the remaining 30 requests, the mean saving was 5.7 ms. Long sentences without commas took 17.4 ms longer to start on average.

### Matched requests

Each comparison pairs the same prompt and pass. A negative time change means faster delivery. Total synthesis time includes the entire response.

| Comparison | First audio earlier | Change in mean first PCM | Change in P90 | Change in synthesis time |
|---|---:|---:|---:|---:|
| Current vs original | 37/50 | -6.4% | -6.2% | +0.8% |
| Dedicated decoder vs original | 35/50 | -3.7% | -4.4% | +2.6% |
| Dedicated decoder vs current | 18/50 | +2.8% | +2.0% | +1.8% |

## Startup and memory

Each build launched four times after an initial warm-up. Ready ends when the server reports its listening port. Launch to first PCM includes preparation and the first audio of the greeting. Peak RSS uses the higher server VmHWM from the two full passes. The client runs in a separate process.

| Build | Median ready | Median launch to first PCM | Peak RSS |
|---|---:|---:|---:|
| Original | 4,903 ms | 5,462 ms | 1,880 MiB |
| Current | 4,995 ms | 5,591 ms | 1,880 MiB |
| Dedicated decoder | 4,763 ms | 5,317 ms | 1,878 MiB |

Launch to first PCM ranged from 4.79 to 6.77 seconds for the current build and from 5.12 to 7.05 seconds for the original. With four launches per build and that much variation, the startup ranking is tentative.

## Voice reuse and audio checks

On the phone, each updated build loaded V2Pro Mobile once and switched from the bundled recording to a VoxCPM-generated WAV with the same transcript, then back to the bundled recording. The check used the native library directly. Two requests per selection shared the same in-memory reference object. The second voice changed the encoded reference, and switching back reproduced the original features exactly. The model retained only the active voice in memory.

| Reference selection | Current preparation | Dedicated decoder preparation | Output per request |
|---|---:|---:|---:|
| Bundled recording | 3,103 ms | 3,025 ms | 3.86 s |
| VoxCPM reference | 2,559 ms | 2,818 ms | 3.98 s |
| Bundled recording again | 2,660 ms | 2,619 ms | 3.86 s |

All 150 recordings had signal and peaks below full scale. Each matched prompt had equal duration across the three builds. For each updated build, 10 of 50 recordings matched the original byte for byte. Mean RMS levels were about −24.1 dBFS for all three builds. These checks cover signal integrity and timing. Perceived similarity and pronunciation would require a listening test.

## Run order and temperature

Each full pass used a fresh server and a warm-up before each group of five measured requests. The second pass reversed the order of the first. The temperatures below come from the battery sensor. Android thermal status was 0 at the sampled boundaries. Temperature and background load can affect small timing differences.

| Run | Battery °C | Mean first PCM | Median | P90 | RTF |
|---|---:|---:|---:|---:|---:|
| original-1 | 12.6 → 14.8 | 403.5 ms | 406.9 ms | 508.6 ms | 0.2154 |
| current-1 | 14.8 → 18.9 | 378.9 ms | 402.1 ms | 458.5 ms | 0.2230 |
| decoder2-1 | 18.9 → 22.3 | 409.7 ms | 412.8 ms | 508.9 ms | 0.2361 |
| decoder2-2 | 22.3 → 24.9 | 416.6 ms | 416.6 ms | 504.3 ms | 0.2426 |
| current-2 | 24.9 → 26.8 | 424.8 ms | 430.3 ms | 514.8 ms | 0.2473 |
| original-2 | 26.8 → 28.6 | 454.7 ms | 436.6 ms | 553.7 ms | 0.2512 |

The current build improved mean first audio over the original by 24.7 ms and 29.9 ms in the two passes. The dedicated decoder trailed the current build by 30.8 ms in the first pass and led by 8.2 ms in the second. That reversal makes the overall decoder comparison less conclusive than the short-opening result.

## Test setup

- Physical Samsung Galaxy S25 Ultra (SM-S9380, SM8750), Android 17, arm64-v8a. The `sovits-server` release binaries used the same adapter, NDK 29 and CPU ONNX Runtime. The local V2Pro Mobile bundle at `d621b72` matched all 14 staged files by SHA-256.
- [Reference recording](audio/reference.wav), [same prompts](benchmarks/mandarin.tsv), automatic language, seed 42, temperature 0.6, top-k 4, top-p 0.9, repetition penalty 1.35, default pauses, 16 opening tokens and 32 kHz mono PCM16.
- An on-device client timed loopback HTTP from request submission to the first delivered PCM bytes and to response completion. File writes and USB transfers followed timing. Playback simulation consumed audio at 32 kHz from the first delivery. These measurements cover native server delivery. Android playback and speaker latency are outside the timed interval.
- P90 uses nearest rank. Aggregate real-time factor divides total synthesis time by generated audio duration including pauses. Detailed results cover [150 measured requests](benchmarks/v2-mobile-s25.csv) and [12 server processes](benchmarks/v2-mobile-s25-processes.csv). Process names with `start` indicate greeting-only launches.
- The CSV files label the original build `original`, the updated shared pool build `current` and the dedicated decoder experiment `decoder2`. The request table measures first PCM from HTTP submission. The process table measures it from launch.
